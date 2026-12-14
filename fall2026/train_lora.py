"""Train a numeric classifier on a local Qwen or Mistral checkpoint."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from train import load, evaluate, operate

SPEC = dict(population=50, epochs=4, effective_batch=32, microbatch=8, seed=41,
            head_lr=.001, lora_lr=.0002, lora_rank=8, lora_alpha=16)


def source_key(result):
    return result["TP"], -result["FP"], result["AUROC"]


def create_model(mode, names, snapshot):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, device_map={"": 0}, quantization_config=quant,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)

    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = base
            if mode == "lora":
                self.backbone = get_peft_model(base, LoraConfig(
                    task_type="CAUSAL_LM", r=SPEC["lora_rank"], lora_alpha=SPEC["lora_alpha"],
                    lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none"))
            embed = base.get_input_embeddings()
            with torch.no_grad():
                vectors = []
                for name in (*names, "classify client update"):
                    ids = tokenizer.encode(name.replace("_", " "), add_special_tokens=False)
                    vectors.append(embed(torch.tensor(ids, device="cuda")).float().mean(0))
            self.register_buffer("vectors", torch.stack(vectors))
            torch.manual_seed(SPEC["seed"])
            hidden = self.vectors.size(-1)
            self.slope = nn.Parameter(torch.randn(27, hidden, device="cuda") * .01)
            self.offset = nn.Parameter(torch.zeros_like(self.slope))
            self.head = nn.Linear(hidden, 2, device="cuda")

        def forward(self, x):
            fields = self.vectors[:-1] + x.unsqueeze(-1) * self.slope + self.offset
            label_token = self.vectors[-1:].unsqueeze(0).expand(len(x), -1, -1)
            embeddings = torch.cat((fields, label_token), dim=1).to(torch.bfloat16)
            body = self.backbone.get_base_model().model if mode == "lora" else self.backbone.model
            output = body(inputs_embeds=embeddings, use_cache=False, return_dict=True)
            return self.head(output.last_hidden_state[:, -1].float())

    return Detector()


def trainable(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def predict(model, x):
    import torch

    model.eval()
    start = time.monotonic()
    scores = []
    with torch.inference_mode():
        for batch in x.split(16):
            scores.extend(model(batch).softmax(-1)[:, 1].cpu().tolist())
    return scores, time.monotonic() - start


def fit(mode, names, snapshot, x, y, dev, dy, output):
    import numpy as np
    import torch

    model = create_model(mode, names, snapshot)
    parameters = trainable(model)
    local = [v for k, v in parameters.items() if not k.startswith("backbone.")]
    adapter = [v for k, v in parameters.items() if k.startswith("backbone.")]
    assert bool(adapter) == (mode == "lora")
    groups = [{"params": local, "lr": SPEC["head_lr"]}]
    if adapter:
        groups.append({"params": adapter, "lr": SPEC["lora_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    tensor_y = torch.as_tensor(y, device="cuda")
    rng = np.random.default_rng(SPEC["seed"])
    best = None
    epochs = []
    checkpoint = output / f"{mode}.pt"
    before = model.head.weight.detach().clone()
    start = time.monotonic()
    for epoch in range(1, SPEC["epochs"] + 1):
        model.train()
        order = rng.permutation(len(x))
        for first in range(0, len(order), SPEC["effective_batch"]):
            group = order[first:first + SPEC["effective_batch"]]
            optimizer.zero_grad(set_to_none=True)
            for low in range(0, len(group), SPEC["microbatch"]):
                ix = torch.as_tensor(group[low:low + SPEC["microbatch"]], device="cuda")
                loss = torch.nn.functional.cross_entropy(model(x[ix]), tensor_y[ix])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                (loss * len(ix) / len(group)).backward()
            grad = torch.nn.utils.clip_grad_norm_(parameters.values(), 1.)
            if not torch.isfinite(grad):
                raise RuntimeError("Nonfinite training gradient")
            optimizer.step()
            if epoch == 1 and first == 0:
                assert not torch.equal(before, model.head.weight)
                print(mode, "first optimizer step passed", flush=True)
        scores, _ = predict(model, dev)
        metrics = operate(dy, scores)
        row = dict(epoch=epoch, metrics=metrics, elapsed_seconds=time.monotonic() - start)
        epochs.append(row)
        print(mode, row, flush=True)
        if best is None or source_key(metrics) > source_key(best["metrics"]):
            best = dict(row, scores=scores)
            torch.save({k: v.detach().cpu().clone() for k, v in parameters.items()}, checkpoint)
    selection = dict(spec=SPEC, selected_epoch=best["epoch"], validation=epochs)
    (output / "selection.json").write_text(json.dumps(selection, indent=2))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state.keys() == parameters.keys()
    with torch.no_grad():
        for name, param in parameters.items():
            param.copy_(state[name])
    assert np.array_equal(predict(model, dev)[0], best["scores"])
    return model, best["metrics"]["threshold"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, choices=[10, 25, 50, 100], default=25)
    parser.add_argument("--family", choices=["Qwen", "Mistral"], required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert (args.snapshot / "config.json").is_file()
    args.output.mkdir(parents=True, exist_ok=False)
    SPEC["population"] = args.clients
    torch.set_num_threads(2)
    names, x, y, vx, vy, tests = load(args.clients)
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")
    seed = SPEC["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, threshold = fit("lora", names, str(args.snapshot), tensor(x), y, tensor(vx), vy, args.output)
    evaluate(args.clients, args.family + "_lora", tests, threshold,
             lambda a: predict(model, tensor(a))[0])


if __name__ == "__main__":
    main()
