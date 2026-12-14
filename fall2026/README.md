# FedLLM-Guard | Fall 2026

I compared six conventional classifiers with Qwen and Mistral on the same client updates. I also tested direct prompts and measured what happened when the server removed flagged updates during training.

## Reproduce the main tables

From the repository root, run the following with Python 3.10 or later. No GPU or model download is needed.

```sh
cd fall2026
python compare.py
```

The script checks 800 per-run confusion matrices against the saved totals. It prints the detection, prompt and training comparisons and the backdoor replay results.

| Detector | Seen F1 | Unseen F1 | Mean F1 | Pooled F1 | False alarms in clean runs |
|---|---:|---:|---:|---:|---:|
| RBF-SVM | 0.783 | 0.271 | 0.578 | 0.677 | 11.8% |
| Qwen LoRA | 0.796 | 0.311 | 0.602 | 0.622 | 11.2% |
| Mistral LoRA | 0.726 | 0.217 | 0.522 | 0.591 | 13.2% |

For each attack and population, I combined the counts from five test runs before calculating F1. Mean F1 gives each of the 20 settings equal weight. Pooled F1 counts all 4,625 decisions together, so larger populations have more influence. That choice changes which detector leads.

## Fit a detector

The included data start at the server's 27 measurements per update. To repeat the SVM comparison on CPU, run these commands from this directory.

```sh
python -m pip install numpy scikit-learn threadpoolctl
python train.py --clients 25 --method SVM
```

Choose 10, 25, 50 or 100 clients and one of `SVM`, `LR`, `RF`, `HGB`, `MLP` or `XGB`. XGB also requires xgboost. The last column checks the new confusion counts against the original results. I checked SVM at all four sizes with NumPy 1.26.4 and scikit-learn 1.2.2. All 24 comparisons matched.

For the LoRA classifiers, use a local checkpoint and a new output directory. The study used a CUDA GPU with BF16 support, PyTorch 2.6.0, transformers 4.57.1, peft 0.17.1, accelerate 1.10.1 and bitsandbytes 0.48.1.

```sh
python train_lora.py --clients 25 --family Qwen --snapshot /path/to/qwen --output run-qwen
```

Use `Qwen/Qwen2.5-7B-Instruct` at `a09a35458c702b33eeacc393d103063234e8bc28` or `--family Mistral` with `mistralai/Mistral-7B-Instruct-v0.3` at `c170c708c41dac9275d15a8fff4eca08d52bab71`. These classifiers combine field names and numeric values and learn a two-class head. New fits can vary, particularly for the 25- and 50-client Mistral runs that used previously fitted adapters.

For the separate prompt experiment, `python prompt.py --attack noise` prints the 25-client input with eight labeled training examples and anonymous test records. It makes no API call. The comparison with Llama 3.1 8B uses 10, 25 and 50 clients because the original prompts did not give complete results at 100.

## How the data were collected

I reserved 100 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) training images for a trusted reference update and partitioned the other 49,900 using a Dirichlet distribution with concentration 0.5. All clients participated for 30 rounds, with one local epoch per round (Adam, learning rate 0.001, batch size 32). In attack runs, 20% of clients were designated attackers. The label records whether a modification actually occurred.

- **Fit** on rounds 5–30 of seed 701 with clean data, label changes from 1 to 7, sign reversal and fivefold update scaling.
- **Validate** on round 30 of seed 719. Maximize true positives with at most 10% false positives among benign records. Keep the selected threshold fixed for testing.
- **Test** on round 30 of seeds 2026112781–2026112785, including two unseen attacks. Noise replaces an update with a random vector of equal length. The backdoor adds a patch to half of the eligible non-target images and changes their labels to class 7.

The five test seeds vary the FL simulation. Each fitted detector stays fixed. For the separate 50-client training experiment, I used ten matched runs per attack. The server averaged accepted updates by local sample count and kept the current model when all updates were rejected.

## Files

| File | Contents |
|---|---|
| `updates.py` | Feature extraction from client deltas and the server's filtering step |
| `data/features.csv.gz` | 25,530 rows. The first four columns are population, seed, attack and label. Only the remaining 27 enter the detector. |
| `data/test_counts.csv` | Per-seed TP, FP, FN and TN for the eight trained detectors under attack |
| `data/detection.csv` | Totals, clean runs, direct prompts, valid run counts and scoring times in seconds. Blanks indicate unavailable or undefined values. |
| `data/training.csv` | Final accuracy, backdoor success rate and filtering outcomes for 120 runs |
| `data/replay.csv` | Fixed detectors scoring backdoor records from different training policies at rounds 5, 10, 15, 20, 25 and 30 |

This folder supports fitting detectors on saved features and checking the reported results. The image-level FL simulations and prompt inference are represented by their recorded outputs. The raw image data and model checkpoints are separate.
