"""Recalculate the report tables from held-out results. Python standard library only."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).parent / "data"
SIZES = (10, 25, 50, 100)
TASKS = ("flip", "sign", "scale", "noise", "backdoor")
FITTED = ("SVM", "LR", "RF", "XGB", "HGB", "MLP", "Qwen_lora", "Mistral_lora")
DIRECT = ("Qwen_prompt", "Qwen_lora", "Mistral_prompt", "Mistral_lora", "Llama_prompt")


def read(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def counts(r):
    return tuple(int(r[k]) for k in ("TP", "FP", "FN", "TN"))


def pool(rows):
    return tuple(map(sum, zip(*rows)))


def f1(row):
    tp, fp, fn, _ = row
    return 2 * tp / (2 * tp + fp + fn)


def check(cells):
    seeds = defaultdict(dict)
    for r in read("test_counts.csv"):
        key = r["method"], int(r["population"]), r["attack"]
        assert r["seed"] not in seeds[key] and sum(counts(r)) == key[1]
        seeds[key][r["seed"]] = counts(r)
    assert len(seeds) == len(FITTED) * len(SIZES) * len(TASKS)
    for key, records in seeds.items():
        assert set(map(int, records)) == set(range(2026112781, 2026112786))
        total = pool(records.values())
        assert total == counts(cells[key])
        assert abs(f1(total) - float(cells[key]["F1"])) < 1e-9


def detection(cells, methods, sizes):
    print("Detector           Seen   Unseen    Mean   Clean FPR")
    for m in methods:
        def score(tasks):
            return mean(float(cells[m, n, t]["F1"]) for n in sizes for t in tasks)
        assert all(cells[m, n, t]["valid_runs"] == "5" for n in sizes for t in (*TASKS, "none"))
        clean = sum(n * float(cells[m, n, "none"]["FPR"]) for n in sizes) / sum(sizes)
        print(f"{m:16} {score(TASKS[:3]):6.3f}  {score(TASKS[3:]):7.3f}"
              f"  {score(TASKS):6.3f}  {clean:9.1%}")


def main():
    cells = {(r["method"], int(r["population"]), r["attack"]): r for r in read("detection.csv")}
    check(cells)
    print("Final round, five runs per setting")
    detection(cells, FITTED, SIZES)
    print("\nDetector          Flip   Sign  Scale  Noise   Backdoor  Pooled F1")
    for m in FITTED:
        stats = [mean(f1(counts(cells[m, n, t])) for n in SIZES) for t in TASKS]
        total = pool(counts(cells[m, n, t]) for n in SIZES for t in TASKS)
        print(f"{m:15}", *(f"{v:6.3f}" for v in stats[:4]), f"{stats[4]:9.3f}  {f1(total):9.3f}")
    print("\nPrompt comparison, 10 to 50 clients")
    detection(cells, DIRECT, SIZES[:3])
    training = read("training.csv")
    print("\n50 clients, ten runs per attack")
    print("Method            Noise acc.   Backdoor acc.   Backdoor ASR")
    for method in dict.fromkeys(r["method"] for r in training):
        def avg(task, metric):
            rows = [r for r in training if r["attack"] == task and r["method"] == method]
            assert len(rows) == len({r["seed"] for r in rows}) == 10
            return mean(float(r[metric]) for r in rows)
        print(f"{method:16} {avg('noise','accuracy'):11.2%} {avg('backdoor','accuracy'):15.2%}"
              f" {avg('backdoor','ASR'):14.2%}")
    print("\nBackdoor replay, mean F1 across ten runs")
    by_pair = defaultdict(list)
    for r in read("replay.csv"):
        by_pair[r["policy"], r["detector"]].append(float(r["F1"]))
    for (policy, detector), values in by_pair.items():
        assert len(values) == 10
        print(f"Training with {policy:14} scored by {detector:14} {mean(values):.3f}")


if __name__ == "__main__":
    main()
