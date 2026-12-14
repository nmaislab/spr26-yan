"""Reconstruct a blinded 25-client prompt locally, without contacting a model."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent


def pack(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def build(attack, seed):
    clients = []
    with gzip.open(HERE / "data/features.csv.gz", "rt", newline="") as stream:
        reader = csv.reader(stream)
        fields = next(reader)[4:]
        history = [s.removeprefix("previous 1 ") for s in fields[14:19]]
        for n, key, task, _, *values in reader:
            if (n, key, task) != ("25", str(seed), attack):
                continue
            x = list(map(float, values))
            item = dict(round=int(x[26]), current=dict(zip(fields[:14], x[:14])),
                        previous_1=dict(zip(history, x[14:19])) if x[24] else None,
                        previous_2=dict(zip(history, x[19:24])) if x[25] else None,
                        has_previous_1=bool(x[24]), has_previous_2=bool(x[25]))
            alias = "h" + hashlib.sha256(pack(item).encode()).hexdigest()[:12]
            clients.append(dict(id=alias, **item))
    assert len(clients) == len({item["id"] for item in clients}) == 25
    clients.sort(key=lambda item: item["id"])
    return (HERE / "prompt_25.txt").read_text() + pack(dict(clients=clients))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack", choices=["none", "flip", "sign", "scale", "noise", "backdoor"],
                        default="noise")
    parser.add_argument("--seed", type=int, choices=[719, *range(2026112781, 2026112786)],
                        default=2026112781)
    args = parser.parse_args()
    if args.seed == 719 and args.attack in ("noise", "backdoor"):
        parser.error("The validation split excludes the two unseen attacks.")
    print(build(args.attack, args.seed))
