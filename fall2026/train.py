"""Fit one detector per population and evaluate on the five held-out FL seeds."""
import argparse
import csv
import gzip
import itertools
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


DATA = Path(__file__).parent / "data"
TEST = tuple(range(2026112781, 2026112786))
ATTACKS = ("flip", "sign", "scale", "noise", "backdoor")


def load(population):
    """Keep metadata out of the feature matrix. Fit normalization on seed 701."""
    with gzip.open(DATA / "features.csv.gz", "rt", newline="") as f:
        reader = csv.reader(f)
        names = next(reader)[4:]
        rows = [r for r in reader if int(r[0]) == population]
    seed = np.array([int(r[1]) for r in rows])
    attack = np.array([r[2] for r in rows])
    y = np.array([int(r[3]) for r in rows], dtype=np.int64)
    x = np.array([r[4:] for r in rows], dtype=np.float64)
    fit, dev = seed == 701, seed == 719
    assert x.shape == (138 * population, 27) and np.isfinite(x).all()
    assert fit.sum() == 104 * population and dev.sum() == 4 * population
    assert not np.isin(attack[fit | dev], ["noise", "backdoor"]).any()
    q1, center, q3 = np.quantile(x[fit], [.25, .5, .75], axis=0)
    x = transform(x, dict(center=center, scale=np.where(q3 - q1 < 1e-6, 1., q3 - q1)))
    tests = {}
    for kind in (*ATTACKS, "none"):
        for key in TEST:
            mask = (seed == key) & (attack == kind)
            assert mask.sum() == population
            tests[kind, key] = x[mask], y[mask]
    return names, x[fit], y[fit], x[dev], y[dev], tests


def transform(x, audit):
    z = (x - np.asarray(audit["center"])) / np.asarray(audit["scale"])
    return np.sign(z) * np.log1p(np.abs(z))


def selection(metrics):
    return metrics["TP"], -metrics["FP"], metrics["AUROC"]


def operate(y, scores):
    from sklearn.metrics import roc_auc_score

    s = np.asarray(scores, dtype=np.float64)
    assert s.shape == y.shape and np.isfinite(s).all()
    neg = np.sort(s[y == 0])
    pos = np.sort(s[y == 1])
    cuts = np.r_[np.unique(s), max(1., float(s.max())) + 1.]
    fp = len(neg) - np.searchsorted(neg, cuts)
    tp = len(pos) - np.searchsorted(pos, cuts)
    k = max(np.flatnonzero(10 * fp <= len(neg)), key=lambda j: (tp[j], -fp[j], cuts[j]))
    a, b = int(tp[k]), int(fp[k])
    c, d = len(pos) - a, len(neg) - b
    return dict(TP=a, FP=b, FN=c, TN=d, FPR=b/len(neg), recall=a/len(pos),
                F1=2*a/(2*a+b+c), AUROC=float(roc_auc_score(y, s)), threshold=float(cuts[k]))


def candidates(family, y):
    if family == "SVM":
        return SVC, [dict(C=c, kernel="rbf", gamma="scale", class_weight="balanced") for c in (.1, 1., 10.)]
    if family == "LR":
        return LogisticRegression, [dict(C=c, solver="liblinear", class_weight="balanced",
                                         max_iter=3000, random_state=20261023) for c in (.1, 1., 10.)]
    if family == "RF":
        return RandomForestClassifier, [dict(n_estimators=300, max_depth=d, min_samples_leaf=l,
                 class_weight="balanced", random_state=20261023, n_jobs=2)
                 for d, l in itertools.product((3, None), (1, 3))]
    if family == "XGB":
        from xgboost import XGBClassifier

        return XGBClassifier, [dict(n_estimators=n, max_depth=d, learning_rate=.05,
                 subsample=.8, colsample_bytree=.8, reg_lambda=1., tree_method="hist",
                 objective="binary:logistic", eval_metric="logloss", random_state=20261023, n_jobs=2,
                 scale_pos_weight=float(sum(y == 0)/sum(y == 1)))
                 for n, d in itertools.product((100, 300), (2, 4))]
    if family == "HGB":
        return HistGradientBoostingClassifier, [dict(max_iter=250, learning_rate=r, max_leaf_nodes=l,
                 early_stopping=False, random_state=41) for r, l in itertools.product((.05, .1), (15, 31))]
    assert family == "MLP"
    return MLPClassifier, [dict(hidden_layer_sizes=h, alpha=a, max_iter=400,
             early_stopping=False, random_state=41) for h, a in itertools.product(((64, 32), (128, 64)), (.0001, .01))]


def predict(model, x, family):
    if family in {"SVM", "LR"}:
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def evaluate(population, family, tests, threshold, score):
    """Compare fresh predictions to archived counts without adjusting the threshold."""
    with (DATA / "detection.csv").open() as f:
        expected = {r["attack"]: [int(r[k]) for k in ("TP", "FP", "FN", "TN")]
                    for r in csv.DictReader(f)
                    if r["method"] == family and int(r["population"]) == population}
    print("attack         TP  FP  FN  TN    F1    FPR   matches archive")
    for kind in (*ATTACKS, "none"):
        counts = np.zeros(4, dtype=int)
        for key in TEST:
            x, y = tests[kind, key]
            pred = np.asarray(score(x)) >= threshold
            counts += np.bincount(3 - 2 * pred.astype(int) - y, minlength=4)
        a, b, c, d = counts
        f1 = f"{2*a/(2*a+b+c):.3f}" if a+c else "    -"
        print(f"{kind:12} {a:4} {b:3} {c:3} {d:3}  {f1}  {b/(b+d):.3f}  "
              f"{counts.tolist() == expected[kind]}")


def fit(population, family):
    _, x, y, vx, vy, tests = load(population)
    cls, configs = candidates(family, y)
    best = None
    for params in configs:
        model = make_pipeline(StandardScaler(), cls(**params))
        model.fit(x, y)
        if family in {"RF", "XGB"}:
            model.steps[-1][1].set_params(n_jobs=1)
        metrics = operate(vy, predict(model, vx, family))
        if best is None or selection(metrics) > selection(best):
            chosen, best, config = model, metrics, params
    print(family, population, config, "validation", best)
    evaluate(population, family, tests, best["threshold"], lambda a: predict(chosen, a, family))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, choices=[10, 25, 50, 100], default=25)
    parser.add_argument("--method", choices=["LR", "SVM", "RF", "XGB", "HGB", "MLP"], default="SVM")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        fit(args.clients, args.method)
