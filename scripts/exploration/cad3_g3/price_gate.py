"""End-to-end gate price in cost units: v3 gate statistics of a 128 px view, then the vectorised recogniser's
prediction; interleaved with the unit (g1's _pass_seconds definition), median over rounds of the per-round ratio.
Random uint8 view, seed 0, as g1 prices restorations."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
import features_v2 as f2  # noqa: E402
import features_v3 as f3  # noqa: E402
from fast_recogniser import FastHGB  # noqa: E402

O = Path("outputs/exploration/clean_pilot")
ROUNDS, ITERATIONS = 10, 50
COLS = list(f2.V2)


def gate(fast):
    def call(view):
        d = f3.features(view)
        return fast.predict_one(np.array([d[c] for c in COLS]))
    return call


def main(out):
    import torch
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    tr = pd.read_csv(O / "recogniser_train_features_v3.csv")
    x, y = tr[COLS].to_numpy(float), tr.axis.to_numpy()
    calls = {name: gate(FastHGB(HistGradientBoostingClassifier(**{"max_iter": 300, "random_state": 0, **kw}).fit(x, y)))
             for name, kw in (("hgb300", {}), ("hgb300_depth6", {"max_depth": 6}))}
    calls["features_only"] = f3.features
    runner = ClassifierRunner(BinaryClassifier("resnet18", pretrained=False), device="cuda")
    runner.warmup(128)
    batch = torch.zeros(1, 3, 128, 128)
    view = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)

    def unit():
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            runner.predict(batch)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / ITERATIONS

    def timed(fn):
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            fn(view)
        return (time.perf_counter() - start) / ITERATIONS

    for fn in calls.values():
        for _ in range(20):
            fn(view)
    ratios = {k: [] for k in calls}
    for _ in range(ROUNDS):
        for k, fn in calls.items():
            u = unit()
            ratios[k].append(timed(fn) / u)
    report = {k: float(np.median(v)) for k, v in ratios.items()}
    report.update({"rounds": ROUNDS, "iterations": ITERATIONS, "method": __doc__.split(";")[0]})
    print(json.dumps(report), flush=True)
    with open(out, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
