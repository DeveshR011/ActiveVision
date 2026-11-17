"""Exploration for g4, report-only: cheaper gates. Training-pool table for recognisers; development pool for the
policy (never calibration or the hold-out).

A gate is a subset of g3's statistics plus a HistGradientBoosting recogniser. For each gate: development axis
accuracy and lowlight/blur recall, an interleaved price (10 rounds x 50, median per-round ratio to the cost unit, as
g3's costs stage), and g3's trimmed-mean policy's category folds and pooled gain with that price.

Usage: py -3.14 -I scripts/exploration/cad3_g4/cheap_gate.py <out.json>
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate

HIST = ("v2_p01", "v2_p50", "v2_p99", "v2_dark_frac")
GATES = {"g3": (gate.STATISTICS, 300, 6), "hist_lap_300_6": (HIST + ("v2_lap_rel",), 300, 6),
         "hist_lap_100_3": (HIST + ("v2_lap_rel",), 100, 3), "hist_lap_sharp_100_3": (HIST + ("v2_lap_rel", "v2_sharp_rel"), 100, 3),
         "hist_100_3": (HIST, 100, 3)}
_LEVELS = np.arange(256, dtype=np.float64)


def cheap_statistics(view, names):
    import cv2
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
    n = float(gray.size)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    cdf = np.cumsum(hist) / n
    p01, p50, p99 = np.searchsorted(cdf, (.01, .5, .99)).astype(float)
    mean = float(hist @ _LEVELS) / n
    var = max(float(hist @ (_LEVELS * _LEVELS)) / n - mean * mean, 0.)
    out = {"v2_p01": p01, "v2_p50": p50, "v2_p99": p99, "v2_dark_frac": float(cdf[20])}
    if "v2_lap_rel" in names or "v2_sharp_rel" in names:
        g = gray.astype(np.float32)
        if "v2_lap_rel" in names:
            _, s = cv2.meanStdDev(cv2.Laplacian(g, cv2.CV_32F))
            out["v2_lap_rel"] = float(np.log((float(s[0, 0]) ** 2 + 1e-3) / (var + 1.)))
        if "v2_sharp_rel" in names:
            sharp = (cv2.norm(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.NORM_L1)
                     + cv2.norm(cv2.Sobel(g, cv2.CV_32F, 0, 1), cv2.NORM_L1)) / n
            out["v2_sharp_rel"] = sharp / (np.sqrt(var) + 1.)
    return np.array([out[k] for k in names])


class Recognised(g3.TablePolicy):
    """g3's table policy whose recogniser reads a subset of the statistics."""

    def __init__(self, model, table, gate_price, names=gate.STATISTICS):
        super().__init__(model, table, gate_price)
        self.names = tuple(names)

    def keys(self, w):
        return self.model.predict(w[list(self.names)].to_numpy(float))

    @classmethod
    def fit_named(cls, w, model, names, costs_now):
        keys = model.predict(w[list(names)].to_numpy(float))
        table = {}
        for key in sorted(set(keys)):
            part = w[keys == key]
            groups = part.category.to_numpy()
            best = None
            for r, mode, tau in g3.candidates():
                u = g3.outcomes(part, r, mode, tau, costs_now).utility.to_numpy()
                value = g3.trimmed_mean(pd.Series(u).groupby(groups).mean().to_numpy())
                if best is None or value > best[0] + 1e-12:
                    best = (value, (r, mode, tau))
            table[str(key)] = best[1]
        return cls(model, table, costs_now["gate"], names)


def price(names, model):
    import torch
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    fast = gate.FastRecogniser(model)
    view = np.random.default_rng(0).integers(0, 255, (g3.LOOK, g3.LOOK, 3), dtype=np.uint8)
    call = gate.gate_call(fast) if names == gate.STATISTICS \
        else (lambda v: fast.classes[int(np.argmax(fast.raw(cheap_statistics(v, names))))])
    runner = ClassifierRunner(BinaryClassifier("resnet18", pretrained=False), device="cuda")
    runner.warmup(g3.LOOK)
    batch = torch.zeros(1, 3, g3.LOOK, g3.LOOK)

    def unit():
        start = time.perf_counter()
        for _ in range(50):
            runner.predict(batch)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / 50

    def step():
        start = time.perf_counter()
        for _ in range(50):
            call(view)
        return (time.perf_counter() - start) / 50
    for _ in range(20):
        call(view)
    return g3._interleaved(unit, step)[0]


def main(out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    maps = json.loads(open("outputs/cad3_g3_policy/recalibration.json").read())["maps"]
    dev = g3.recalibrated(pd.read_csv("outputs/cad3_g3/development_ledger.csv"), maps)
    train = pd.read_csv(g3.RECOGNISER_TABLE)
    base = g3.prices()
    report = {}
    for name, (names, iters, depth) in GATES.items():
        with threadpool_limits(2):
            model = HistGradientBoostingClassifier(max_iter=iters, max_depth=depth, random_state=0).fit(
                train[list(names)].to_numpy(float), train.axis.to_numpy())
        predicted = model.predict(dev[list(names)].to_numpy(float))
        truth = dev.axis.to_numpy()
        gate_price = price(tuple(names), model)
        costs = {**base, "gate": gate_price}
        folds = {c: float(Recognised.fit_named(dev[dev.category != c], model, names, costs)
                          .apply(dev[dev.category == c], costs).utility.mean()) for c in g3.CATEGORIES}
        row = {"statistics": list(names), "max_iter": iters, "max_depth": depth, "price": gate_price,
               "axis_accuracy": float((predicted == truth).mean()),
               "lowlight_recall": float((predicted[truth == "lowlight"] == "lowlight").mean()),
               "blur_recall": float((predicted[truth == "blur"] == "blur").mean()),
               "folds": folds, "min_fold": min(folds.values()), "mean_fold": float(np.mean(list(folds.values())))}
        report[name] = row
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("folds", "statistics")},
              {k[:10]: round(v, 4) for k, v in folds.items()}, flush=True)
    with open(out, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
