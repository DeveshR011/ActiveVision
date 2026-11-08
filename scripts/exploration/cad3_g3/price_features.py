"""Price gate statistics in cost units, interleaved with the unit itself (g1's _pass_seconds: ResNet-18 at 128 px,
batch 1, runner.predict on a CPU tensor) so clock drift hits both alike: median over rounds of (feature seconds /
unit seconds measured next to it). Random uint8 view, seed 0, as g1 prices restorations."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import features_v2 as f2  # noqa: E402
import features_v3 as f3  # noqa: E402

ROUNDS, ITERATIONS = 8, 50


def main(out):
    import torch
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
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

    fns = {"v2": f2.features, "v3": f3.features}
    for fn in fns.values():
        for _ in range(20):
            fn(view)
    ratios = {k: [] for k in fns}
    units = []
    for _ in range(ROUNDS):
        for k, fn in fns.items():
            u = unit()
            units.append(u)
            ratios[k].append(timed(fn) / u)
    report = {k: float(np.median(v)) for k, v in ratios.items()}
    report.update({"unit_seconds_median": float(np.median(units)), "rounds": ROUNDS, "iterations": ITERATIONS,
                   "method": __doc__.split(":")[0]})
    print(json.dumps(report), flush=True)
    with open(out, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
