"""Price the recogniser's single-state prediction in cost units, interleaved with the unit (as price_features.py).
Candidates: the boosted recogniser used so far, and cheaper stand-ins. Also reports each one's development axis
accuracy (recogniser trained on the training-pool sample only)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent))
import features_v2 as f2  # noqa: E402

O = Path("outputs/exploration/clean_pilot")
ROUNDS, ITERATIONS = 8, 50


def main():
    import torch
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    cols = list(f2.V2)
    tr = pd.read_csv(O / "recogniser_train_features_v3.csv")
    dev = pd.read_csv(O / "dev_features_v3.csv")
    x, y = tr[cols].to_numpy(float), tr.axis.to_numpy()
    models = {"hgb300": HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(x, y),
              "tree8": DecisionTreeClassifier(max_depth=8, random_state=0).fit(x, y),
              "tree12": DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=0).fit(x, y)}
    for k, m in models.items():
        print(k, "dev axis accuracy", round(float((m.predict(dev[cols].to_numpy(float)) == dev.axis).mean()), 4), flush=True)
    runner = ClassifierRunner(BinaryClassifier("resnet18", pretrained=False), device="cuda")
    runner.warmup(128)
    batch = torch.zeros(1, 3, 128, 128)
    row = dev[cols].to_numpy(float)[:1]

    def unit():
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            runner.predict(batch)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / ITERATIONS

    def timed(m):
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            m.predict(row)
        return (time.perf_counter() - start) / ITERATIONS

    for m in models.values():
        for _ in range(20):
            m.predict(row)
    ratios = {k: [] for k in models}
    for _ in range(ROUNDS):
        for k, m in models.items():
            u = unit()
            ratios[k].append(timed(m) / u)
    print({k: round(float(np.median(v)), 4) for k, v in ratios.items()})


if __name__ == "__main__":
    main()
