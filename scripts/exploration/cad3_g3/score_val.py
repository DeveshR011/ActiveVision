"""Exploration, validation pools only (the training side each look was already calibrated on; never development,
calibration or hold-out): score every validation source under g1's conditions with each restoration the gate may pick,
at both look sizes, plus the v2 gate statistics of the unrestored 128 px view. Used to fit restoration-aware decision
thresholds for each category's own looks. Not evidence."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import clean_pilot as cp  # noqa: E402
import features_v2 as f2  # noqa: E402
import score_learned as sl  # noqa: E402
from restorer_net import Restorer  # noqa: E402

from activevision.data.mvtec import to_tensor  # noqa: E402
from activevision.experiments import cad3_g1 as g1  # noqa: E402

CLASSICAL = ("none", "classical:clahe", "classical:unsharp", "classical:bilateral", "classical:default")
NET = "task2"


def main(categories):
    import torch
    from activevision.rl.config import load_rl_config
    config, _, _ = load_rl_config(Path("configs/mvtec.yaml"))
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    saved = torch.load(cp.OUT / f"restorer_{NET}_512.pt", map_location="cpu", weights_only=False)  # our own file
    net = Restorer(saved["unshuffle"], saved["width"])
    net.load_state_dict(saved["state_dict"])
    net = net.to("cuda").eval()
    restorers = g1.Restorers()
    for category in categories:
        target, ftarget = cp.OUT / f"val_{category}.csv", cp.OUT / f"val_features_{category}.csv"
        if target.exists() and ftarget.exists():
            continue
        split = plan["categories"][category]
        dev = {s["source_sha256"] for s in split["development"]}
        val = split["val"]
        if (reserved | dev) & {s["source_sha256"] for s in val}:
            raise ValueError("a reserved or development source is in the validation pool")
        runners = {size: cp.train(category, size, split, config) for size in cp.SIZES}  # loads the saved looks
        rows, feats = [], []
        for n, s in enumerate(val):
            source = g1.source_image(s["path"])
            bases = [g1.degraded(source, s["source_sha256"], a, v) for a, v in g1.CONDITIONS]
            keys, views = [], {128: [], 512: []}
            for (axis, severity), base in zip(g1.CONDITIONS, bases):
                small = g1.view(base, 128)
                feats.append({"source_sha256": s["source_sha256"], "axis": axis, "severity": severity, **f2.features(small)})
                for r in CLASSICAL:
                    keys.append((axis, severity, r))
                    views[128].append(cp.restore(restorers, small, r))
                    views[512].append(cp.restore(restorers, base, r))
            restored = sl.run(net, bases)
            for (axis, severity), image in zip(g1.CONDITIONS, restored):
                keys.append((axis, severity, NET))
                views[128].append(g1.view(image, 128))
                views[512].append(image)
            probs = {}
            for size in cp.SIZES:
                runner, calibration = runners[size]
                probs[size] = calibration.apply(cp.predict(runner, [to_tensor(np.ascontiguousarray(v)) for v in views[size]]))
            for i, (axis, severity, r) in enumerate(keys):
                rows.append({"source_sha256": s["source_sha256"], "category": category, "label": int(s["label"]),
                             "axis": axis, "severity": severity, "restoration": r,
                             "p128": float(probs[128][i]), "p512": float(probs[512][i])})
            if n % 40 == 0:
                print(f"  {category} {n + 1}/{len(val)}", flush=True)
        for path, frame in ((target, rows), (ftarget, feats)):
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(frame).to_csv(tmp, index=False)
            os.replace(tmp, path)
        print("done", category, flush=True)
        del runners
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
