"""Exploration for g4, report-only, development pool only (per category, the first 2n/3 normal and n/3
anomalous sources in plan order; the plan lists normal sources first).

How much each degradation severity (1-5) costs the clean-trained 128 px looks, and how much the bound restorers
recover: accuracy of the first look unrestored, after classical:unsharp, and after task2 (which restores the 512 px
capture; the look sees its 128 px view). Decisions use g3's recalibration shifts for each look (fitted at g1's
severities 2 and 4, pooled), so heavier severities are scored with maps not fitted to them.

Usage: py -3.14 -I scripts/exploration/cad3_g4/severity_probe.py <out.csv> [per_category]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_restorer as restorer

AXES = ("blur", "downsample", "noise", "jpeg", "lowlight")
VARIANTS = ("none", "classical:unsharp", g3.LEARNED)


def main(out, per_category):
    import torch
    from activevision.rl.config import load_rl_config
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    config, _, _ = load_rl_config(Path(plan["config"]))
    maps = json.loads(Path("outputs/cad3_g3_policy/recalibration.json").read_text())["maps"]
    net, _ = restorer.load(g3.RESTORER, config.device)
    restorers = g1.Restorers()
    rows = []
    for category in g3.CATEGORIES:
        started = time.time()
        runner, calibration = g3.load_look(g3.look_path(category, g3.LOOK), config)
        pool = plan["categories"][category]["development"]
        chosen = ([s for s in pool if not int(s["label"])][:2 * per_category // 3]
                  + [s for s in pool if int(s["label"])][:per_category // 3])
        for s in chosen:
            source = g1.source_image(s["path"])
            conditions = [("clean", 0)] + [(a, v) for a in AXES for v in range(1, 6)]
            bases = [g1.degraded(source, s["source_sha256"], a, v) for a, v in conditions]
            views = []
            for base in bases:
                small = g1.view(base, g3.LOOK)
                views += [small, restorers.restore(small, "classical:unsharp")]
            learned = [g1.view(image, g3.LOOK) for image in restorer.restore(net, bases, config.device)]
            probs = calibration.apply(g3._predict(runner, views + learned))
            n = len(conditions)
            for i, (axis, severity) in enumerate(conditions):
                row = {"category": category, "source_sha256": s["source_sha256"], "label": int(s["label"]),
                       "axis": axis, "severity": severity}
                for name, p in (("none", probs[2 * i]), ("classical:unsharp", probs[2 * i + 1]),
                                (g3.LEARNED, probs[2 * n + i])):
                    z = g3.logit(p) - maps[category][f"{name}@{g3.LOOK}"]
                    row[name] = int((z >= 0) == bool(s["label"]))
                rows.append(row)
        del runner
        torch.cuda.empty_cache()
        print(f"{category}: {time.time() - started:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60)
