"""Exploration: gate features for the degradation recogniser, from the classifier training pools of all seven
categories. Each sampled training source gets the eleven protocol conditions with fresh seeds (not the development
or hold-out degradation seeds); features are r1.view_features of the 128 px view, as the gate sees them.
Reads no development, calibration or hold-out source."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.data.mvtec import load_image
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import restoration_r1 as r1

SEED, PER_CATEGORY = 20261110, 500


def one(job):
    category, row, index = job
    rng = np.random.default_rng([SEED, index])
    clean = load_image(g1.cache_path(g1.OUTPUT, row))
    out = []
    for axis, severity in g1.CONDITIONS:
        image = g1.degraded(clean, row["source_sha256"], axis, severity, seed=int(rng.integers(2 ** 31))) if severity else clean
        out.append({"category": category, "source_sha256": row["source_sha256"], "axis": axis, "severity": severity,
                    **r1.view_features(g1.view(image, g1.LOOK))})
    return out


def main(target):
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    held = {s["source_sha256"] for c in plan["categories"].values() for s in c["development"] + c["calibration"]}
    jobs, index = [], 0
    for category, split in sorted(plan["categories"].items()):
        rows = split["train"]
        if {r["source_sha256"] for r in rows} & (reserved | held):
            raise ValueError("a development, calibration or hold-out source is in the training pool")
        rng = np.random.default_rng([SEED, len(jobs)])
        for i in sorted(rng.choice(len(rows), size=min(PER_CATEGORY, len(rows)), replace=False)):
            jobs.append((category, rows[int(i)], index))
            index += 1
    with ProcessPoolExecutor(max_workers=6) as pool:
        records = [r for part in pool.map(one, jobs, chunksize=8) for r in part]
    pd.DataFrame(records).to_csv(target, index=False)
    print("rows", len(records))


if __name__ == "__main__":
    main(sys.argv[1])
