"""features_v2.main's two tables, recomputed with features_v3 (the faster implementation of the same statistics):
dev_features_v3.csv (every development state) and recogniser_train_features_v3.csv (recogniser_data.py's training-pool
sample, with g1's v1 statistics too). Reads no calibration or hold-out source."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import features_v3 as f3  # noqa: E402

from activevision.data.mvtec import load_image  # noqa: E402
from activevision.experiments import cad3_g1 as g1  # noqa: E402
from activevision.experiments import restoration_r1 as r1  # noqa: E402


def dev_job(job):
    category, row = job
    source = g1.source_image(row["path"])
    return [{"source_sha256": row["source_sha256"], "axis": a, "severity": v,
             **f3.features(g1.view(g1.degraded(source, row["source_sha256"], a, v), g1.LOOK))} for a, v in g1.CONDITIONS]


def train_job(job):
    category, row, index = job
    rng = np.random.default_rng([20261110, index])
    clean = load_image(g1.cache_path(g1.OUTPUT, row))
    out = []
    for axis, severity in g1.CONDITIONS:
        image = g1.degraded(clean, row["source_sha256"], axis, severity, seed=int(rng.integers(2 ** 31))) if severity else clean
        view = g1.view(image, g1.LOOK)
        out.append({"category": category, "source_sha256": row["source_sha256"], "axis": axis, "severity": severity,
                    **r1.view_features(view), **f3.features(view)})
    return out


def main(dev_target, train_target, workers):
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    dev_jobs = [(c, r) for c, s in sorted(plan["categories"].items()) for r in s["development"]]
    if reserved & {r["source_sha256"] for _, r in dev_jobs}:
        raise ValueError("reserved source in development")
    train_jobs, index = [], 0
    for category, split in sorted(plan["categories"].items()):
        rows = split["train"]
        rng = np.random.default_rng([20261110, len(train_jobs)])
        for i in sorted(rng.choice(len(rows), size=min(500, len(rows)), replace=False)):
            train_jobs.append((category, rows[int(i)], index))
            index += 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dev = [r for part in pool.map(dev_job, dev_jobs, chunksize=4) for r in part]
        pd.DataFrame(dev).to_csv(dev_target, index=False)
        print("dev rows", len(dev), flush=True)
        train = [r for part in pool.map(train_job, train_jobs, chunksize=8) for r in part]
        pd.DataFrame(train).to_csv(train_target, index=False)
        print("train rows", len(train), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
