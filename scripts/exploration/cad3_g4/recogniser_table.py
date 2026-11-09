"""Exploration for g4: the recogniser's training table under the narrowed population. Training pool only: the same
500 sources per category as g3's table (recogniser_data.py's sample), each under clean and lowlight and blur at
severities 3, 4 and 5 with fresh seeds, described by g3's frozen gate statistics. Reads no other pool.

Usage: py -3.14 -I scripts/exploration/cad3_g4/recogniser_table.py <out.csv> <workers>
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.data.mvtec import load_image
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3_gate as gate

CONDITIONS = (("clean", 0), ("lowlight", 3), ("lowlight", 4), ("lowlight", 5), ("blur", 3), ("blur", 4), ("blur", 5))
SEED = 20261109


def job(item):
    category, row, index = item
    rng = np.random.default_rng([SEED, index])
    clean = load_image(g1.cache_path(g1.OUTPUT, row))
    out = []
    for axis, severity in CONDITIONS:
        image = g1.degraded(clean, row["source_sha256"], axis, severity, seed=int(rng.integers(2 ** 31))) if severity else clean
        out.append({"category": category, "source_sha256": row["source_sha256"], "axis": axis, "severity": severity,
                    **gate.statistics(g1.view(image, g1.LOOK))})
    return out


def main(target, workers):
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    items, index = [], 0
    for category, split in sorted(plan["categories"].items()):
        rows = split["train"]
        rng = np.random.default_rng([20261110, len(items)])  # recogniser_data.py's sample of 500 per category
        for i in sorted(rng.choice(len(rows), size=min(500, len(rows)), replace=False)):
            items.append((category, rows[int(i)], index))
            index += 1
    if reserved & {r["source_sha256"] for _, r, _ in items}:
        raise ValueError("hold-out source in the training sample")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for part in pool.map(job, items, chunksize=8) for r in part]
    pd.DataFrame(rows).to_csv(target, index=False, lineterminator="\n")
    print("rows", len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
