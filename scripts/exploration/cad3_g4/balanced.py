"""Exploration for g4, report-only: the fault-balanced population. Each source appears clean, once under lowlight and
once under blur, each at a severity in {3, 4, 5} drawn from sha256("g4:severity:" + axis + ":" + source_sha256), so
clean, lowlight and blur weigh a third each. Built by subsetting the narrowed validation and development ledgers
(score_narrow.py), then judged by narrow_rules.py's code. Development and validation pools only.

Usage: py -3.14 -I scripts/exploration/cad3_g4/balanced.py <narrow_dir> <recogniser_table> <out_dir>
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import narrow_rules as nr  # noqa: E402

SEVERITIES = (3, 4, 5)
BALANCED = (("clean", 0), ("lowlight", "s"), ("blur", "s"))  # three states per source


def severity(axis, source_sha256):
    return SEVERITIES[int(hashlib.sha256(f"g4:severity:{axis}:{source_sha256}".encode()).hexdigest(), 16) % 3]


def subset(w):
    drawn = np.array([int(v) == severity(a, s) for a, v, s in zip(w.axis, w.severity, w.source_sha256)])
    keep = (w.axis == "clean").to_numpy() | drawn
    return w[keep].reset_index(drop=True)


def main(narrow, table, out):
    narrow, out = Path(narrow), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "development"):
        subset(pd.read_csv(narrow / f"{split}_ledger.csv")).to_csv(out / f"{split}_ledger.csv", index=False,
                                                                   lineterminator="\n")
    nr.CONDITIONS = BALANCED
    nr.main(out, table, out / "rules.json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
