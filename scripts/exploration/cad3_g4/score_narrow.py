"""Exploration for g4, report-only: validation and development ledgers under the narrowed population (clean, and
lowlight and blur at severities 3, 4 and 5), scored by g3's frozen scorer (looks, classical restorations, task2,
gate statistics), with g1's degradation seeds. Never reads calibration or the hold-out.

Usage: py -3.14 -I scripts/exploration/cad3_g4/score_narrow.py <out_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

from activevision.experiments import cad3_g3 as g3

CONDITIONS = (("clean", 0), ("lowlight", 3), ("lowlight", 4), ("lowlight", 5), ("blur", 3), ("blur", 4), ("blur", 5))


def main(out):
    from activevision.rl.config import load_rl_config
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    g3.CONDITIONS = CONDITIONS  # score() and validate_ledger() read the module's conditions
    plan = json.loads(Path("outputs/cad3_g1/plan.json").read_text())
    reserved = set(plan["reserved_confirmation_hashes"])
    config, _, _ = load_rl_config(Path(plan["config"]))
    for split, pool in (("validation", "val"), ("development", "development")):
        def sources_for(category, pool=pool):
            rows = plan["categories"][category][pool]
            if reserved & {r["source_sha256"] for r in rows}:
                raise ValueError("hold-out source in an exploration pool")
            return rows
        w = g3._score_split(Path("outputs/cad3_g3/plan.json"), config, split, sources_for, out / "blocks")
        w.to_csv(out / f"{split}_ledger.csv", index=False, lineterminator="\n")
        print(f"{split}: {len(w)} states", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
