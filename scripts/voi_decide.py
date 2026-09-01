"""Select one safe VOI action from a JSON array of pre-action candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_json
from activevision.decision.inference import load_voi_policy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("outputs/mvtec/voi_model.joblib"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/mvtec/voi_model_audit.json"))
    parser.add_argument("--frozen-protocol", type=Path, default=Path("outputs/mvtec/voi_protocol_v4.json"))
    args = parser.parse_args(argv)
    candidates = pd.DataFrame(json.loads(args.input.read_text(encoding="utf-8")))
    policy = load_voi_policy(args.model, args.summary, args.frozen_protocol)
    atomic_write_json(args.output, policy.decide(candidates))
    print(f"VOI decision written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
