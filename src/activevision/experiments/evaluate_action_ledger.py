"""Summarise the offline action ledger and its label-aware oracle ceiling."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.decision.voi import select_greedy_actions, summarize_greedy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--ledger", type=Path, default=Path("outputs/mvtec/action_ledger.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/mvtec/action_ledger_summary.json")
    )
    args = parser.parse_args(argv)
    table = pd.read_csv(args.ledger)
    selected = select_greedy_actions(
        table, score_column="utility", allow_oracle=True
    )
    summary = summarize_greedy(table, selected)
    action_mix = {
        str(key): int(value)
        for key, value in selected["action_key"].value_counts().sort_index().items()
    }
    atomic_write_json(
        args.output,
        {
            "status": "oracle_ceiling_not_implementable",
            "scope": "validation_initial_state_actions",
            "ledger": str(args.ledger.resolve()),
            "ledger_sha256": sha256_file(args.ledger),
            "oracle": summary.as_dict(),
            "action_mix": action_mix,
            "next_required_result": (
                "held-out predicted_utility; do not treat this label-aware ceiling "
                "as a deployable policy"
            ),
            "provenance": experiment_provenance(
                args.config, experiment="evaluate_action_ledger"
            ),
        },
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
