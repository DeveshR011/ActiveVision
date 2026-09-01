"""Append-only lineage for evaluations against a frozen test population."""

from __future__ import annotations

import json
from pathlib import Path

from activevision.artifacts import atomic_write_json


def record_evaluation_attempt(
    path: Path,
    *,
    protocol_hash: str,
    population_hash: str,
    model_hash: str,
    model_summary_hash: str,
    gate_status: str,
) -> tuple[str, dict[str, object]]:
    """Record one unique model evaluation and classify test reuse automatically."""
    if path.is_file():
        registry = json.loads(path.read_text(encoding="utf-8"))
        if registry.get("schema_version") != 1:
            raise ValueError("unsupported VOI evaluation-attempt registry schema")
    else:
        registry = {"schema_version": 1, "attempts": []}
    attempts = registry.setdefault("attempts", [])
    identity = (protocol_hash, population_hash, model_hash, model_summary_hash)
    for attempt in attempts:
        existing = (
            attempt["protocol_hash"],
            attempt["population_hash"],
            attempt["model_hash"],
            attempt["model_summary_hash"],
        )
        if existing == identity:
            return str(attempt["evaluation_context"]), registry
    prior_population_uses = sum(
        attempt.get("protocol_hash") == protocol_hash
        and attempt.get("population_hash") == population_hash
        for attempt in attempts
    )
    context = "confirmatory" if prior_population_uses == 0 else "corrective"
    attempts.append(
        {
            "attempt_index": len(attempts) + 1,
            "protocol_hash": protocol_hash,
            "population_hash": population_hash,
            "model_hash": model_hash,
            "model_summary_hash": model_summary_hash,
            "gate_status": gate_status,
            "evaluation_context": context,
            "publication_confirmatory": context == "confirmatory",
        }
    )
    atomic_write_json(path, registry)
    return context, registry
