"""Durable, exclusive exposure reservations shared across protocol versions."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path


def reserve_attempt(directory: Path, *, sources, model_hash, protocol_hash, seal_hash, stage):
    directory.mkdir(parents=True, exist_ok=True)
    sources = set(sources)
    if not sources or stage not in ("generation", "evaluation"):
        raise ValueError("invalid exposure attempt")
    while True:
        previous = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("attempt-*.json"))]
        overlapping = [p for p in previous if sources & set(p["source_hashes"])]
        # Generation under this exact sealed model is allowed before its first score.
        corrective = any(p["stage"] == "evaluation" or p["seal_hash"] != seal_hash for p in overlapping)
        event = {"index": len(previous) + 1, "stage": stage,
                 "source_hashes": sorted(sources), "model_hash": model_hash,
                 "protocol_hash": protocol_hash, "seal_hash": seal_hash,
                 "context": "corrective" if corrective else "first_sealed_evaluation",
                 "reserved_at": datetime.now(timezone.utc).isoformat(),
                 "status": "exposure_reserved_before_outcomes"}
        path = directory / f"attempt-{len(previous) + 1:06d}.json"
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(event, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            return event
        except FileExistsError:
            continue
