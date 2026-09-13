"""Verify a sealed paired evaluation and issue a v5 inspection/results verdict."""

import argparse
import json
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.verdict_v5 import inspection_verdict
from activevision.experiments.confirmation_v5 import load_seal


def evaluate_result(seal_path, result_path, registry):
    seal = load_seal(seal_path)
    report = json.loads(result_path.read_text(encoding="utf-8"))
    if report.get("status") != "V5_PAIRED_INSPECTION_EVALUATED":
        raise ValueError("expected a completed v5 paired inspection result")
    event = report["attempt"]
    reservation = registry / f"attempt-{int(event['index']):06d}.json"
    if json.loads(reservation.read_text(encoding="utf-8")) != event:
        raise ValueError("evaluation attempt does not match its registry reservation")
    expected = {"seal_hash": sha256_file(seal_path), "model_hash": seal["files"]["model"]["sha256"],
                "protocol_hash": seal["files"]["frozen_protocol"]["sha256"], "stage": "evaluation"}
    if any(event.get(key) != value for key, value in expected.items()):
        raise ValueError("evaluation is not bound to this sealed model/protocol")
    if set(event["source_hashes"]) != set(seal["source_hashes"]):
        raise ValueError("evaluation population does not match seal")
    outcomes_path = result_path.with_suffix(".csv")
    if report.get("outcomes_sha256") != sha256_file(outcomes_path):
        raise ValueError("paired outcome hash mismatch")
    outcomes = pd.read_csv(outcomes_path, dtype={"sample_id": str})
    if set(outcomes.sample_id) != set(seal["source_hashes"]):
        raise ValueError("paired outcomes omit or add sources")
    frozen = json.loads(Path(seal["files"]["frozen_protocol"]["path"]).read_text(encoding="utf-8"))
    protocol = load_voi_protocol(Path(seal["files"]["protocol"]["path"]))
    verdict = inspection_verdict(outcomes, protocol.go_no_go,
        min_sources=int(frozen["confirmation_contract"]["min_sources"]), context=event["context"])
    return {**verdict, "input_hashes": {"seal": sha256_file(seal_path),
        "result": sha256_file(result_path), "outcomes": sha256_file(outcomes_path)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path("artifacts/voi_confirmation_attempts_v5"))
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new verdict filename")
    verdict = evaluate_result(args.seal, args.result, args.registry)
    atomic_write_json(args.output, verdict)
    print(f"Inspection: {verdict['inspection_status']}; research: {verdict['research_status']}; deployment: {verdict['deployment_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
