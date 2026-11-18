"""Check the deployment inspector against the confirmed hold-out outcomes, state by state.

This is an implementation check, not a second evaluation: nothing is fitted or chosen from it, and the comparison
target is the outcome file the one confirmation wrote (outputs/cad3_g5_confirmation/applied.csv). The inspector runs
each hold-out state through the exported bundle, one capture at a time, and its restoration, second-look choice,
decision, confidence, cost and review verdict are compared with the recorded ones. The research scorer ran in batches
under mixed precision, so probabilities can differ in the third decimal; a state whose confidence sits that close to a
threshold may take a different path.

Either runtime: a PyTorch bundle runs on the GPU when there is one, an ONNX bundle on ONNX Runtime (the CPU here).

Run from the repository root: py -3.14 -I scripts/deploy/parity.py <bundle> <out.json>
    artifacts/deploy_parity_cad3_g5.json        outputs/deploy/cad3_g5       (PyTorch)
    artifacts/deploy_parity_cad3_g5_onnx.json   outputs/deploy/cad3_g5_onnx  (ONNX)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.deploy import bundle as bundles
from activevision.deploy import inspector as runtime
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5


def main(bundle_path, out):
    bundle = bundles.load(bundle_path)
    seal = g5.load_seal(g5.ROOT / g5.SEAL)
    if bundle.manifest["authorization"]["seal_sha256"] != bundles.sha256_file(g5.ROOT / g5.SEAL):
        raise ValueError("the bundle was exported under a different seal")
    recorded = pd.read_csv(g5.ROOT / g5.CONFIRMATION / "applied.csv").set_index("state_id")
    manifest = pd.read_csv(seal["files"]["manifest"]["path"])
    inspector = runtime.Inspector(bundle)
    rows = []
    for n, source in enumerate(manifest.itertuples()):
        capture, digest = runtime.read_capture(source.path)
        if digest != source.source_sha256:
            raise ValueError(f"{source.path} is not the sealed source")
        for axis, severity in g4.conditions(digest):
            state = g4.g1.state_id(digest, axis, severity)
            decision = inspector.inspect(g4.g1.degraded(capture, digest, axis, severity), source.category)
            rows.append({"state_id": state, **decision.to_dict()})
        if (n + 1) % 150 == 0:
            print(f"{n + 1} of {len(manifest)} sources", flush=True)
    mine = pd.DataFrame(rows).set_index("state_id")
    theirs = recorded.loc[mine.index]
    correct = ((mine.probability >= .5).astype(int) == theirs.label).astype(int)
    threshold = seal["review_threshold"]["threshold"]
    same = {"restoration": mine.restoration == theirs.restoration, "second_look": mine.second_look == theirs.reinspect,
            "decision": correct == theirs.final_correct,
            "review_verdict": mine.automated == ((1 - theirs.final_conf) <= threshold)}
    every = np.logical_and.reduce([v.to_numpy() for v in same.values()])
    automated = mine.automated.to_numpy()
    theirs_automated = ((1 - theirs.final_conf) <= threshold).to_numpy()
    record = {
        "scope": "implementation parity of the deployment inspector with the recorded confirmation outcomes; "
                 "not a second evaluation",
        "bundle_sha256": bundle.sha256, "seal_sha256": bundle.manifest["authorization"]["seal_sha256"],
        "device": inspector.device, "states": int(len(mine)), "sources": int(len(manifest)),
        "identical_states": int(every.sum()), "identical_share": float(every.mean()),
        "states_the_scope_guard_sent_to_review": int((~mine.in_scope).sum()),
        "agreement": {k: float(v.mean()) for k, v in same.items()},
        "max_confidence_gap": float(np.abs(mine.confidence - theirs.final_conf).max()),
        "mean_confidence_gap": float(np.abs(mine.confidence - theirs.final_conf).mean()),
        "max_cost_gap_where_paths_agree": float(np.abs(mine.cost_units - theirs.cost)[
            (same["restoration"] & same["second_look"]).to_numpy()].max()),
        "inspector": {"accuracy": float(correct.mean()), "automated_coverage": float(automated.mean()),
                      "automated_error_rate": float(1 - correct.to_numpy()[automated].mean()),
                      "mean_cost_units": float(mine.cost_units.mean()),
                      "median_seconds": float(mine.seconds.median()), "p95_seconds": float(mine.seconds.quantile(.95))},
        "recorded": {"accuracy": float(theirs.final_correct.mean()), "automated_coverage": float(theirs_automated.mean()),
                     "automated_error_rate": float(1 - theirs.final_correct.to_numpy()[theirs_automated].mean()),
                     "mean_cost_units": float(theirs.cost.mean())}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="\n") as handle:
        handle.write(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
