import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from activevision.artifacts import sha256_file
from activevision.decision.ranking import RankedVOIEstimator, RankerConfig, calibrate_ranked_harm_threshold, model_contract
from activevision.experiments import confirmation_v5 as workflow
from activevision.experiments.evaluate_results_v5 import evaluate_result
from activevision.experiments import inspect_image_v5 as image_demo
from activevision.rl.env import EnvConfig
from activevision.rl.inference import ViewPrediction
from tests.test_v5_lifecycle import populations


class FakeClassifier:
    def __init__(self, *args, **kwargs):
        pass

    def load_state_dict(self, state):
        pass


class FakePredictor:
    def __init__(self, *args, **kwargs):
        pass

    def predict_view(self, image, resolution):
        return ViewPrediction(prob=.7, confidence=.7, embedding=np.array([1., 0.]))


def test_seal_generate_resume_evaluate_and_exposure_tracking(tmp_path, monkeypatch):
    def save(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    rows = []
    for i in range(2):
        path = tmp_path / f"source{i}.png"
        Image.fromarray(np.full((32, 32, 3), i * 100, dtype=np.uint8)).save(path)
        rows.append({"confirmation_id": str(i), "dataset_id": "external-test", "category": "external",
                     "sample_path": str(path), "source_sha256": sha256_file(path)})
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"confirmation_id": ["0", "1"], "label": [0, 1]}).to_csv(labels, index=False)
    exposure = save("exposure.json", {"manifest_sha256": sha256_file(manifest), "custodian": "fixture",
        "acquisition_uri": "test:fixture", "acquired_at": "2026-09-01T00:00:00+00:00",
        "declared_at": "2026-09-02T00:00:00+00:00", "used_for_development": False, "prior_model_evaluations": 0})
    protocol = __import__("pathlib").Path("configs/voi_protocol_v5.yaml")
    frozen = save("frozen.json", {"schema_version": 5, "model_contract": model_contract(),
        "confirmation_contract": {"min_sources": 1}, "input_hashes": {
            "unified_ledger": "training-fixture", "external_confirmation_manifest": sha256_file(manifest),
            "exposure_record": sha256_file(exposure), "protocol": sha256_file(protocol)}})
    dev, cal = populations()
    estimator = RankedVOIEstimator(RankerConfig(5, 1, max_iter=5)).fit(dev)
    calibrate_ranked_harm_threshold(cal, estimator, max_harmful_action_rate=.1, grid_size=3)
    model = tmp_path / "model.joblib"
    joblib.dump(estimator, model)
    summary = save("summary.json", {"status": "VOI_V5_FITTED_CONFIRMATION_PENDING",
        "metrics": {"safety_calibration": estimator.safety_calibration},
        "model_sha256": sha256_file(model), "frozen_protocol_sha256": sha256_file(frozen),
        "input_sha256": "training-fixture",
        "provenance": {"config_sha256": sha256_file(__import__("pathlib").Path("configs/mvtec.yaml"))}})
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"backbone": "fake", "state_dict": {}, "calibration": {"0": {"temperature": 1., "threshold": .5}}}, checkpoint)
    plan = save("plan.json", {"checkpoints": {"external": {"0": str(checkpoint)}}, "severities": [0],
        "checkpoint_mapping_rationale": {"external": "Synthetic classifier for orchestration testing only"},
        "baseline_rationale": "Synthetic fixed inspection sequence", "uses_confirmation_outcomes_for_selection": False,
        "fixed_action_keys": ["resolution:96"], "cascade_action_keys": ["stop", "resolution:96"], "cascade_confidence": .8})
    seal = tmp_path / "seal.json"
    args = ["seal", "--seal", str(seal)]
    for key, value in {"manifest": manifest, "labels": labels, "exposure-record": exposure,
        "protocol": protocol, "frozen-protocol": frozen, "model": model, "summary": summary,
        "plan": plan, "config": "configs/mvtec.yaml"}.items():
        args.extend([f"--{key}", str(value)])
    with pytest.raises(ValueError, match="STOP-only"):
        workflow.main(args)
    assert not seal.exists()
    # This tiny fixture cannot certify useful actions. Test the remaining
    # orchestration independently; real screening is tested above and separately.
    real_screen = workflow.require_useful_calibration
    monkeypatch.setattr(workflow, "require_useful_calibration", lambda *args: None)
    assert workflow.main(args) == 0
    monkeypatch.setattr(workflow, "BinaryClassifier", FakeClassifier)
    monkeypatch.setattr(workflow, "ClassifierRunner", FakeClassifier)
    monkeypatch.setattr(workflow, "BatchedPredictor", FakePredictor)
    monkeypatch.setattr(workflow, "load_rl_config", lambda path: (
        SimpleNamespace(device="cpu", batch_size=2, degrade_axis=None),
        EnvConfig(base_resolution=96, resolution_levels=(64, 96)), None))
    ledger = tmp_path / "ledger.csv"
    registry = tmp_path / "attempts"
    tail = ["--seal", str(seal), "--ledger", str(ledger), "--registry", str(registry)]
    monkeypatch.setattr(workflow, "require_useful_calibration", real_screen)
    for stage in ("generate", "evaluate"):
        with pytest.raises(ValueError, match="STOP-only"):
            workflow.main([stage, *tail])
        assert not registry.exists()
        assert not ledger.exists()
    monkeypatch.setattr(workflow, "require_useful_calibration", lambda *args: None)
    assert workflow.main(["generate", *tail]) == 0
    first = sha256_file(ledger)
    assert workflow.main(["generate", *tail]) == 0
    assert sha256_file(ledger) == first
    assert workflow.main(["evaluate", *tail]) == 0
    report = json.loads((registry / "result-000003.json").read_text())
    assert report["metrics"]["sources"] == 2
    assert report["attempt"]["context"] == "first_sealed_evaluation"
    assert report["publication_claim_authorized"] is False
    verdict = evaluate_result(seal, registry / "result-000003.json", registry)
    assert verdict["inspection_status"] == "NO_GO"
    assert not verdict["research_training_authorized"]
    assert verdict["input_hashes"]["seal"] == sha256_file(seal)
    assert workflow.main(["evaluate", *tail]) == 0
    assert json.loads((registry / "result-000004.json").read_text())["attempt"]["context"] == "corrective"
    monkeypatch.setattr(image_demo, "BinaryClassifier", FakeClassifier)
    monkeypatch.setattr(image_demo, "ClassifierRunner", FakeClassifier)
    monkeypatch.setattr(image_demo, "BatchedPredictor", FakePredictor)
    monkeypatch.setattr(image_demo, "load_rl_config", workflow.load_rl_config)
    demo = tmp_path / "image_demo"
    assert image_demo.main(["--image", rows[0]["sample_path"], "--checkpoint", str(checkpoint),
        "--model", str(model), "--summary", str(summary), "--frozen-protocol", str(frozen),
        "--category", "external", "--output", str(demo)]) == 0
    assert (demo / "selected_view.png").is_file()
    decision = json.loads((demo / "decision.json").read_text())
    assert decision["classifier_calls"] == 1
    assert decision["input_hashes"]["image"] == rows[0]["source_sha256"]
    labels.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="sealed file changed"):
        workflow.main(["evaluate", *tail])
