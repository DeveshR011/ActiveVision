import zipfile
from pathlib import Path
import shutil
import subprocess

import pandas as pd
import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.model import TARGET_ONLY_COLUMNS
from activevision.experiments import visa_workflow as workflow
from activevision.experiments import voi_joint_lifecycle as lifecycle
from tests.test_joint_lifecycle import fixture_freeze
from tests.test_voi_ranking import _ledger


@pytest.mark.parametrize("failed", [False, True])
def test_complete_lifecycle_release_resume_and_failed_gate(tmp_path, monkeypatch, failed):
    from activevision.experiments import visa_experiment
    frozen, _ = fixture_freeze(tmp_path, monkeypatch)

    def collect(args):
        _, binding = lifecycle.collection_binding(frozen)
        atomic_write_json(tmp_path / "calibration_lock.json", {
            "model_sha256": binding["model_sha256"], "plan_sha256": binding["plan_sha256"], "checkpoints": {}})

    monkeypatch.setattr(visa_experiment, "collect_calibration_locked", collect)
    lifecycle.collect(frozen)
    lifecycle.collect(frozen)  # Identical collection resumes; no policy substitution.
    if failed:
        original = lifecycle.verified_ledger

        def harmful(path, split):
            plan, rows, ledger = original(path, split)
            rows.loc[rows.action_kind != "STOP", "harmful_probability"] = 1.
            return plan, rows, ledger

        monkeypatch.setattr(lifecycle, "verified_ledger", harmful)
    release = tmp_path / "release"
    verdict = lifecycle.calibrate(frozen, release)
    assert verdict["status"] == ("CALIBRATION_NO_GO" if failed else "CALIBRATION_PASS")
    archive = tmp_path / "release.zip"
    workflow.export_release(release, archive)
    restored = tmp_path / "restored"
    workflow.restore_release(archive, restored)
    assert sha256_file(restored / "model.joblib") == sha256_file(frozen / "model.joblib")
    policy = lifecycle.LoadedJointPolicy(restored)
    candidates = _ledger(groups=1).drop(columns=list(TARGET_ONLY_COLUMNS), errors="ignore")
    if failed:
        with pytest.raises(ValueError, match="failed fresh calibration"):
            policy.decide(candidates)
    else:
        assert policy.decide(candidates)["action_kind"] == "RESOLUTION"
    with pytest.raises(FileExistsError):
        workflow.restore_release(archive, restored)
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(tampered, "w") as target:
        for name in source.namelist():
            target.writestr(name, b"changed" if name == "model.joblib" else source.read(name))
    with pytest.raises(ValueError, match="hash mismatch"):
        workflow.restore_release(tampered, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_archive_rejects_traversal_before_loading(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr("../model.joblib", "bad")
    with pytest.raises(ValueError, match="unsafe"):
        workflow.restore_release(archive, tmp_path / "restored")


@pytest.mark.skipif(shutil.which("powershell") is None, reason="Windows PowerShell required")
@pytest.mark.parametrize("stage,extra,success", [
    ("audit", "", True),
    ("fit-freeze", "", False),
    ("fit-freeze", "-StartTraining", True),
    ("collect", "", False),
    ("collect", "-AuthorizeCalibration", True),
    ("audit", "-EvaluateConfirmation", False),
])
def test_actual_visa_runner_no_mvtec_fallback(stage, extra, success):
    runner = Path("scripts/run_pretraining_protocol.ps1").resolve()
    command = "function py { Write-Output ($args -join '|'); $global:LASTEXITCODE = 0 }; "
    command += f"& '{runner}' -Dataset visa -VisaStage {stage} -VisaPlan plan.json -VisaFrozen frozen -VisaOutput output {extra}"
    result = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                            capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    assert "mvtec" not in result.stdout
    assert "tune_ppo" not in result.stdout
    if stage == "audit":
        assert "--authorize-training" not in result.stdout


def test_confirmation_preparation_same_category_immutable_and_no_evaluation(tmp_path, monkeypatch):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}")
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame({"category": ["fixture"]}).to_csv(manifest, index=False)
    checkpoint = tmp_path / "baseline_fixture_s0.pt"
    checkpoint.write_bytes(b"checkpoint")
    receipt = checkpoint.with_suffix(".json")
    atomic_write_json(receipt, {"plan_sha256": sha256_file(plan_path), "checkpoint_sha256": sha256_file(checkpoint)})
    plan = {"categories": {"fixture": {}}, "confirmation": str(manifest),
            "config": str(plan_path), "protocol": str(plan_path)}
    monkeypatch.setattr(lifecycle, "verify_plan", lambda path: plan)
    monkeypatch.setattr(lifecycle, "verified_ledger", lambda *args: (plan, _ledger(), plan_path))
    baselines = tmp_path / "baselines.json"
    settings = {"fixed_action_keys": ["stop", "resolution:96"], "cascade_action_keys": ["stop", "resolution:96"],
                "cascade_confidence": .8, "severities": [4], "baseline_rationale": "predeclared development-only settings",
                "uses_confirmation_outcomes_for_selection": False}
    atomic_write_json(baselines, settings)
    output = tmp_path / "seal.json"
    seal = workflow.prepare_confirmation(plan_path, baselines, output)
    assert seal["scope"] == "held_out_visa_not_unseen_dataset_transfer"
    assert not seal["confirmation_evaluated"]
    assert seal["settings"]["checkpoints"] == {"fixture": {"0": str(checkpoint.resolve())}}
    assert workflow.prepare_confirmation(plan_path, baselines, output) == seal
    settings["cascade_confidence"] = .9
    atomic_write_json(baselines, settings)
    with pytest.raises(FileExistsError):
        workflow.prepare_confirmation(plan_path, baselines, output)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="receipt mismatch"):
        workflow.prepare_confirmation(plan_path, baselines, tmp_path / "new.json")
