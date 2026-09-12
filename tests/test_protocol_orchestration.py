from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import pytest

from scripts.run_all import main as legacy_main


def test_protocol_runner_keeps_training_behind_ordered_fail_closed_gates() -> None:
    script = Path("scripts/run_pretraining_protocol.ps1").read_text(encoding="utf-8")
    boundary = script.index("if (-not $StartTraining)")
    fit = script.index('Invoke-Logged "voi_model_fit"')
    gate = script.index('Invoke-Logged "voi_go_no_go"')
    guard = script.index("if (-not $voiGate.ppo_authorized)")
    ppo = script.index('Invoke-Logged "ppo_pilot_pill"')
    assert boundary < fit < gate < guard < ppo
    assert script.index('Invoke-UnlessComplete "paired_cascade"') < boundary
    assert script.index('Invoke-UnlessComplete "sequential_oracle"') < boundary
    assert script.index('Invoke-Logged "freeze_voi_protocol"') < boundary
    assert script.count('"--authorize-training"') >= 3
    assert "function Invoke-UnlessComplete" in script
    for stage in (
        "consistency_stochastic",
        "consistency_diffusion",
        "action_ledger",
        "restoration_divergence",
        "paired_cascade",
        "sequential_oracle",
    ):
        assert f'Invoke-UnlessComplete "{stage}"' in script


def test_legacy_runner_refuses_accidental_execution() -> None:
    assert legacy_main([]) == 2


@pytest.mark.skipif(shutil.which("powershell") is None, reason="Windows PowerShell required")
@pytest.mark.parametrize("start,failed", [(False, False), (True, False), (True, True)])
def test_actual_v5_runner_routes_without_ppo(tmp_path, start, failed):
    runner = Path("scripts/run_pretraining_protocol.ps1").resolve()
    # Substitute only the native Python invocation; execute the actual PS runner.
    command = "function py { Write-Output ($args -join '|'); $global:LASTEXITCODE = " + ("3" if failed else "0") + " }; "
    command += f"& '{str(runner).replace(chr(39), chr(39)*2)}' -VOIVersion 5 -RunDirectory '{str(tmp_path).replace(chr(39), chr(39)*2)}'"
    if start:
        command += " -StartTraining"
    result = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command], capture_output=True, text=True, timeout=30)
    assert (tmp_path / "voi_v5_readiness.log").is_file(), result.stderr
    assert (result.returncode != 0) == failed, result.stdout + result.stderr
    assert "tune_ppo" not in result.stdout
    assert "audit_voi_model" not in result.stdout
    if start and not failed:
        assert "--fit|--authorize-training" in result.stdout
    else:
        assert "--authorize-training" not in result.stdout
