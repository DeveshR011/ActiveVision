from __future__ import annotations

from pathlib import Path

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
