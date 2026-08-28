from scripts.tune_ppo import passes_learning_gate


def test_learning_gate_requires_sustained_improvement_and_nontrivial_actions():
    assert passes_learning_gate(
        pre_score=0.40,
        mid_score=0.50,
        final_score=0.52,
        mean_steps=1.2,
        stop_fraction=0.4,
    )
    assert not passes_learning_gate(
        pre_score=0.52,
        mid_score=0.50,
        final_score=0.52,
        mean_steps=1.2,
        stop_fraction=0.4,
    )
    assert not passes_learning_gate(
        pre_score=0.40,
        mid_score=0.55,
        final_score=0.52,
        mean_steps=1.2,
        stop_fraction=0.4,
    )
    assert not passes_learning_gate(
        pre_score=0.40,
        mid_score=0.50,
        final_score=0.52,
        mean_steps=0.0,
        stop_fraction=1.0,
    )
