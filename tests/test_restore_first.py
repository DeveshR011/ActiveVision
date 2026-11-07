"""Restore-first charges only the restoration and learns from image statistics alone."""

import numpy as np
import pandas as pd
import pytest

from activevision.decision import restore_first as rf

TIERS = {"CLASSICAL": 0.1568, "SUPER_RESOLUTION": 11.7735}


def test_prices_drop_the_second_classifier_pass():
    prices = rf.restore_first_prices(TIERS, ("stop", "classical:clahe", "esrgan"))
    assert prices == {"stop": 0.0, "classical:clahe": 0.1568, "esrgan": 11.7735}
    with pytest.raises(ValueError, match="no price"):
        rf.restore_first_prices(TIERS, ("diffusion",))


def test_reprice_rederives_utility_from_correctness():
    rows = pd.DataFrame({"action_key": ["stop", "classical:clahe", "classical:clahe"], "before_correct": [1, 0, 1],
                         "after_correct": [1, 1, 0], "expected_utility": [9., 9., 9.]})
    priced = rf.reprice(rows, {"stop": 0., "classical:clahe": .1568}, .05)
    assert list(priced.expected_utility.round(5)) == [0., round(1 - .05 * .1568, 5), round(-1 - .05 * .1568, 5)]
    assert list(priced.helpful) == [0, 1, 0] and list(priced.harmful) == [0, 0, 1]


def test_gate_fixes_dark_states_out_of_fold():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(300):
        dark = s % 4 == 0
        features = {"luma_mean": rng.uniform(.02, .08) if dark else rng.uniform(.3, .7), "luma_std": rng.uniform(),
                    "log_laplacian_var": rng.normal(), "noise_mad": rng.uniform(), "blockiness": rng.uniform(.9, 1.1)}
        for action in ("stop", "classical:clahe"):
            after = int(dark and action == "classical:clahe") if dark else 1
            rows.append({"state_id": f"s{s}", "source_sha256": f"src{s}", "action_key": action, **features,
                         "before_correct": 0 if dark else 1, "after_correct": after})
    priced = rf.reprice(pd.DataFrame(rows), {"stop": 0., "classical:clahe": .1568}, .05)
    selected = rf.out_of_fold(priced, lambdas=(1.,))[1.]
    chosen = selected.set_index("state_id").action_key
    dark_ids = {f"s{s}" for s in range(0, 300, 4)}
    assert (chosen[chosen.index.isin(dark_ids)] == "classical:clahe").mean() > .95
    assert (chosen[~chosen.index.isin(dark_ids)] == "stop").mean() > .9
