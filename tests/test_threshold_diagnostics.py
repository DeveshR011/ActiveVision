import numpy as np
import pytest

from activevision.experiments.diagnose_voi_thresholds import diagnose
from tests.test_voi_ranking import _ledger


def test_diagnostic_separates_harm_mask_from_confidence_failure():
    table = _ledger("calibration", groups=4)
    scores = np.tile([0, 0.1], 4)
    harm = np.tile([0, 0.93], 4)
    result = diagnose(table, scores, harm)
    assert len(result["thresholds"]) == 102
    assert result["positive_utility_candidates"] == 4
    below = result["thresholds"][91]
    assert below["harm_rejected_positive_candidates"] == 4
    assert below["action_rate"] == 0
    last = result["thresholds"][-1]
    assert last["action_rate"] == 1
    assert last["observed_source_mean_harm"] == pytest.approx(0.02)
    assert last["confidence_bound_rejected"] is True


def test_diagnostic_never_accepts_test_rows():
    with pytest.raises(ValueError, match="calibration only"):
        diagnose(_ledger("test"), np.zeros(24), np.zeros(24))
