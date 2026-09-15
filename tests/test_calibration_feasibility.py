import math
import json
from pathlib import Path

import pytest

from activevision.decision.ranking_safety import calibration_design, calibration_feasibility


def test_versioned_design_matches_runtime():
    assert json.loads(Path("configs/voi_calibration_design_v1.json").read_text()) == calibration_design()


def test_real_population_cannot_certify_non_stop():
    result = calibration_feasibility(186)
    assert result["risk_sources"] == 93
    assert result["minimum_risk_sources"] == 382
    assert result["zero_empirical_harm_bound_floor"] == pytest.approx(0.20241426018)
    assert not result["non_stop_feasible"]


def test_exact_odd_and_balanced_boundaries():
    assert not calibration_feasibility(762)["non_stop_feasible"]
    assert calibration_feasibility(763)["non_stop_feasible"]
    assert calibration_feasibility(764)["non_stop_feasible"]
    assert calibration_feasibility(0)["zero_empirical_harm_bound_floor"] is None


@pytest.mark.parametrize("kwargs", [{"max_risk": 0}, {"max_risk": math.nan},
                                    {"delta": 1}, {"threshold_count": 0}])
def test_invalid_design_fails_closed(kwargs):
    with pytest.raises(ValueError):
        calibration_feasibility(186, **kwargs)
