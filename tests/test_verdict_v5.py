from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from activevision.decision.protocol import load_voi_protocol
from activevision.decision.verdict_v5 import inspection_verdict


def test_inspection_pass_is_distinct_from_full_research_and_deployment():
    table = pd.DataFrame({"sample_id": ["a", "b"], "voi": [.2, .2], "stop": [0, 0], "cascade": [.1, .1], "harm": [0, 0]})
    rules = load_voi_protocol(Path("configs/voi_protocol_v5.yaml")).go_no_go
    result = inspection_verdict(table, rules, min_sources=2, context="first_sealed_evaluation")
    assert result["inspection_status"] == "PASS"
    assert result["research_status"] == "BLOCKED_MISSING_EVIDENCE"
    assert not result["ppo_authorized"] and not result["deployment_authorized"]
    corrective = inspection_verdict(table, rules, min_sources=2, context="corrective")
    assert corrective["inspection_status"] == "PASS"
    assert corrective["inspection_evidence_status"] == "CORRECTIVE"
    assert not corrective["publication_claim_authorized"]
    assert inspection_verdict(table, rules, min_sources=3, context="corrective")["inspection_status"] == "NO_GO"
    table.loc[0, "voi"] = np.nan
    with pytest.raises(ValueError):
        inspection_verdict(table, rules, min_sources=2, context="corrective")
