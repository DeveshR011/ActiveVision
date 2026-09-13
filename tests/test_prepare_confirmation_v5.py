import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from activevision.artifacts import sha256_file
from activevision.experiments.prepare_confirmation_v5 import main


def test_prepare_preserves_acquisition_and_does_not_claim_frozen(tmp_path):
    rows = []
    for i in range(2):
        path = tmp_path / f"{i}.png"
        Image.fromarray(np.full((8, 8, 3), i * 100, dtype=np.uint8)).save(path)
        rows.append({"confirmation_id": f"c{i}", "sample_path": path.name,
                     "category": "external", "dataset_id": "external_fixture", "label": i})
    inventory = tmp_path / "inventory.csv"
    pd.DataFrame(rows).to_csv(inventory, index=False)
    record = {"custodian": "fixture", "acquisition_uri": "test:fixture",
              "acquired_at": "2026-09-01T00:00:00+00:00", "declared_at": "2026-09-02T00:00:00+00:00",
              "used_for_development": False, "prior_model_evaluations": 0}
    acquisition = tmp_path / "acquisition.json"
    acquisition.write_text(json.dumps(record))
    output = tmp_path / "prepared"
    args = ["--inventory", str(inventory), "--acquisition", str(acquisition), "--output", str(output), "--min-sources", "2"]
    assert main(args) == 0
    exposure = json.loads((output / "exposure.json").read_text())
    assert exposure["custodian"] == record["custodian"]
    assert exposure["manifest_sha256"] == sha256_file(output / "manifest.csv")
    assert json.loads((output / "prepared.json").read_text())["status"] == "EXTERNAL_POPULATION_PREPARED_NOT_FROZEN"
    with pytest.raises(FileExistsError):
        main(args)
    record["used_for_development"] = True
    acquisition.write_text(json.dumps(record))
    args[5] = str(tmp_path / "exposed")
    with pytest.raises(ValueError, match="exposure"):
        main(args)
