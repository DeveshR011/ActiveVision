import io
import json
import tarfile

import pandas as pd
import pytest
from PIL import Image

from activevision.experiments.import_visa_confirmation import main, select_sources
from activevision.artifacts import sha256_file


def metadata():
    return pd.DataFrame([{"object": "capsules", "split": "test", "label": label,
        "image": f"capsules/{label}/{i}.png"} for label in ("normal", "anomaly") for i in range(3)])


def test_selection_is_balanced_and_order_independent():
    table = metadata()
    a = select_sources(table, 2)
    b = select_sources(table.iloc[::-1], 2)
    assert a.image.tolist() == b.image.tolist()
    assert a.label.value_counts().to_dict() == {"normal": 2, "anomaly": 2}
    table.loc[0, "image"] = "../escape.png"
    with pytest.raises(ValueError, match="unsafe"):
        select_sources(table, 2)


def test_import_never_invents_attestation(tmp_path, monkeypatch):
    table = metadata()
    csv = tmp_path / "split.csv"
    table.to_csv(csv, index=False)
    monkeypatch.setattr("activevision.experiments.import_visa_confirmation.METADATA_SHA256", sha256_file(csv))
    archive = tmp_path / "visa.tar"
    with tarfile.open(archive, "w") as target:
        for i, row in enumerate(table.itertuples()):
            data = io.BytesIO()
            Image.new("RGB", (8, 8), (i, 0, 0)).save(data, format="PNG")
            member = tarfile.TarInfo(row.image)
            member.size = len(data.getvalue())
            target.addfile(member, io.BytesIO(data.getvalue()))
    output = tmp_path / "import"
    main(["--archive", str(archive), "--split-csv", str(csv), "--output", str(output), "--per-class", "2"])
    pending = json.loads((output / "acquisition.pending.json").read_text())
    assert pending["used_for_development"] is None
    assert pending["prior_model_evaluations"] is None
    assert len(pd.read_csv(output / "inventory.csv")) == 4
