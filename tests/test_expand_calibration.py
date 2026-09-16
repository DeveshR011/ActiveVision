from argparse import Namespace

import pytest

from activevision.experiments.expand_calibration import partition_sources, run


def rows():
    return [{"source_sha256": f"{label}-{i}", "label": label, "path": f"{label}/{i}"}
            for label in (0, 1) for i in range(12)]


def test_reservation_is_group_disjoint_deterministic_and_excludes_content():
    data = rows()
    a = partition_sources(data + [data[0]], {"0-0"}, normal=2, defective=2)
    b = partition_sources(list(reversed(data)), {"0-0"}, normal=2, defective=2)
    assert a == b
    groups = [{r["source_sha256"] for r in a[key]} for key in ("train", "val", "calibration")]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert len(a["calibration"]) == 4
    assert "0-0" not in set.union(*groups)


def test_insufficient_sources_does_not_fill_with_duplicate_copies():
    with pytest.raises(ValueError, match="insufficient"):
        partition_sources(rows()[:5] * 100, set())


def test_training_requires_explicit_flag():
    with pytest.raises(ValueError, match="authorize-training"):
        run(Namespace(authorize_training=False))
