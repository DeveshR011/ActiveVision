"""g6's confirmation stage, on synthetic captures and logs only: a period declared in advance, every capture labelled
up to a window closed by counts, a frozen manifest, and one evaluation through the eleven checks and the escape check."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from activevision.artifacts import sha256_file
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.selective_exact import clopper_pearson_upper
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5
from activevision.experiments import cad3_g6 as g6
from activevision.experiments import cad3_g6_confirm as c

START = datetime(2026, 12, 1, tzinfo=timezone.utc)
PROTOCOL = g1.ROOT / "configs" / "voi_protocol_v5.yaml"


def _at(minutes):
    return (START + timedelta(minutes=minutes)).isoformat()


def _image(path, seed, size=512):
    pixels = np.zeros((size, size, 3), np.uint8)
    pixels[0, 0] = (seed % 256, seed // 256 % 256, 7)  # one pixel apart, so every file has its own sha256
    Image.fromarray(pixels).save(path)
    return sha256_file(path)


def _jsonl(path, entries):
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")


def _audit(at, path, digest, category):
    """An inspection record as the application writes it, the policy's decision included."""
    return {"at": at, "bundle_sha256": "b", "image": str(path), "image_sha256": digest, "simulated": None,
            "category_hint": None, "category": category, "label": "normal", "confidence": .99, "automated": True,
            "verdict": "NORMAL", "in_scope": True}


def _review(at, path, digest, category, label, bundle_sample=False):
    return {"at": at, "bundle_sha256": "b", "image": str(path), "image_sha256": digest, "simulated": None,
            "category": category, "reason": "audit", "critical": False, "policy_verdict": "NORMAL",
            "policy_label": "normal", "policy_confidence": .99, "in_scope": True, "person_label": label,
            "agrees": label == "normal", "reviewer": "someone", "note": "", "bundle_sample": bundle_sample}


@pytest.fixture
def station(tmp_path, monkeypatch):
    """A fake g6 seal and g1 plan, a period declared a day ahead, and an event log of seal checks and opened files."""
    events = []
    known = _image(tmp_path / "known.png", 9999)
    (tmp_path / "g1_plan.json").write_text(json.dumps({
        "reserved_confirmation_hashes": ["0" * 64],
        "categories": {"Copper_Stator": {"development": [{"source_sha256": known}]}}}))
    (tmp_path / "g5_plan.json").write_text(json.dumps({"holdout_mix": 1 / 3}))
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps({
        "files": {"g5_g4_g1_plan": {"path": str(tmp_path / "g1_plan.json")}, "g5_plan": {"path": str(tmp_path /
                                                                                                    "g5_plan.json")},
                  "g5_policy": {"path": str(tmp_path / "g5_policy" / "policy.json")},
                  "g5_policy_bundle": {"sha256": "m" * 64}, "g5_protocol": {"path": str(PROTOCOL), "sha256": "p" * 64},
                  "g5_g4_plan": {"path": str(tmp_path / "g4_plan.json")}},
        "thresholds": {"t_normal": .09, "t_anomalous": .41}, "escape_target": .10, "g5_review_threshold": .16}))

    def load_seal(path=None):
        events.append("seal")
        return json.loads(Path(path).read_text())
    monkeypatch.setattr(g6, "load_seal", load_seal)
    opened = c.capture_facts

    def capture_facts(path, digest):
        events.append("open")
        return opened(path, digest)
    monkeypatch.setattr(c, "capture_facts", capture_facts)
    logs = tmp_path / "station"
    logs.mkdir()
    declaration = tmp_path / "period.json"
    real = {"lowlight": tmp_path / "images" / "real_lowlight", "blur": tmp_path / "images" / "real_blur"}
    c.declare(_at(0), [logs / "audit.jsonl"], [logs / "reviews.jsonl"], seal, declaration, now=START - timedelta(1),
              real_lowlight=[real["lowlight"]], real_blur=[real["blur"]])
    events.clear()
    return SimpleNamespace(root=tmp_path, seal=seal, declaration=declaration, audit=logs / "audit.jsonl",
                           reviews=logs / "reviews.jsonl", events=events, known=known, images=tmp_path / "images",
                           real=real)


def _populate(s, per_category=40, anomalous=30, label_up_to=36):
    """Per category, ``per_category`` captures in time order: the first ``anomalous`` anomalous, the rest normal; only
    the first ``label_up_to`` labelled. Returns {category: [(path, sha256), ...]}."""
    s.images.mkdir(exist_ok=True)
    made, audits, labels, seed = {}, [], [], 0
    for i in range(per_category):
        for k, category in enumerate(c.CATEGORIES):
            path = s.images / f"{category}_{i:03d}.png"
            digest = _image(path, seed)
            seed += 1
            minute = i * len(c.CATEGORIES) + k + 1
            audits.append(_audit(_at(minute), path, digest, category))
            if i < label_up_to:
                labels.append(_review(_at(minute + 1), path, digest, category,
                                      "anomalous" if i < anomalous else "normal"))
            made.setdefault(category, []).append((path, digest))
    _jsonl(s.audit, audits)
    _jsonl(s.reviews, labels)
    return made


def _freeze(s, output=None):
    return c.freeze(s.declaration, s.seal, output or s.root / "data", now=START + timedelta(30))


# --- the pre-registered numbers -----------------------------------------------------------------------

def test_the_minimum_and_the_windows_are_the_sealed_ones():
    assert (c.MIN_SOURCES, c.MIN_ANOMALOUS) == (250, 30)
    assert (c.MIN_SOURCES, c.MIN_ANOMALOUS) == (g6.CONFIRMATION_MINIMUM["sources"],
                                                g6.CONFIRMATION_MINIMUM["anomalous_sources_per_category"])
    assert len(c.CATEGORIES) == 7 and c.CATEGORIES == g4.CATEGORIES
    assert c.WINDOW_SOURCES == 36 and c.WINDOW_SOURCES * len(c.CATEGORIES) >= c.MIN_SOURCES
    assert c.WINDOW_SOURCES >= c.MIN_ANOMALOUS and c.MIN_SIDE == 512


# --- declare --------------------------------------------------------------------------------------------

def test_the_period_is_declared_once_before_it_starts_and_binds_the_seal_and_this_module(station):
    data = json.loads(station.declaration.read_text())
    assert data["seal"]["sha256"] == sha256_file(station.seal) and data["module_sha256"] == c.module_sha256()
    assert data["starts_at"] == _at(0) and data["thresholds"] == {"t_normal": .09, "t_anomalous": .41}
    assert data["audit_logs"] == [str(station.audit.resolve())]
    assert data["minimum"] == {"sources": 250, "anomalous_sources_per_category": 30, "window_sources_per_category": 36}
    assert data["real_conditions"] == {c: [str(station.real[c].resolve())] for c in ("lowlight", "blur")}
    with pytest.raises(FileExistsError, match="declared once"):
        c.declare(_at(60), [station.audit], [station.reviews], station.seal, station.declaration, now=START)
    other = station.root / "other.json"
    for start, now in ((_at(0), START), (_at(0), START + timedelta(1))):
        with pytest.raises(ValueError, match="before it starts"):
            c.declare(start, [station.audit], [station.reviews], station.seal, other, now=now)
    with pytest.raises(ValueError, match="zone"):
        c.declare("2026-12-01T00:00:00", [station.audit], [station.reviews], station.seal, other, now=START)
    with pytest.raises(ValueError, match="audit logs and its review logs"):
        c.declare(_at(0), [], [station.reviews], station.seal, other, now=START - timedelta(1))
    for lowlight, blur in ((station.images, station.real["blur"]), (station.real["blur"], station.real["blur"])):
        with pytest.raises(ValueError, match="both real low light and real blur"):
            c.declare(_at(0), [station.audit], [station.reviews], station.seal, other, now=START - timedelta(1),
                      real_lowlight=[lowlight], real_blur=[blur])
    assert not other.exists()


def test_a_declaration_made_late_or_under_another_module_is_refused(station):
    data = json.loads(station.declaration.read_text())
    station.declaration.write_text(json.dumps({**data, "declared_at": _at(5)}))
    with pytest.raises(ValueError, match="declared after it started"):
        c.load_declaration(station.declaration)
    station.declaration.write_text(json.dumps({**data, "module_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="module changed"):
        c.load_declaration(station.declaration)


# --- the period's captures and its windows -------------------------------------------------------------

def test_the_logs_keep_only_when_which_file_and_the_persons_label():
    audit = json.dumps(_audit(_at(1), "a.png", "a" * 64, "Copper_Stator"))
    review = json.dumps(_review(_at(2), "a.png", "a" * 64, "Copper_Stator", "anomalous"))
    assert c.audit_entries(audit.encode()) == [{"at": _at(1), "image": "a.png", "image_sha256": "a" * 64,
                                                "category": "Copper_Stator"}]
    kept = c.review_entries(review.encode())[0]
    assert set(kept) == set(c.REVIEW_FIELDS) and kept["person_label"] == "anomalous"
    for field in ("verdict", "label", "confidence", "policy_verdict", "policy_label", "agrees"):
        assert field not in kept and field not in c.audit_entries(audit.encode())[0]
    with pytest.raises(ValueError, match="line 1: not a review entry"):
        c.review_entries(json.dumps({**json.loads(review), "person_label": "maybe"}).encode())
    with pytest.raises(ValueError, match="line 2: not an inspection record"):
        c.audit_entries(f"{audit}\n{json.dumps({'at': _at(1)})}".encode())
    with pytest.raises(ValueError, match="not a JSON object"):
        c.audit_entries(b"{")


def test_captures_are_first_inspections_from_the_start_with_their_latest_label():
    a, b, d, e = "a" * 64, "b" * 64, "d" * 64, "e" * 64
    audits = [{"at": _at(-30), "image": "old.png", "image_sha256": d, "category": "Copper_Stator"},
              {"at": _at(3), "image": "old_again.png", "image_sha256": d, "category": "Copper_Stator"},
              {"at": _at(2), "image": "b.png", "image_sha256": b, "category": "Iron_Stator"},
              {"at": _at(1), "image": "a.png", "image_sha256": a, "category": "Copper_Stator"},
              {"at": _at(4), "image": "a_again.png", "image_sha256": a, "category": "Copper_Stator"},
              {"at": _at(5), "image": "e.png", "image_sha256": e, "category": "Copper_Stator"}]
    labels = [{"at": _at(9), "image_sha256": a, "category": "Copper_Stator", "person_label": "anomalous",
               "bundle_sample": False},
              {"at": _at(6), "image_sha256": a, "category": "Copper_Stator", "person_label": "normal",
               "bundle_sample": False},
              {"at": _at(7), "image_sha256": e, "category": "Iron_Stator", "person_label": "normal",
               "bundle_sample": False}]
    rows = c.captures(audits, labels, _at(0))
    assert [r["source_sha256"] for r in rows] == [a, b, e]  # d was first inspected before the start
    first = rows[0]
    assert (first["path"], first["label"], first["labels"], first["conflicting"]) == ("a.png", 1, 2, True)
    assert rows[1]["label"] is None and rows[1]["category"] == "Iron_Stator"
    assert rows[2]["category"] is None and rows[2]["categories"] == ["Copper_Stator", "Iron_Stator"]
    assert c.exclusion(rows[2], set()) == "conflicting_category"
    assert c.exclusion(first, {a}) == "known_3cad" and c.exclusion({**first, "bundle_sample": True}, set()) == \
        "known_3cad"
    assert c.exclusion({**first, "category": "Pill"}, set()) == "not_a_category" and c.exclusion(first, set()) is None


def _row(i, category, label):
    return {"source_sha256": f"{i:064d}", "path": f"{i}.png", "first_at": START + timedelta(minutes=i),
            "categories": [category], "category": category, "label": label, "labels": int(label is not None),
            "conflicting": False, "bundle_sample": False}


def test_a_window_closes_at_the_capture_that_meets_both_counts_and_later_ones_are_never_opened():
    category = c.CATEGORIES[0]
    labels = [1, 0, None, 1, 0, 1, 1, None, 1]  # closes at index 5: 3 anomalous and 4 labelled
    rows = [_row(i, category, label) for i, label in enumerate(labels)]
    checked = []
    windows, excluded = c.walk(rows, check=lambda r: checked.append(r["path"]), min_anomalous=3, min_sources=4)
    w = windows[category]
    assert [r["path"] for r in w["sources"]] == ["0.png", "1.png", "3.png", "4.png", "5.png"]
    assert w["closed_at"] == rows[5]["first_at"] and w["anomalous"] == 3 and w["after_window"] == 3
    assert [r["path"] for r in w["unlabelled"]] == ["2.png"]
    assert checked == [f"{i}.png" for i in range(6)] and not excluded
    assert all(windows[k]["closed_at"] is None for k in c.CATEGORIES[1:])


def test_a_window_needs_both_its_anomalous_and_its_labelled_sources():
    category = c.CATEGORIES[1]
    rows = [_row(i, category, 1) for i in range(3)] + [_row(3 + i, category, 0) for i in range(3)]
    windows, _ = c.walk(rows, min_anomalous=3, min_sources=5)
    assert windows[category]["closed_at"] == rows[4]["first_at"] and windows[category]["after_window"] == 1
    windows, _ = c.walk(rows[:4], min_anomalous=4, min_sources=2)
    assert windows[category]["closed_at"] is None


def test_excluded_captures_do_not_count_toward_a_window():
    category = c.CATEGORIES[2]
    rows = [_row(i, category, 1) for i in range(4)]
    windows, excluded = c.walk(rows, known={rows[0]["source_sha256"]},
                               check=lambda r: "smaller_than_512" if r["path"] == "1.png" else None,
                               min_anomalous=2, min_sources=2)
    assert [(e["path"], e["reason"]) for e in excluded] == [("0.png", "known_3cad"), ("1.png", "smaller_than_512")]
    assert [r["path"] for r in windows[category]["sources"]] == ["2.png", "3.png"]


# --- status ----------------------------------------------------------------------------------------------

def test_status_counts_from_the_logs_alone_and_prints_no_decision_of_the_policy(station):
    _populate(station, per_category=38, label_up_to=34)
    report = c.status(station.declaration, now=START + timedelta(1))
    assert station.events == []  # neither the seal check nor any capture: status opens nothing
    assert not report["ready_to_freeze"] and report["waiting_total"] == 7 * 4
    assert len(report["waiting_for_label"]) == 20
    counts = report["categories"][c.CATEGORIES[0]]
    assert (counts["closed"], counts["labelled"], counts["anomalous"], counts["waiting_for_label"]) == \
        (False, 34, 30, 4)
    text = json.dumps(report)
    for word in ("verdict", "NORMAL", "confidence", "agrees", "policy"):
        assert word not in text


def test_status_works_before_the_station_has_written_any_log(station):
    report = c.status(station.declaration, now=START)
    assert report["waiting_total"] == 0 and not report["ready_to_freeze"]
    assert all(v["labelled"] == 0 for v in report["categories"].values())


# --- freeze -----------------------------------------------------------------------------------------------

def test_freeze_verifies_the_seal_first_and_writes_the_manifest_once(station):
    made = _populate(station)
    category = c.CATEGORIES[5]
    # Left out before counting: a 3CAD file, a bundle sample, a capture under two categories and a small one.
    extra = station.images
    small = _image(extra / "small.png", 5000, size=256)
    sample = _image(extra / "sample.png", 5001)
    twice = _image(extra / "twice.png", 5002)
    _jsonl(station.audit, [_audit(_at(0.1), station.root / "known.png", station.known, category),
                           _audit(_at(0.2), extra / "small.png", small, category),
                           _audit(_at(0.3), extra / "sample.png", sample, category),
                           _audit(_at(0.4), extra / "twice.png", twice, category),
                           _audit(_at(0.5), extra / "twice.png", twice, c.CATEGORIES[0])])
    _jsonl(station.reviews, [_review(_at(0.6), extra / "sample.png", sample, category, "anomalous", True),
                             _review(_at(0.7), extra / "small.png", small, category, "anomalous")])
    data = _freeze(station)
    assert station.events[0] == "seal" and "open" in station.events
    out = station.root / "data"
    manifest, labels = pd.read_csv(out / "manifest.csv"), pd.read_csv(out / "labels.csv")
    assert len(manifest) == 7 * 36 and data["sources"] == 252 and data["anomalous"] == 7 * 30
    assert data["anomalous_by_category"] == {k: 30 for k in c.CATEGORIES}
    assert set(manifest.source_sha256) == {d for k in c.CATEGORIES for _, d in made[k][:36]}
    assert labels.set_index("source_sha256").label.to_dict() == \
        {d: int(i < 30) for k in c.CATEGORIES for i, (_, d) in enumerate(made[k][:36])}
    excluded = pd.read_csv(out / "excluded.csv").set_index("path").reason.to_dict()
    assert excluded == {str(station.root / "known.png"): "known_3cad", str(extra / "small.png"): "smaller_than_512",
                        str(extra / "sample.png"): "known_3cad", str(extra / "twice.png"): "conflicting_category"}
    assert data["categories"][category]["after_window"] == 4 and data["categories"][category]["closed"]
    assert (out / "logs" / "audit-01.jsonl").read_bytes() == station.audit.read_bytes()
    assert data["declaration"]["sha256"] == sha256_file(station.declaration)
    assert c.load_data(out)["files"]["manifest"]["sha256"] == sha256_file(out / "manifest.csv")
    with pytest.raises(FileExistsError, match="frozen once"):
        _freeze(station)
    (out / "labels.csv").write_text((out / "labels.csv").read_text().replace(",1,", ",0,", 1))
    with pytest.raises(ValueError, match="labels changed after the freeze"):
        c.load_data(out)


def test_captures_after_a_window_closes_need_no_label_and_are_never_opened(station):
    made = _populate(station, per_category=40, label_up_to=36)
    _freeze(station)
    assert station.events.count("open") == 7 * 36
    late = made[c.CATEGORIES[0]][38][0]
    late.unlink()  # a file after its window is gone: it does not matter
    _freeze(station, station.root / "again")


@pytest.mark.parametrize("problem", ["unlabelled", "changed", "missing", "not_closed"])
def test_freeze_refuses_and_writes_nothing_when_a_window_is_not_complete(station, problem):
    made = _populate(station, per_category=40, label_up_to=40 if problem == "unlabelled" else 36)
    path, digest = made[c.CATEGORIES[3]][10]
    if problem == "unlabelled":  # a capture in the window with no label, even though later ones have theirs
        station.reviews.write_text("".join(line + "\n" for line in station.reviews.read_text().splitlines()
                                           if digest not in line))
        match = "waiting_for_label"
    elif problem == "changed":
        _image(path, 7777)
        match = "missing_or_changed"
    elif problem == "missing":
        path.unlink()
        match = "missing_or_changed"
    else:
        station.reviews.write_text("".join(line + "\n" for line in station.reviews.read_text().splitlines()
                                           if c.CATEGORIES[6] not in line or '"anomalous"' not in line))
        match = "windows_not_closed"
    with pytest.raises(ValueError, match=match):
        _freeze(station)
    assert not (station.root / "data").exists()


def test_freeze_refuses_another_seal_and_missing_logs(station):
    _populate(station)
    seal = json.loads(station.seal.read_text())
    station.seal.write_text(json.dumps({**seal, "escape_target": .2}))
    with pytest.raises(ValueError, match="not the g6 seal"):
        _freeze(station)
    station.seal.write_text(json.dumps(seal))
    station.reviews.unlink()
    with pytest.raises(FileNotFoundError, match="declared log missing"):
        _freeze(station)
    assert "open" not in station.events


# --- the real-capture arm ---------------------------------------------------------------------------------

PERIOD_END = 252  # minutes: the last window (the seventh category's 36th capture) closes here in ``_populate``
REAL_CAPTURES = (("lowlight", c.CATEGORIES[0], 100.5, "anomalous"), ("lowlight", c.CATEGORIES[1], 101.5, "normal"),
                 ("blur", c.CATEGORIES[2], PERIOD_END, "anomalous"), ("blur", c.CATEGORIES[3], 252.5, None))


def _real(s, captures):
    """Captures saved into the declared real-condition folders: (condition, category, minute, label or None)."""
    made, audits, labels = [], [], []
    for n, (condition, category, minute, label) in enumerate(captures):
        s.real[condition].mkdir(parents=True, exist_ok=True)
        path = s.real[condition] / f"{category}_{n:02d}.png"
        digest = _image(path, 6000 + n)
        audits.append(_audit(_at(minute), path, digest, category))
        if label:
            labels.append(_review(_at(minute + .5), path, digest, category, label))
        made.append((path, digest))
    _jsonl(s.audit, audits)
    _jsonl(s.reviews, labels)
    return made


def test_a_capture_is_real_only_by_the_declared_folder_it_was_saved_into(tmp_path):
    folders = {"lowlight": [str((tmp_path / "dark").resolve())], "blur": [str((tmp_path / "shake").resolve())]}
    assert c.real_condition(tmp_path / "dark" / "a.png", folders) == "lowlight"
    assert c.real_condition(tmp_path / "dark" / "session2" / "a.png", folders) == "lowlight"
    assert c.real_condition(tmp_path / "shake" / "a.png", folders) == "blur"
    assert c.real_condition(tmp_path / "darker" / "a.png", folders) is None
    assert c.real_condition(tmp_path / "a.png", {}) is None


def test_real_condition_captures_stay_out_of_the_gate_and_are_frozen_up_to_the_periods_end(station):
    made = _populate(station)
    real = _real(station, REAL_CAPTURES)
    data = _freeze(station)
    out = station.root / "data"
    manifest = pd.read_csv(out / "manifest.csv")
    assert set(manifest.source_sha256) == {d for k in c.CATEGORIES for _, d in made[k][:36]}  # the windows as before
    assert data["period_ends_at"] == _at(PERIOD_END)
    frozen = pd.read_csv(out / "real.csv")
    assert list(frozen.source_sha256) == [d for _, d in real[:3]]  # the fourth came after the end, unlabelled
    assert list(frozen.condition) == ["lowlight", "lowlight", "blur"] and list(frozen.label) == [1, 0, 1]
    assert data["real"] == {"after_period": 1, "waiting_for_label": 0, "lowlight": {"sources": 2, "anomalous": 1},
                            "blur": {"sources": 1, "anomalous": 1}}
    assert c.load_data(out)["files"]["real"]["sha256"] == sha256_file(out / "real.csv")


def test_an_unlabelled_real_condition_capture_before_the_end_stops_the_freeze(station):
    _populate(station)
    (path, _), = _real(station, (("blur", c.CATEGORIES[2], 200, None),))
    report = c.status(station.declaration, now=START + timedelta(1))
    assert report["real"]["waiting_for_label"] == 1 and report["waiting_for_label"] == [str(path)]
    assert not report["ready_to_freeze"]
    with pytest.raises(ValueError, match="real_waiting_for_label"):
        _freeze(station)
    assert not (station.root / "data").exists()


def test_the_real_report_is_g6s_measures_per_real_condition_and_no_part_of_the_gate():
    applied, _ = _applied(seed=1, n=400)
    conditions = np.random.default_rng(2).choice(["lowlight", "blur"], len(applied))
    thresholds = {"t_normal": .09, "t_anomalous": .41}
    report = c.real_report(applied, conditions, thresholds, .16)
    y, pred, u = g6.calls(applied)
    for condition in ("lowlight", "blur"):
        mask = conditions == condition
        expected = g6.measures(y[mask], pred[mask], u[mask], .09, .41)
        assert {k: report[condition][k] for k in expected} == expected
        assert report[condition]["escape_upper_bound"] == clopper_pearson_upper(expected["escapes"],
                                                                                expected["anomalous"], .05)
        assert report[condition]["report_only_g5_one_threshold"]["automatic"] == \
            g6.measures(y[mask], pred[mask], u[mask], .16, .16)["automatic"]
    assert report["report_only"] and not report["gate"]
    assert c.real_report(applied, np.full(len(applied), "blur"), thresholds, .16)["lowlight"] is None
    with pytest.raises(ValueError, match="one real condition per capture"):
        c.real_report(applied, conditions[1:], thresholds, .16)


# --- the minimum ------------------------------------------------------------------------------------------

def _manifest(per_category, anomalous):
    rows = [(f"{k}{i:03d}", cat, int(i < anomalous)) for k, cat in enumerate(c.CATEGORIES) for i in range(per_category)]
    return (pd.DataFrame({"source_sha256": [r[0] for r in rows], "category": [r[1] for r in rows]}),
            pd.DataFrame({"source_sha256": [r[0] for r in rows], "label": [r[2] for r in rows]}))


def test_the_minimum_is_250_sources_and_30_anomalous_in_every_category():
    assert c.minimum(*_manifest(36, 30))["sources"] == 252
    with pytest.raises(ValueError, match="below the minimum: 245 sources"):
        c.minimum(*_manifest(35, 30))
    manifest, labels = _manifest(40, 30)
    labels.loc[0, "label"] = 0
    with pytest.raises(ValueError, match="short in {'Aluminum_Camera_Cover': 29}"):
        c.minimum(manifest, labels)
    with pytest.raises(ValueError, match="exactly one label"):
        c.minimum(manifest, labels.iloc[1:])
    labels.loc[0, "label"] = 2
    with pytest.raises(ValueError, match="0 \\(normal\\) or 1"):
        c.minimum(manifest, labels)


# --- the review step and the gate ----------------------------------------------------------------------------

def _applied(seed=0, n=900):
    rng = np.random.default_rng(seed)
    label = (rng.uniform(size=n) < .4).astype(int)
    conf = rng.uniform(.5, 1, size=n)
    correct = (rng.uniform(size=n) < conf).astype(int)
    return pd.DataFrame({"category": rng.choice(c.CATEGORIES, n), "label": label, "final_correct": correct,
                         "final_conf": conf}), rng.choice(g4.AXES, n)


def test_the_review_step_is_g6s_measures_overall_per_category_and_per_condition():
    applied, axes = _applied()
    review = c.review_step(applied, axes, {"t_normal": .09, "t_anomalous": .41}, .16)
    y, pred, u = g6.calls(applied)
    overall = g6.measures(y, pred, u, .09, .41)
    assert {k: review[k] for k in overall} == overall
    assert review["escape_upper_bound"] == clopper_pearson_upper(overall["escapes"], overall["anomalous"], .05)
    category = c.CATEGORIES[2]
    mask = applied.category.to_numpy() == category
    assert review["by_category"][category]["escapes"] == g6.measures(y[mask], pred[mask], u[mask], .09, .41)["escapes"]
    assert sum(review["by_condition"][a]["escapes"] for a in g4.AXES) == overall["escapes"]
    assert review["report_only_g5_one_threshold"]["automatic"] == g6.measures(y, pred, u, .16, .16)["automatic"]
    with pytest.raises(ValueError, match="one condition per state"):
        c.review_step(applied, axes[1:], {"t_normal": .09, "t_anomalous": .41}, .16)


def _metrics(**changes):
    return {"mean_stop_correct": .8, "gain_over_stop": .05, "cascade_gain_over_stop": .02, "harmful_action_rate": .02,
            "restoration_harm_reduction": .5, "restoration_rate": .2, "min_restorations_per_category": 10,
            "sequential_oracle_gain": .05, "sources": 252, "restoration_useful": True, **changes}


def _review_of(coverage=.7, risk=.05, escape=.06):
    return {"coverage": coverage, "automatic_error_rate": risk, "automatic": 700, "states": 1000,
            "escape_rate": escape, "escape_upper_bound": None if escape is None else escape + .02}


def test_g6_is_confirmed_only_if_the_eleven_checks_and_the_escape_check_all_pass():
    rules = load_voi_protocol(PROTOCOL).go_no_go
    folds = {k: .05 for k in c.CATEGORIES}
    result = c.verdict(_metrics(), folds, _review_of(), rules)
    assert len(result["checks"]) == 12 and result["checks"][-1]["name"] == "escape_rate"
    assert result["confirmed"] and result["status"] == "CAD3_G6_RESEARCH_AND_DEPLOYMENT_GO"
    by_name = {check["name"]: check for check in result["checks"]}
    assert by_name["test_coverage"]["actual"] == .7 and by_name["test_selective_risk"]["actual"] == .05
    assert by_name["confirmation_sources"]["required"] == 250

    escaped = c.verdict(_metrics(), folds, _review_of(escape=.11), rules)
    assert not escaped["confirmed"] and escaped["research_authorized"] and not escaped["deployment_authorized"]
    assert escaped["status"] == "CAD3_G6_RESEARCH_GO_DEPLOYMENT_BLOCKED"
    assert c.verdict(_metrics(), folds, _review_of(escape=.10), rules)["confirmed"]  # at most e*, inclusive
    assert not c.verdict(_metrics(), folds, _review_of(escape=None), rules)["escape_check_passed"]

    for review in (_review_of(coverage=.49), _review_of(risk=.11), _review_of(risk=None)):
        blocked = c.verdict(_metrics(), folds, review, rules)
        assert blocked["status"] == "CAD3_G6_RESEARCH_GO_DEPLOYMENT_BLOCKED" and not blocked["confirmed"]
    for metrics in (_metrics(gain_over_stop=0.), _metrics(sources=249)):
        assert c.verdict(metrics, folds, _review_of(), rules)["status"] == "CAD3_G6_RESEARCH_NO_GO"
    assert c.verdict(_metrics(), {**folds, c.CATEGORIES[0]: 0.}, _review_of(), rules)["status"] == \
        "CAD3_G6_RESEARCH_NO_GO"


# --- confirm ---------------------------------------------------------------------------------------------------

class _Policy:
    """Stands in for g5's sealed policy: correct everywhere, except that every anomalous blurred state of the first
    category is called NORMAL with uncertainty 0.05 (an escape), and low-light states are less sure (0.3)."""

    model = None

    def __init__(self, utility=0.):
        self.utility = utility

    def apply(self, w, costs_now):
        escape = (w.label == 1) & (w.axis == "blur") & (w.category == c.CATEGORIES[0])
        conf = np.where(escape, .95, np.where(w.axis == "lowlight", .7, .99))
        return pd.DataFrame({"state_id": w.state_id, "source_sha256": w.source_sha256, "category": w.category,
                             "label": w.label, "final_correct": (~escape).astype(int), "final_conf": conf,
                             "utility": self.utility, "harm": 0})


def _scoring(station, monkeypatch):
    def score_split(plan_path, config, split, sources_for, blocks):
        rows = []
        for category in c.CATEGORIES:
            for s in sources_for(category):
                station.events.append("score")
                rows += [{"state_id": g1.state_id(s["source_sha256"], a, v), "source_sha256": s["source_sha256"],
                          "category": category, "split": split, "axis": a, "severity": v, "label": s["label"]}
                         for a, v in g4.conditions(s["source_sha256"])]
        return pd.DataFrame(rows)
    bundle = {"policy": _Policy(.05), "cascade": _Policy(0.), "folds": {k: _Policy(.05) for k in c.CATEGORIES}}
    monkeypatch.setattr(g4, "_runtime", lambda plan: (None, None, SimpleNamespace(device="cpu")))
    monkeypatch.setattr(g4, "_score_split", score_split)
    monkeypatch.setattr(g5, "load_policy", lambda directory: ({"costs": {}}, bundle, {}, {}))
    monkeypatch.setattr(g5, "prepare", lambda raw, maps, shifts: raw)
    monkeypatch.setattr(g3, "check_recogniser", lambda model, w: None)
    monkeypatch.setattr(g5, "evaluate", lambda w, applied, cascade, costs_now, mix: _metrics(sources=int(
        applied.source_sha256.nunique())))


def _confirm(station, authorize=True, data=None):
    return c.confirm(station.seal, data or station.root / "data", station.root / "confirmation",
                     station.root / "registry", station.declaration, authorize=authorize)


def test_confirm_refuses_without_authorization_before_reading_anything(station):
    with pytest.raises(ValueError, match="--authorize-confirmation"):
        _confirm(station, authorize=False)
    with pytest.raises(ValueError, match="--authorize-confirmation"):
        c.main(["confirm"])
    assert station.events == [] and not (station.root / "registry").exists()


def test_confirm_reserves_each_attempt_before_its_step_and_runs_the_twelve_checks_once(station, monkeypatch):
    _populate(station)
    _freeze(station)
    _scoring(station, monkeypatch)
    station.events.clear()
    result = _confirm(station)
    assert station.events[0] == "seal" and station.events.index("seal") < station.events.index("open")
    attempts = sorted((station.root / "registry").glob("attempt-*.json"))
    stages = [json.loads(p.read_text())["stage"] for p in attempts]
    assert stages == ["generation", "evaluation"] and result["evaluation_context"] == "first_sealed_evaluation"

    review = result["review"]
    assert (review["states"], review["anomalous"], review["escapes"]) == (756, 630, 30)
    assert review["escape_rate"] == pytest.approx(30 / 630)
    assert review["by_category"][c.CATEGORIES[0]]["escape_rate"] == pytest.approx(30 / 90)
    assert review["by_category"][c.CATEGORIES[1]]["escape_rate"] == 0.
    assert review["by_condition"]["blur"]["escapes"] == 30 and review["by_condition"]["clean"]["escapes"] == 0
    assert review["coverage"] == pytest.approx((756 - 7 * 6) / 756)  # normal low-light calls go to a person
    assert len(result["checks"]) == 12 and result["confirmed"]
    assert result["status"] == "CAD3_G6_RESEARCH_AND_DEPLOYMENT_GO" and result["holdout_rows_used"] == 0
    saved = json.loads((station.root / "confirmation" / "result.json").read_text())
    assert saved["escape_check_passed"] and saved["data"]["sources"] == 252
    assert len(pd.read_csv(station.root / "confirmation" / "confirmation_ledger.csv")) == 756

    with pytest.raises(ValueError, match="evaluated once already"):
        _confirm(station)
    assert len(list((station.root / "registry").glob("attempt-*.json"))) == 2


def test_the_real_stratum_is_scored_as_taken_reported_apart_and_leaves_the_gate_alone(station, monkeypatch):
    _populate(station)
    real = _real(station, REAL_CAPTURES)
    _freeze(station)
    _scoring(station, monkeypatch)
    result = _confirm(station)
    assert (result["review"]["states"], result["review"]["escapes"]) == (756, 30) and result["confirmed"]
    assert len(result["checks"]) == 12
    reported = result["report_only_real_conditions"]
    assert (reported["lowlight"]["states"], reported["lowlight"]["anomalous"]) == (2, 1)  # one state each, as taken
    assert reported["blur"]["states"] == 1 and reported["report_only"] and not reported["gate"]
    assert result["data"]["real"]["lowlight"] == {"sources": 2, "anomalous": 1}
    attempt = json.loads(sorted((station.root / "registry").glob("attempt-*.json"))[0].read_text())
    assert {d for _, d in real[:3]} <= set(attempt["source_hashes"]) and len(attempt["source_hashes"]) == 255
    out = station.root / "confirmation"
    assert len(pd.read_csv(out / "real_ledger.csv")) == 9 and len(pd.read_csv(out / "real_applied.csv")) == 3


def test_confirm_refuses_below_the_minimum_without_reserving_or_opening_anything(station, monkeypatch):
    _populate(station)
    _freeze(station)
    _scoring(station, monkeypatch)
    out = station.root / "data"
    labels = pd.read_csv(out / "labels.csv")
    labels.loc[labels.label == 1, "label"] = [0] + [1] * (int(labels.label.sum()) - 1)
    labels.to_csv(out / "labels.csv", index=False)
    data = json.loads((out / "data.json").read_text())
    data["files"]["labels"]["sha256"] = sha256_file(out / "labels.csv")
    (out / "data.json").write_text(json.dumps(data))
    station.events.clear()
    with pytest.raises(ValueError, match="below the minimum"):
        _confirm(station)
    assert station.events == ["seal"] and not (station.root / "registry").exists()


def test_confirm_refuses_a_changed_manifest_or_capture(station, monkeypatch):
    made = _populate(station)
    _freeze(station)
    _scoring(station, monkeypatch)
    manifest = station.root / "data" / "manifest.csv"
    original = manifest.read_bytes()
    manifest.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="manifest changed after the freeze"):
        _confirm(station)
    manifest.write_bytes(original)
    _image(made[c.CATEGORIES[4]][0][0], 8888)
    with pytest.raises(ValueError, match="changed after the freeze"):
        _confirm(station)
    stages = [json.loads(p.read_text())["stage"] for p in sorted((station.root / "registry").glob("attempt-*"))]
    assert stages == ["generation"]  # the run stopped before any outcome; it may resume under the same seal


def test_a_stopped_run_resumes_only_under_the_same_seal_and_sources(tmp_path):
    from activevision.decision.confirmation_attempts import reserve_attempt
    attempt = {"sources": ["a", "b"], "model_hash": "m", "protocol_hash": "p", "seal_hash": "s"}
    assert c.earlier_attempts(tmp_path / "none", attempt) == []
    reserve_attempt(tmp_path, **attempt, stage="generation")
    assert len(c.earlier_attempts(tmp_path, attempt)) == 1
    for change in ({"seal_hash": "t"}, {"model_hash": "n"}, {"protocol_hash": "q"}, {"sources": ["a"]}):
        with pytest.raises(ValueError, match="another seal"):
            c.earlier_attempts(tmp_path, {**attempt, **change})
    reserve_attempt(tmp_path, **attempt, stage="evaluation")
    with pytest.raises(ValueError, match="once only"):
        c.earlier_attempts(tmp_path, attempt)
