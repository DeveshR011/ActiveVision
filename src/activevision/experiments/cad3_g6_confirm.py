"""3CAD g6's confirmation: production captures labelled by people, evaluated once through the frozen v5 gate.

Spec: docs/superpowers/specs/2026-11-17-cad3-g6-design.md, section E, owner decision 3, and the section dated
2026-11-25, "how g6 will be confirmed" (a draft until the owner approves it). g6's seal binds ``cad3_g6.py``'s bytes,
so this stage is a module of its own that imports g6 and changes nothing g6 fitted or sealed.

Stages, run from the repository root (where ``outputs/`` lives):

- ``declare --starts-at <time with zone> --audit-log <path> --review-log <path>``: the labelling period, written
  before it starts. It binds the g6 seal and this module by sha256;
- ``status``: per category, the captures, labels and anomalous labels so far, and the captures still waiting for a
  label. It prints no decision of the policy and opens no capture;
- ``freeze``: once every category's window has closed, the manifest of sources and labels, built from copies of the
  logs;
- ``confirm --authorize-confirmation``: the one evaluation. g4's frozen scorer scores the states, g5's sealed policy
  decides, and the result goes through the frozen v5 gate's eleven checks and g6's escape check.

The period's captures are every file first inspected at or after the start, in order of first inspection; none is
picked. Each category's window closes at the capture that brings it to 30 labelled anomalous sources and 36 labelled
sources (7 x 36 >= 250), and every capture in a window must be labelled. Only the people's labels are read from the
logs, never the policy's decisions.

The real-capture arm (an owner decision, still open): captures saved into a folder the declaration marks as real low
light or real blur are kept out of the gate's windows. Each is scored as it was taken and reported per condition,
report-only, up to the period's end. The gate is judged on the simulated mix alone.

Every stage that opens a capture verifies the g6 seal with ``cad3_g6.load_seal()`` first. Nothing here reads the
3CAD hold-out: 3CAD files are recognised by the hashes g1's plan lists.
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.decision.selective_exact import clopper_pearson_upper
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g4 as g4
from activevision.experiments import cad3_g5 as g5
from activevision.experiments import cad3_g6 as g6

ROOT = g6.ROOT
DECLARATION = Path("artifacts/cad3_g6_labelling_period.json")
DATA = Path("outputs/cad3_g6_confirmation_data")
CONFIRMATION = Path("outputs/cad3_g6_confirmation")
REGISTRY = Path("artifacts/cad3_attempts_g6")
SPLIT, REAL_SPLIT = "g6_confirmation", "g6_real"
REAL = g4.FAULTS  # ("lowlight", "blur"): the conditions a declared folder can mark as real
CATEGORIES = g4.CATEGORIES
MIN_SOURCES = g6.CONFIRMATION_MINIMUM["sources"]  # 250, the gate's
MIN_ANOMALOUS = g6.CONFIRMATION_MINIMUM["anomalous_sources_per_category"]  # 30
WINDOW_SOURCES = math.ceil(MIN_SOURCES / len(CATEGORIES))  # 36 labelled sources per category, so 252 in all
MIN_SIDE = g1.SOURCE  # 512 px: g1 never enlarges a source
LABELS = {"normal": 0, "anomalous": 1}
AUDIT_FIELDS = ("at", "image", "image_sha256", "category")  # the policy's decision is in the record, and never read
REVIEW_FIELDS = ("at", "image", "image_sha256", "category", "person_label", "reason", "bundle_sample")
REFUSED = ("missing_or_changed",)  # a capture in a window that is not the file inspected stops the freeze
DECLARATION_SCHEMA, DATA_SCHEMA, RESULT_SCHEMA = ("cad3_g6_labelling_period_v1", "cad3_g6_confirmation_data_v1",
                                                  "cad3_g6_result_v1")
STATUSES = ("CAD3_G6_RESEARCH_AND_DEPLOYMENT_GO", "CAD3_G6_RESEARCH_GO_DEPLOYMENT_BLOCKED", "CAD3_G6_RESEARCH_NO_GO")


def _time(text):
    """An ISO 8601 time with its zone, as UTC."""
    moment = text if isinstance(text, datetime) else datetime.fromisoformat(str(text))
    if moment.tzinfo is None:
        raise ValueError(f"{text}: give the time with its zone, e.g. 2026-12-01T00:00:00+00:00")
    return moment.astimezone(timezone.utc)


def _now(now=None):
    return _time(now) if now is not None else datetime.now(timezone.utc)


def _sha256(path):
    from activevision.artifacts import sha256_file
    return sha256_file(Path(path))


def module_sha256():
    return _sha256(__file__)


# --- the logs --------------------------------------------------------------------------------

def _lines(data, name):
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{name}, line {number}: not a JSON object") from error
        if not isinstance(item, dict):
            raise ValueError(f"{name}, line {number}: not a JSON object")
        yield number, item


def audit_entries(data, name="audit log"):
    """One inspection per line: when, which file and under which category. The policy's decision is dropped here."""
    entries = []
    for number, item in _lines(data, name):
        if any(item.get(k) in (None, "") for k in AUDIT_FIELDS):
            raise ValueError(f"{name}, line {number}: not an inspection record")
        entries.append({k: item[k] for k in AUDIT_FIELDS})
    return entries


def review_entries(data, name="review log"):
    """One person's label per line (``activevision review``). The policy's decision is dropped here."""
    from activevision.deploy import reviews
    entries = []
    for number, item in _lines(data, name):
        if item.get("person_label") not in reviews.LABELS or item.get("reason") not in reviews.REASONS or \
                any(item.get(k) in (None, "") for k in ("at", "image_sha256", "category")):
            raise ValueError(f"{name}, line {number}: not a review entry")
        entries.append({k: item.get(k) for k in REVIEW_FIELDS})
    return entries


def _read_logs(declaration, require=True):
    """The declared logs' bytes, read once; a log that does not exist yet is empty unless ``require``."""
    snapshots = {}
    for kind in ("audit_logs", "review_logs"):
        for path in declaration[kind]:
            if Path(path).is_file():
                snapshots[path] = Path(path).read_bytes()
            elif require:
                raise FileNotFoundError(f"declared log missing: {path}")
            else:
                snapshots[path] = b""
    audits = [e for p in declaration["audit_logs"] for e in audit_entries(snapshots[p], p)]
    labels = [e for p in declaration["review_logs"] for e in review_entries(snapshots[p], p)]
    return snapshots, audits, labels


# --- the period's captures -----------------------------------------------------------------------

def captures(audits, labels, starts_at):
    """Every file first inspected at or after the start, in order of first inspection, one per sha256.

    A capture's categories are those it was inspected or labelled under; with exactly one, its label is the latest
    review entry for that file and category, whenever it was recorded. A file inspected before the start is not a
    capture of the period.
    """
    start = _time(starts_at)
    inspected = {}
    for entry in audits:
        at, digest = _time(entry["at"]), entry["image_sha256"]
        item = inspected.setdefault(digest, {"first_at": at, "path": entry["image"], "categories": set()})
        if at < item["first_at"]:
            item.update(first_at=at, path=entry["image"])
        item["categories"].add(entry["category"])
    by_file = {}
    for index, entry in enumerate(labels):
        by_file.setdefault(entry["image_sha256"], []).append((_time(entry["at"]), index, entry))
    rows = []
    for digest, item in inspected.items():
        if item["first_at"] < start:
            continue
        entries = by_file.get(digest, [])
        categories = item["categories"] | {e["category"] for _, _, e in entries}
        category = next(iter(categories)) if len(categories) == 1 else None
        own = sorted((at, index, e) for at, index, e in entries if e["category"] == category)
        rows.append({"source_sha256": digest, "path": item["path"], "first_at": item["first_at"],
                     "categories": sorted(categories), "category": category,
                     "label": LABELS[own[-1][2]["person_label"]] if own else None, "labels": len(own),
                     "conflicting": len({e["person_label"] for _, _, e in own}) > 1,
                     "bundle_sample": any(bool(e.get("bundle_sample")) for _, _, e in entries)})
    return sorted(rows, key=lambda r: (r["first_at"], r["source_sha256"]))


def real_condition(path, folders):
    """``lowlight`` or ``blur`` if the capture was saved into a folder the declaration marks as that real condition,
    otherwise None. The folder is chosen when the capture is taken; the image, the label and the policy's decision
    play no part."""
    path = Path(path).resolve()
    marked = [c for c in REAL for folder in folders.get(c, ()) if path.is_relative_to(Path(folder))]
    return marked[0] if marked else None


def with_conditions(rows, folders):
    return [{**row, "condition": real_condition(row["path"], folders)} for row in rows]


def exclusion(row, known):
    """Why a capture is left out before any file is opened, or None: a 3CAD file, or no single known category."""
    if row["bundle_sample"] or row["source_sha256"] in known:
        return "known_3cad"
    if row["category"] is None:
        return "conflicting_category"
    if row["category"] not in CATEGORIES:
        return "not_a_category"
    return None


def capture_facts(path, source_sha256):
    """None if the file is the one inspected and is large enough to score, otherwise why not.

    Reads the file's bytes to hash them and its header for its size, never its pixels.
    """
    from PIL import Image
    path = Path(path)
    if not path.is_file() or _sha256(path) != source_sha256:
        return "missing_or_changed"
    with Image.open(path) as image:
        width, height = image.size
    return "smaller_than_512" if min(width, height) < MIN_SIDE else None


def walk(rows, known=frozenset(), check=None, min_anomalous=MIN_ANOMALOUS, min_sources=WINDOW_SOURCES):
    """Each category's window, in order of first inspection.

    A window closes at the capture that brings it to ``min_anomalous`` labelled anomalous sources and ``min_sources``
    labelled sources; later captures are counted, never opened. Captures are left out first by ``exclusion``, then
    by ``check(row)`` (``capture_facts`` in ``freeze``). An unlabelled capture in a window is listed: ``freeze``
    refuses until it has a label, since it could move the close.
    """
    windows = {c: {"sources": [], "anomalous": 0, "unlabelled": [], "closed_at": None, "after_window": 0}
               for c in CATEGORIES}
    excluded = []
    for row in rows:
        window = windows.get(row["category"])
        if window is not None and window["closed_at"] is not None:
            window["after_window"] += 1
            continue
        reason = exclusion(row, known) or (check(row) if check else None)
        if reason:
            excluded.append({**row, "reason": reason})
            continue
        if row["label"] is None:
            window["unlabelled"].append(row)
            continue
        window["sources"].append(row)
        window["anomalous"] += row["label"]
        if window["anomalous"] >= min_anomalous and len(window["sources"]) >= min_sources:
            window["closed_at"] = row["first_at"]
    return windows, excluded


def period_end(windows):
    """The period ends when its last window closes; None while any is open."""
    closed = [w["closed_at"] for w in windows.values()]
    return None if any(t is None for t in closed) else max(closed)


def real_stratum(rows, end=None, known=frozenset(), check=None):
    """The real-condition captures, report-only: every one first inspected up to the period's end (``end``; None
    while the period is open), left out by the same rules as the gate's. Each must be labelled."""
    stratum, excluded = {"sources": [], "unlabelled": [], "after_period": 0}, []
    for row in rows:
        if end is not None and row["first_at"] > end:
            stratum["after_period"] += 1
            continue
        reason = exclusion(row, known) or (check(row) if check else None)
        if reason:
            excluded.append({**row, "reason": reason})
            continue
        stratum["sources" if row["label"] is not None else "unlabelled"].append(row)
    return stratum, excluded


def strata(rows, folders, known, check=None):
    """The gate's windows over captures in no real-condition folder, then the real stratum up to the period's end."""
    rows = with_conditions(rows, folders)
    windows, excluded = walk([r for r in rows if r["condition"] is None], known, check)
    real, real_excluded = real_stratum([r for r in rows if r["condition"] is not None], period_end(windows), known,
                                       check)
    return windows, real, [*({**e, "stratum": "gate"} for e in excluded),
                           *({**e, "stratum": "real"} for e in real_excluded)]


def _real_counts(real):
    sources = real["sources"]
    return {"after_period": real["after_period"], "waiting_for_label": len(real["unlabelled"]),
            **{c: {"sources": sum(r["condition"] == c for r in sources),
                   "anomalous": sum(r["condition"] == c and r["label"] == 1 for r in sources)} for c in REAL}}


def _known_3cad(sealed):
    """Every 3CAD file g1's plan lists, as sha256s: its pools and the hold-out's reserved hashes. No hold-out image,
    manifest, label or record is read."""
    plan = json.loads(Path(sealed["files"]["g5_g4_g1_plan"]["path"]).read_text())
    known = set(plan["reserved_confirmation_hashes"])
    for split in plan["categories"].values():
        for rows in split.values():
            known |= {r["source_sha256"] for r in rows}
    return known


# --- declare and status --------------------------------------------------------------------------

def declare(starts_at, audit_logs, review_logs, seal_path=None, output=None, now=None, real_lowlight=(),
            real_blur=()):
    """The labelling period, before it starts: the start, the station's logs, the folders that mark real low light
    and real blur, the g6 seal and this module."""
    from activevision.artifacts import atomic_write_json
    seal_path, output = Path(seal_path or g6.SEAL), Path(output or DECLARATION)
    if output.exists():
        raise FileExistsError("the labelling period is declared once")
    declared_at, start = _now(now), _time(starts_at)
    if start <= declared_at:
        raise ValueError("the labelling period must be declared before it starts")
    if not audit_logs or not review_logs:
        raise ValueError("name the station's audit logs and its review logs")
    folders = {"lowlight": [Path(p).resolve() for p in real_lowlight], "blur": [Path(p).resolve() for p in real_blur]}
    if any(a == b or a.is_relative_to(b) or b.is_relative_to(a) for a in folders["lowlight"] for b in folders["blur"]):
        raise ValueError("a folder cannot mark both real low light and real blur")
    sealed = g6.load_seal(seal_path)
    data = {"schema": DECLARATION_SCHEMA, "declared_at": declared_at.isoformat(), "starts_at": start.isoformat(),
            "audit_logs": [str(Path(p).resolve()) for p in audit_logs],
            "review_logs": [str(Path(p).resolve()) for p in review_logs],
            "seal": {"path": str(seal_path.resolve()), "sha256": _sha256(seal_path)},
            "module_sha256": module_sha256(), "thresholds": sealed["thresholds"],
            "escape_target": sealed["escape_target"], "spec": str(g6.SPEC),
            "population": "every file first inspected at or after the start, in order of first inspection, one "
                          "per sha256; every capture in a window is labelled, whatever the policy decided",
            "window": f"each category closes at the capture that brings it to {MIN_ANOMALOUS} labelled anomalous "
                      f"sources and {WINDOW_SOURCES} labelled sources; later captures are left out",
            "labels": "a capture's latest review entry for its file and category",
            "real_conditions": {c: [str(p) for p in v] for c, v in folders.items()},
            "real_rule": "a capture saved into a folder marked real low light or real blur, chosen for a session "
                         "before its parts are seen, is kept out of the gate's windows; every one first inspected "
                         "up to the period's end is labelled, scored as taken, and reported per condition, "
                         "report-only. The gate is judged on the simulated mix alone",
            "minimum": {"sources": MIN_SOURCES, "anomalous_sources_per_category": MIN_ANOMALOUS,
                        "window_sources_per_category": WINDOW_SOURCES},
            "note": "commit and push this file before the start"}
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, data)
    return data


def load_declaration(path=None):
    data = json.loads(Path(path or DECLARATION).read_text())
    if data.get("schema") != DECLARATION_SCHEMA:
        raise ValueError("not a g6 labelling-period declaration")
    if _time(data["declared_at"]) >= _time(data["starts_at"]):
        raise ValueError("the labelling period was declared after it started")
    if data["module_sha256"] != module_sha256():
        raise ValueError("the confirmation module changed after the labelling period was declared")
    return data


def _counts(windows, excluded):
    return {"categories": {c: {"closed": w["closed_at"] is not None,
                               "closed_at": w["closed_at"].isoformat() if w["closed_at"] else None,
                               "labelled": len(w["sources"]), "anomalous": w["anomalous"],
                               "normal": len(w["sources"]) - w["anomalous"], "waiting_for_label": len(w["unlabelled"]),
                               "after_window": w["after_window"]} for c, w in windows.items()},
            "excluded": {r: sum(e["reason"] == r for e in excluded) for r in sorted({e["reason"] for e in excluded})}}


def status(declaration_path=None, seal_path=None, now=None, show=20):
    """Counts so far, from the logs alone: no capture is opened and no decision of the policy is printed."""
    declaration = load_declaration(declaration_path)
    sealed = json.loads(Path(seal_path or declaration["seal"]["path"]).read_text())  # only g1's plan path is used
    _, audits, labels = _read_logs(declaration, require=False)
    windows, real, excluded = strata(captures(audits, labels, declaration["starts_at"]),
                                     declaration["real_conditions"], _known_3cad(sealed))
    waiting = [r["path"] for w in windows.values() for r in w["unlabelled"]] + [r["path"] for r in real["unlabelled"]]
    counts = _counts(windows, excluded)
    return {"starts_at": declaration["starts_at"], "now": _now(now).isoformat(), **counts,
            "real": _real_counts(real), "waiting_for_label": waiting[:show], "waiting_total": len(waiting),
            "ready_to_freeze": period_end(windows) is not None and not waiting,
            "note": "counts before files are checked; freeze checks each capture in a window or the real stratum"}


# --- freeze ---------------------------------------------------------------------------------------

def freeze(declaration_path=None, seal_path=None, output=None, now=None):
    """The manifest of sources and labels, once every window has closed; refuses, writing nothing, otherwise."""
    from activevision.artifacts import atomic_write_csv, atomic_write_json
    seal_path, output = Path(seal_path or g6.SEAL), Path(output or DATA)
    declaration_path = Path(declaration_path or DECLARATION)
    if (output / "data.json").exists():
        raise FileExistsError("the confirmation manifest is frozen once")
    sealed = g6.load_seal(seal_path)  # before any capture is opened
    declaration = load_declaration(declaration_path)
    if _sha256(seal_path) != declaration["seal"]["sha256"]:
        raise ValueError("not the g6 seal the labelling period was declared under")
    frozen_at = _now(now)
    snapshots, audits, labels = _read_logs(declaration)
    rows = captures(audits, labels, declaration["starts_at"])
    windows, real, excluded = strata(rows, declaration["real_conditions"], _known_3cad(sealed),
                                     check=lambda r: capture_facts(r["path"], r["source_sha256"]))

    problems = {"windows_not_closed": [c for c, w in windows.items() if w["closed_at"] is None],
                "waiting_for_label": [r["path"] for w in windows.values() for r in w["unlabelled"]],
                "real_waiting_for_label": [r["path"] for r in real["unlabelled"]],
                "missing_or_changed": [e["path"] for e in excluded if e["reason"] in REFUSED]}
    if any(problems.values()):
        raise ValueError("cannot freeze: " + json.dumps({k: v[:20] for k, v in problems.items() if v}))

    sources = [r for c in CATEGORIES for r in windows[c]["sources"]]
    manifest = pd.DataFrame([{"source_sha256": r["source_sha256"], "category": r["category"], "path": r["path"],
                              "first_at": r["first_at"].isoformat()} for r in sources],
                            columns=["source_sha256", "category", "path", "first_at"])
    labelled = pd.DataFrame([{"source_sha256": r["source_sha256"], "label": int(r["label"]), "labels": r["labels"],
                              "conflicting": bool(r["conflicting"])} for r in sources],
                            columns=["source_sha256", "label", "labels", "conflicting"])
    left_out = pd.DataFrame([{"source_sha256": e["source_sha256"], "categories": "|".join(e["categories"]),
                              "path": e["path"], "first_at": e["first_at"].isoformat(), "stratum": e["stratum"],
                              "reason": e["reason"]} for e in excluded],
                            columns=["source_sha256", "categories", "path", "first_at", "stratum", "reason"])
    columns = ["source_sha256", "category", "path", "first_at", "condition", "label", "labels", "conflicting"]
    real_sources = pd.DataFrame([{**{k: r[k] for k in columns}, "first_at": r["first_at"].isoformat(),
                                  "label": int(r["label"]), "conflicting": bool(r["conflicting"])}
                                 for r in real["sources"]], columns=columns)
    if set(real_sources.source_sha256) & set(manifest.source_sha256):
        raise ValueError("a source is in both the gate's windows and the real stratum")
    counts = minimum(manifest, labelled)

    (output / "logs").mkdir(parents=True, exist_ok=True)
    logs = []
    for kind in ("audit_logs", "review_logs"):
        for index, path in enumerate(declaration[kind], 1):
            copy = Path("logs") / f"{kind[:-5]}-{index:02d}.jsonl"
            (output / copy).write_bytes(snapshots[path])
            logs.append({"declared": path, "file": copy.as_posix(), "sha256": _sha256(output / copy)})
    atomic_write_csv(output / "manifest.csv", manifest)
    atomic_write_csv(output / "labels.csv", labelled)
    atomic_write_csv(output / "excluded.csv", left_out)
    atomic_write_csv(output / "real.csv", real_sources)
    files = {name: {"file": f"{name}.csv", "sha256": _sha256(output / f"{name}.csv")}
             for name in ("manifest", "labels", "excluded", "real")}
    files.update({f"log_{Path(log['file']).stem}": {"file": log["file"], "sha256": log["sha256"]} for log in logs})
    data = {"schema": DATA_SCHEMA, "frozen_at": frozen_at.isoformat(), "starts_at": declaration["starts_at"],
            "period_ends_at": period_end(windows).isoformat(),
            "declaration": {"path": str(declaration_path.resolve()), "sha256": _sha256(declaration_path)},
            "seal_sha256": declaration["seal"]["sha256"], "module_sha256": module_sha256(), "files": files,
            "logs": logs, **_counts(windows, excluded), **counts, "real": _real_counts(real),
            "conflicting_labels": int(labelled.conflicting.sum()), "confirmation_evaluated": False}
    atomic_write_json(output / "data.json", data)
    return data


def load_data(directory=None):
    """The frozen manifest: every file it binds must still have its sha256."""
    directory = Path(directory or DATA)
    data = json.loads((directory / "data.json").read_text())
    if data.get("schema") != DATA_SCHEMA:
        raise ValueError("not a frozen g6 confirmation manifest")
    for name, entry in data["files"].items():
        if _sha256(directory / entry["file"]) != entry["sha256"]:
            raise ValueError(f"{name} changed after the freeze")
    return data


def minimum(manifest, labels, min_sources=MIN_SOURCES, min_anomalous=MIN_ANOMALOUS):
    """Section E's minimum: ``min_sources`` sources and ``min_anomalous`` anomalous sources in every category."""
    if manifest.source_sha256.duplicated().any() or set(manifest.source_sha256) != set(labels.source_sha256) or \
            labels.source_sha256.duplicated().any():
        raise ValueError("every source needs exactly one label")
    joined = manifest.merge(labels, on="source_sha256", validate="one_to_one")
    if not set(joined.label) <= {0, 1}:
        raise ValueError("labels must be 0 (normal) or 1 (anomalous)")
    anomalous = {c: int(((joined.category == c) & (joined.label == 1)).sum()) for c in CATEGORIES}
    short = {c: n for c, n in anomalous.items() if n < min_anomalous}
    if len(joined) < min_sources or short:
        raise ValueError(f"below the minimum: {len(joined)} sources (at least {min_sources}); anomalous sources "
                         f"short in {short} (at least {min_anomalous} in each of the {len(CATEGORIES)} categories)")
    return {"sources": int(len(joined)), "anomalous": int(joined.label.sum()), "anomalous_by_category": anomalous,
            "sources_by_category": {c: int((joined.category == c).sum()) for c in CATEGORIES}}


# --- the review step and the gate -----------------------------------------------------------------

def _measured(calls, mask, thresholds, delta):
    """g6's measures on the states in ``mask``, with the escape rate's one-sided Clopper-Pearson bound; None if
    there are none."""
    y, pred, u = calls
    if not mask.any():
        return None
    m = g6.measures(y[mask], pred[mask], u[mask], thresholds["t_normal"], thresholds["t_anomalous"])
    return {**m, "escape_upper_bound": clopper_pearson_upper(m["escapes"], m["anomalous"], delta)
            if m["anomalous"] else None}


def review_step(applied, axes, thresholds, g5_threshold, delta=g6.DELTA):
    """g6's review step on the confirmation states: overall, per category and per condition, with the escape rate's
    one-sided Clopper-Pearson bound beside it; g5's single threshold on the same states, report-only."""
    calls = y, pred, u = g6.calls(applied)
    categories, axes = applied.category.to_numpy(), np.asarray(axes)
    if len(axes) != len(y):
        raise ValueError("one condition per state")
    return {"t_normal": thresholds["t_normal"], "t_anomalous": thresholds["t_anomalous"], "delta": delta,
            **_measured(calls, np.ones(len(y), bool), thresholds, delta),
            "by_category": {c: _measured(calls, categories == c, thresholds, delta) for c in CATEGORIES},
            "by_condition": {a: _measured(calls, axes == a, thresholds, delta) for a in g4.AXES},
            "report_only_g5_one_threshold": {"threshold": g5_threshold,
                                             **g6.measures(y, pred, u, g5_threshold, g5_threshold)}}


def real_report(applied, conditions, thresholds, g5_threshold, delta=g6.DELTA):
    """Report-only: g6's review step on captures taken in real low light or blur, one state each (as taken), per
    real condition and per category, with g5's single threshold beside it. It is no part of the gate."""
    calls = y, pred, u = g6.calls(applied)
    categories, conditions = applied.category.to_numpy(), np.asarray(conditions)
    if len(conditions) != len(y):
        raise ValueError("one real condition per capture")
    report = {"report_only": True, "gate": False,
              "state": "each capture as taken: g4's clean state, to which no synthetic fault is added"}
    for c in REAL:
        mask = conditions == c
        report[c] = None if not mask.any() else {
            **_measured(calls, mask, thresholds, delta),
            "by_category": {k: _measured(calls, mask & (categories == k), thresholds, delta) for k in CATEGORIES},
            "report_only_g5_one_threshold": {"threshold": g5_threshold, **g6.measures(
                y[mask], pred[mask], u[mask], g5_threshold, g5_threshold)}}
    return report


def verdict(metrics, folds, review, rules, min_sources=MIN_SOURCES, escape_target=g6.ESCAPE_TARGET):
    """The frozen v5 gate's eleven checks, with its two deployment checks read at g6's review step, plus the escape
    check. g6 is confirmed only if all twelve pass; the escape check counts with the deployment checks."""
    risk = {"supported": True, "evaluation_coverage": review["coverage"],
            "evaluation_selective_risk": review["automatic_error_rate"], "evaluation_accepted": review["automatic"],
            "evaluation_n": review["states"], "review_step": "g6: a NORMAL call is automatic at uncertainty <= "
                                                             "t_N, an ANOMALOUS call at <= t_A"}
    gate = g1.verdict(metrics, folds, risk, rules, min_sources)
    if len(gate["checks"]) != 11:
        raise ValueError("the frozen v5 gate has eleven checks")
    escape = review["escape_rate"]
    check = {"name": "escape_rate", "passed": bool(escape is not None and escape <= escape_target), "actual": escape,
             "required": escape_target,
             "detail": "anomalous states passed automatically as NORMAL / anomalous states (g6 spec C); one-sided "
                       f"Clopper-Pearson bound {review['escape_upper_bound']}, report-only"}
    checks = [*gate["checks"], check]
    confirmed = all(c["passed"] for c in checks)
    research = gate["research_authorized"]
    return {**gate, "checks": checks, "status": STATUSES[0] if confirmed else STATUSES[1] if research else STATUSES[2],
            "confirmed": confirmed, "research_authorized": research, "deployment_authorized": confirmed,
            "escape_check_passed": check["passed"], "risk": risk,
            "risk_interpretation": "measured on production captures labelled by people, with synthetic low light and "
                                   "blur; not on the 3CAD hold-out or other datasets"}


def assess(raw, sealed, real_raw=None, real=None):
    """g5's sealed policy on the scored states, unchanged, then g6's review step and the gate. The real stratum's
    states (``real_raw``, with ``real`` giving each source's condition) go through the same policy, report-only."""
    from activevision.decision.protocol import load_voi_protocol
    policy, bundle, maps, shifts = g5.load_policy(Path(sealed["files"]["g5_policy"]["path"]).parent)
    protocol = load_voi_protocol(Path(sealed["files"]["g5_protocol"]["path"]))
    mix = float(json.loads(Path(sealed["files"]["g5_plan"]["path"]).read_text())["holdout_mix"])  # report-only uses
    w = g5.prepare(raw, maps, shifts)
    g3.check_recogniser(bundle["policy"].model, w)
    costs_now = policy["costs"]
    applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
    metrics = g5.evaluate(w, applied, cascade, costs_now, mix)
    folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
    review = review_step(applied, w.axis.to_numpy(), sealed["thresholds"], sealed["g5_review_threshold"])
    assessed = {"applied": applied, "cascade": cascade, "metrics": metrics, "folds": folds, "review": review,
                "gate": verdict(metrics, folds, review, protocol.go_no_go), "real": None, "real_applied": None}
    if real_raw is not None and len(real_raw):
        taken = g5.prepare(real_raw, maps, shifts)
        g3.check_recogniser(bundle["policy"].model, taken)
        taken = taken[taken.axis == "clean"].reset_index(drop=True)  # the capture as taken, no synthetic fault
        real_applied = bundle["policy"].apply(taken, costs_now)
        conditions = taken.source_sha256.map(real.set_index("source_sha256").condition).to_numpy()
        assessed.update(real=real_report(real_applied, conditions, sealed["thresholds"],
                                         sealed["g5_review_threshold"]), real_applied=real_applied)
    return assessed


# --- confirm ---------------------------------------------------------------------------------------

def earlier_attempts(registry, attempt):
    """Attempts already recorded for g6. Once one reached evaluation, g6 is never evaluated again; a stopped run may
    resume only under the same seal, model, protocol and sources."""
    previous = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(registry).glob("attempt-*.json"))]
    if any(p["stage"] == "evaluation" for p in previous):
        raise ValueError("g6 has been evaluated once already; it is confirmed once only")
    same = ("seal_hash", "model_hash", "protocol_hash")
    if any(any(p[k] != attempt[k] for k in same) or set(p["source_hashes"]) != set(attempt["sources"])
           for p in previous):
        raise ValueError("an earlier g6 attempt used another seal, policy, protocol or set of sources")
    return previous


def confirm(seal_path=None, data_dir=None, output=None, registry=None, declaration_path=None, authorize=False):
    if not authorize:
        raise ValueError("the one confirmation requires --authorize-confirmation")
    from activevision.artifacts import atomic_write_csv, atomic_write_json
    from activevision.decision.confirmation_attempts import reserve_attempt
    from activevision.experiments.run_liveness import run_heartbeat

    seal_path, data_dir = Path(seal_path or g6.SEAL), Path(data_dir or DATA)
    output, registry = Path(output or CONFIRMATION), Path(registry or REGISTRY)
    declaration_path = Path(declaration_path or DECLARATION)
    sealed = g6.load_seal(seal_path)  # before any capture is opened
    seal_sha256 = _sha256(seal_path)
    declaration = load_declaration(declaration_path)
    frozen = load_data(data_dir)
    if not declaration["seal"]["sha256"] == frozen["seal_sha256"] == seal_sha256:
        raise ValueError("not the g6 seal the labelling period was declared and frozen under")
    if frozen["declaration"]["sha256"] != _sha256(declaration_path) or frozen["module_sha256"] != module_sha256():
        raise ValueError("the declaration or the confirmation module changed after the freeze")
    manifest = pd.read_csv(data_dir / frozen["files"]["manifest"]["file"])
    labels = pd.read_csv(data_dir / frozen["files"]["labels"]["file"])
    real = pd.read_csv(data_dir / frozen["files"]["real"]["file"])
    counts = minimum(manifest, labels)  # before an attempt is reserved; the real stratum has no minimum
    sources = set(manifest.source_sha256) | set(real.source_sha256)
    if len(sources) != len(manifest) + len(real):
        raise ValueError("a source is in both the gate's windows and the real stratum")
    if sources & _known_3cad(sealed):
        raise ValueError("a 3CAD file is in the confirmation manifest")
    attempt = {"sources": sorted(sources), "model_hash": sealed["files"]["g5_policy_bundle"]["sha256"],
               "protocol_hash": sealed["files"]["g5_protocol"]["sha256"], "seal_hash": seal_sha256}
    previous = earlier_attempts(registry, attempt)
    if output.exists() and not previous:
        raise FileExistsError("the g6 confirmation output exists without a recorded attempt")

    label_of = {**labels.set_index("source_sha256").label.astype(int).to_dict(),
                **real.set_index("source_sha256").label.astype(int).to_dict()}

    def sources_of(frame):
        def sources_for(category):
            chosen = [{"path": r.path, "source_sha256": r.source_sha256, "label": label_of[r.source_sha256]}
                      for r in frame[frame.category == category].itertuples()]
            changed = [s["path"] for s in chosen if capture_facts(s["path"], s["source_sha256"]) is not None]
            if changed:
                raise ValueError(f"captures changed after the freeze: {changed[:5]}")
            return chosen
        return sources_for

    with run_heartbeat(output):
        reserve_attempt(registry, **attempt, stage="generation")  # before any capture is opened
        g4_plan = Path(sealed["files"]["g5_g4_plan"]["path"])
        _, _, config = g4._runtime(g4_plan)
        raw = g4._score_split(g4_plan, config, SPLIT, sources_of(manifest), output)  # g4's frozen scorer
        if set(raw.source_sha256) != set(manifest.source_sha256):
            raise ValueError("the scored states are not the frozen manifest's")
        atomic_write_csv(output / "confirmation_ledger.csv", raw)
        real_raw = None
        if len(real):  # the same scorer; only each capture's clean state, as taken, is reported
            real_raw = g4._score_split(g4_plan, config, REAL_SPLIT, sources_of(real), output / "real")
            if set(real_raw.source_sha256) != set(real.source_sha256):
                raise ValueError("the scored real-condition states are not the frozen stratum's")
            atomic_write_csv(output / "real_ledger.csv", real_raw)
        event = reserve_attempt(registry, **attempt, stage="evaluation")  # before any outcome is computed
        assessed = assess(raw, sealed, real_raw, real)
        result = {"schema": RESULT_SCHEMA, "seal_sha256": seal_sha256, **assessed["gate"],
                  "metrics": assessed["metrics"], "category_folds": assessed["folds"], "review": assessed["review"],
                  "report_only_real_conditions": assessed["real"],
                  "bootstrap": g1.bootstrap(assessed["applied"], assessed["cascade"]),
                  "data": {**counts, "real": frozen["real"]},
                  "data_sha256": _sha256(data_dir / "data.json"), "declaration_sha256": frozen["declaration"]["sha256"],
                  "module_sha256": module_sha256(), "attempt": event, "evaluation_context": event["context"],
                  "ledger_sha256": _sha256(output / "confirmation_ledger.csv"), "policy_refitted": False,
                  "thresholds_retuned": False, "holdout_rows_used": 0}
        atomic_write_csv(output / "applied.csv", assessed["applied"])
        if assessed["real_applied"] is not None:
            atomic_write_csv(output / "real_applied.csv", assessed["real_applied"])
        atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    d = sub.add_parser("declare")
    d.add_argument("--starts-at", required=True, help="ISO 8601 with its zone, e.g. 2026-12-01T00:00:00+00:00")
    d.add_argument("--audit-log", action="append", required=True, type=Path)
    d.add_argument("--review-log", action="append", required=True, type=Path)
    d.add_argument("--real-lowlight", action="append", default=[], type=Path,
                   help="a folder whose captures were taken in real low light (repeatable)")
    d.add_argument("--real-blur", action="append", default=[], type=Path,
                   help="a folder whose captures were taken with real blur (repeatable)")
    sub.add_parser("status")
    sub.add_parser("freeze")
    c = sub.add_parser("confirm")
    c.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "declare":
        result = declare(args.starts_at, args.audit_log, args.review_log, real_lowlight=args.real_lowlight,
                         real_blur=args.real_blur)
    elif args.stage == "confirm":
        result = confirm(authorize=args.authorize_confirmation)
    else:
        result = {"status": status, "freeze": freeze}[args.stage]()
    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    # Run the package module's main, as g5 does, so pickled policy classes resolve by their package names.
    from activevision.experiments import cad3_g6_confirm as _package

    raise SystemExit(_package.main())
