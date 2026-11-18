"""What a person decided about a part, kept beside the policy's decision, for designs that come after this one.

Each entry pairs one inspected capture with a person's label of the part (normal or anomalous) and says why the person
looked:

- ``review``: the policy sent the capture to a person (uncertain, out of scope, or a critical NORMAL);
- ``audit``: a person checked a decision the policy made automatically.

Review labels alone are a biased sample: they are only the captures the policy was unsure of. Missed defects among
automatic decisions show up only in audits, and only an audit of captures picked without looking at them (every
capture in a period, or a random share) estimates their rate. The log is appended to and never rewritten.

Nothing here changes the bundled policy. The labels are new data for a future design, which needs its own
pre-registration and confirmation; they cannot retune this one. Labels on the bundle's own sample images are marked,
because those images belong to the hold-out the confirmation already read.
"""

import csv
import getpass
import json
from datetime import datetime, timezone
from pathlib import Path

LABELS = ("normal", "anomalous")
REASONS = ("review", "audit")
LOG = "reviews.jsonl"


def default_log(bundle):
    """Beside the bundle, like the application's audit log."""
    return Path(bundle.root).parent / LOG


def bundle_sample_hashes(bundle):
    return {digest for name, digest in bundle.manifest["files"].items() if name.startswith("samples/")}


def entry(bundle, decision, image, image_sha256, label, *, simulated=None, reviewer=None, note=""):
    if label not in LABELS:
        raise ValueError(f"a person's label is one of {LABELS}")
    return {"at": datetime.now(timezone.utc).isoformat(), "bundle_sha256": bundle.sha256, "image": str(image),
            "image_sha256": image_sha256, "simulated": simulated, "category": decision.category,
            "reason": "audit" if decision.automated else "review", "critical": decision.critical,
            "policy_verdict": decision.verdict, "policy_label": decision.label,
            "policy_confidence": decision.confidence, "in_scope": decision.in_scope,
            "person_label": label, "agrees": label == decision.label, "reviewer": reviewer or getpass.getuser(),
            "note": note, "bundle_sample": image_sha256 in bundle_sample_hashes(bundle)}


def record(log, *args, **kwargs):
    """Build one entry and append it to ``log``."""
    from activevision.deploy.inspector import append_jsonl
    made = entry(*args, **kwargs)
    append_jsonl(log, made)
    return made


def load(log):
    entries = []
    for number, line in enumerate(Path(log).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{log}, line {number}: not a JSON object") from error
        if item.get("person_label") not in LABELS or item.get("reason") not in REASONS:
            raise ValueError(f"{log}, line {number}: not a review entry")
        entries.append(item)
    return entries


def _parts(entries):
    """Entries grouped by part: a label is about the part, whichever simulated condition it was inspected under."""
    parts = {}
    for item in entries:
        parts.setdefault((item["image_sha256"], item["category"]), []).append(item)
    return parts


def summary(entries):
    """Counts a later design can be planned from. Bundle samples are counted apart: they are not new data."""
    new = [e for e in entries if not e["bundle_sample"]]
    audits = [e for e in new if e["reason"] == "audit"]
    reviews = [e for e in new if e["reason"] == "review"]
    parts = _parts(new)
    return {
        "entries": len(entries), "on_bundle_samples": len(entries) - len(new), "parts": len(parts),
        "parts_with_conflicting_labels": sum(len({e["person_label"] for e in g}) > 1 for g in parts.values()),
        "review": {"entries": len(reviews), "person_said_anomalous": sum(e["person_label"] == "anomalous" for e in reviews)},
        "audit": {"entries": len(audits), "agreed": sum(e["agrees"] for e in audits),
                  "missed_defects": sum(e["policy_label"] == "normal" and e["person_label"] == "anomalous"
                                        for e in audits),
                  "false_alarms": sum(e["policy_label"] == "anomalous" and e["person_label"] == "normal"
                                      for e in audits)},
        "note": "audits estimate missed defects only if the audited captures were picked without looking at them"}


def export(entries, path):
    """One row per part, with its latest label and how many labels and reasons it collected."""
    columns = ("image_sha256", "category", "image", "person_label", "labels", "conflicting", "reasons",
               "bundle_sample", "last_at")
    rows = []
    for (digest, category), group in sorted(_parts(entries).items()):
        latest = max(group, key=lambda e: e["at"])
        rows.append({"image_sha256": digest, "category": category, "image": latest["image"],
                     "person_label": latest["person_label"], "labels": len(group),
                     "conflicting": len({e["person_label"] for e in group}) > 1,
                     "reasons": "+".join(sorted({e["reason"] for e in group})),
                     "bundle_sample": latest["bundle_sample"], "last_at": latest["at"]})
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
