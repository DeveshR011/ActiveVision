"""Run a bundled policy on one capture at a time, paying only for the steps it takes.

The research runners score every restoration of every state into a ledger and read the policy's outcome from it. The
inspector takes the same steps in order and stops as soon as the policy does: recognise the condition, restore as the
table says, look at 128 px, fuse with the unrestored look when the learned look is unsure, look again at 512 px below
the table's confidence, then accept the decision or send it to review. The gate statistics, the tree walk, the
degradations and the classical restorers are the research modules' own; the image helpers are their torch-free copies
in :mod:`activevision.deploy.mirror`; the looks and the learned restorer run on the bundle's runtime
(:mod:`activevision.deploy.backends`). ``tests/test_deploy.py`` checks the decisions against the research outcomes.
"""

import json
import time
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from activevision.deploy import mirror
from activevision.deploy.backends import backend_for
from activevision.deploy.bundle import RECOGNISER_ARRAYS

SIMULATED = ("lowlight", "blur")  # the confirmed population's faults
SEVERITIES = (3, 4, 5)


@dataclass
class Decision:
    category: str
    condition: str  # the recognised capture condition
    restoration: str
    fused: bool  # the learned look was unsure and voted with the unrestored look
    second_look: bool
    first_probability: float
    first_confidence: float
    probability: float  # of an anomaly, from the look that decided
    confidence: float
    label: str  # "anomalous" or "normal"
    in_scope: bool  # False: the capture's statistics are outside anything the policy was built from
    automated: bool  # False: a person decides (below the review threshold, out of scope, or a critical NORMAL)
    cost_units: float  # one unit is a ResNet-18 pass at 128 px
    seconds: float
    steps: list
    critical: bool = False  # inspected as a critical part: no NORMAL is decided automatically
    views: dict = field(default_factory=dict, repr=False)  # the images each step saw, for display

    @property
    def verdict(self):
        return self.label.upper() if self.automated else "REVIEW"

    def to_dict(self):
        return {**{f.name: getattr(self, f.name) for f in fields(self) if f.name != "views"}, "verdict": self.verdict}


def read_capture(path):
    """A file as the 512 px capture the looks were trained on, and the file's sha256. Smaller images are refused."""
    return mirror.source_image(path), mirror.sha256_file(path)


def simulate(capture, source_sha256, axis, severity):
    """Degrade a capture exactly as the confirmed population did (same code and seed), for demonstration."""
    if axis not in SIMULATED or severity not in SEVERITIES:
        raise ValueError("only low light and blur at severities 3 to 5 were confirmed")
    return mirror.degraded(capture, source_sha256, axis, severity)


def _recogniser(path):
    from activevision.experiments.cad3_g3_gate import FastRecogniser
    fast = object.__new__(FastRecogniser)  # the research tree walk, rebuilt from its arrays instead of from sklearn
    with np.load(path) as saved:
        for name in RECOGNISER_ARRAYS:
            setattr(fast, name, saved[name])
        fast.depth, fast.k, fast.classes = int(saved["depth"]), int(saved["k"]), saved["classes"]
    return fast


def _sigmoid(z):
    return float(1 / (1 + np.exp(-z)))


class Inspector:
    def __init__(self, bundle, device=None):
        self.bundle = bundle
        self.backend = backend_for(bundle, device)
        self.device = self.backend.device
        self.recogniser = _recogniser(bundle.path("recogniser.npz"))
        self.restorers = mirror.Restorers()
        self.review_threshold = float(bundle.manifest["review_threshold"]["threshold"])

    def warm_up(self):
        """One throwaway pass through the restorer and the first category's looks, so the first real inspection is
        not timed with start-up."""
        self.backend.warm_up()

    def _probability(self, category, key, size, view):
        """One look's recalibrated probability of an anomaly; ``key`` names the restoration the view went through."""
        clean = self.backend.probability(category, size, view)
        return _sigmoid(mirror.logit(clean) - self.bundle.manifest["recalibration"][category][f"{key}@{size}"])

    def inspect(self, capture, category, critical=False):
        """The policy's decision on one capture. ``critical`` sends every NORMAL to a person, whatever its confidence:
        for parts where a missed defect costs far more than a second check."""
        from activevision.experiments import cad3_g3_gate as gate
        m = self.bundle.manifest
        look, second, prices, learned = m["look_px"], m["second_px"], m["prices"], m["learned"]
        if category not in m["categories"]:
            raise ValueError(f"category {category!r} is not in this bundle")
        capture = np.asarray(capture)
        if capture.dtype != np.uint8 or capture.shape != (second, second, 3):
            raise ValueError(f"a capture is a {second} px uint8 RGB image; use read_capture")
        started = time.perf_counter()

        small = mirror.view(capture, look)
        statistics = gate.statistics(small)
        condition = str(self.recogniser.predict_one(np.array([statistics[name] for name in gate.STATISTICS])))
        restoration, mode, tau = m["table"].get(condition, m["unseen"])
        cost = prices["gate"]
        steps = [f"Gate: capture recognised as {condition} ({cost:.3f} units)"]
        outside = [name for name in gate.STATISTICS
                   if not m["scope_envelope"][name][0] <= statistics[name] <= m["scope_envelope"][name][1]]
        if outside:
            steps.append(f"Outside the measured scope ({', '.join(outside)}): a person decides, whatever follows")

        restored = None
        if restoration == "none":
            first, key = small, "none"
        elif restoration == learned["name"]:
            restored = self.backend.restore(capture)
            first, key = mirror.view(restored, look), learned["restorer"]
        else:
            first, key = self.restorers.restore(small, restoration), restoration
        if restoration != "none":
            paid = prices["restoration"][f"{restoration}@{look}"]
            cost += paid
            steps.append(f"Restore: {restoration} ({paid:.3f} units)")
        probability = self._probability(category, key, look, first)
        confidence = max(probability, 1 - probability)
        steps.append(f"First look, {look} px: P(anomaly) {probability:.3f}, confidence {confidence:.3f}")

        fused = restoration == learned["name"] and confidence < learned["kappa"]
        if fused:
            stop = self._probability(category, "none", look, small)
            w = learned["fusion_weight"]
            probability = _sigmoid(w * mirror.logit(probability) + (1 - w) * mirror.logit(stop)
                                   - m["fusion_shifts"][category])
            confidence = max(probability, 1 - probability)
            cost += learned["extra_pass_units"]
            steps.append(f"Unsure (below {learned['kappa']}): fused with the unrestored look, P(anomaly) "
                         f"{probability:.3f}, confidence {confidence:.3f} ({learned['extra_pass_units']:.3f} units)")
        first_probability, first_confidence = probability, confidence

        again, views = confidence < tau, {"capture": capture, "first look": first}
        if again:
            paid = prices["second_pass"]
            if mode != "same" or restoration == "none":
                sharp, key = capture, "none"
            elif restoration == learned["name"]:
                sharp, key = restored, learned["restorer"]  # the capture is already restored
            else:
                sharp, key = self.restorers.restore(capture, restoration), restoration
                paid += prices["restoration"][f"{restoration}@{second}"]
            cost += paid
            probability = self._probability(category, key, second, sharp)
            confidence = max(probability, 1 - probability)
            views["second look"] = sharp
            steps.append(f"Confidence below {tau}: second look, {second} px: P(anomaly) {probability:.3f}, "
                         f"confidence {confidence:.3f} ({paid:.3f} units)")
        uncertainty = 1 - confidence
        if not np.isfinite(uncertainty):
            raise ValueError("the look returned a non-finite probability")
        accepted = uncertainty <= self.review_threshold  # decision.selective.SelectiveThreshold.accept
        automated = not outside and bool(accepted)
        steps.append(f"Review threshold: uncertainty {uncertainty:.3f} against {self.review_threshold}: "
                     + ("decided automatically" if automated else "sent to a person"))
        label = "anomalous" if probability >= .5 else "normal"
        if critical and automated and label == "normal":
            automated = False
            steps.append("Critical part: an automatic NORMAL goes to a person for a second check")
        return Decision(category=category, condition=condition, restoration=restoration, fused=fused, second_look=again,
                        first_probability=first_probability, first_confidence=first_confidence,
                        probability=probability, confidence=confidence, label=label, in_scope=not outside,
                        automated=automated, cost_units=float(cost), seconds=time.perf_counter() - started,
                        steps=steps, critical=bool(critical), views=views)


def category_hint(path, categories, chosen):
    """Another bundled category named by a folder in the file's path, when the chosen one is not: a sign that the
    wrong category was chosen. Only a hint: nothing checks the image itself against the category."""
    folders = set(Path(path).resolve().parts)
    named = [c for c in categories if c in folders]
    return named[0] if named and chosen not in folders else None


def audit_record(bundle, decision, image, image_sha256, simulated=None):
    return {"at": datetime.now(timezone.utc).isoformat(), "bundle_sha256": bundle.sha256, "image": str(image),
            "image_sha256": image_sha256, "simulated": simulated,
            "category_hint": category_hint(image, bundle.manifest["categories"], decision.category),
            **decision.to_dict()}


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record) + "\n")
