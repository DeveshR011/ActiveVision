"""Run a bundled policy on one capture at a time, paying only for the steps it takes.

The research runners score every restoration of every state into a ledger and read the policy's outcome from it. The
inspector takes the same steps in order and stops as soon as the policy does: recognise the condition, restore as the
table says, look at 128 px, fuse with the unrestored look when the learned look is unsure, look again at 512 px below
the table's confidence, then accept the decision or send it to review. Image handling, the gate statistics, the tree
walk, the restorers and the look loader are the research modules' own functions, so both paths compute the same
numbers; ``tests/test_deploy.py`` checks the decisions against the research outcomes.
"""

import json
import time
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from activevision.artifacts import sha256_file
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
    automated: bool  # False: a person decides (confidence below the review threshold, or out of scope)
    cost_units: float  # one unit is a ResNet-18 pass at 128 px
    seconds: float
    steps: list
    views: dict = field(default_factory=dict, repr=False)  # the images each step saw, for display

    @property
    def verdict(self):
        return self.label.upper() if self.automated else "REVIEW"

    def to_dict(self):
        return {**{f.name: getattr(self, f.name) for f in fields(self) if f.name != "views"}, "verdict": self.verdict}


def read_capture(path):
    """A file as the 512 px capture the looks were trained on, and the file's sha256. Smaller images are refused."""
    from activevision.experiments import cad3_g1 as g1
    return g1.source_image(path), sha256_file(path)


def simulate(capture, source_sha256, axis, severity):
    """Degrade a capture exactly as the confirmed population did (same code and seed), for demonstration."""
    from activevision.experiments import cad3_g1 as g1
    if axis not in SIMULATED or severity not in SEVERITIES:
        raise ValueError("only low light and blur at severities 3 to 5 were confirmed")
    return g1.degraded(capture, source_sha256, axis, severity)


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
        import torch
        from activevision.decision.selective import SelectiveThreshold
        from activevision.experiments import cad3_g1 as g1
        self.bundle = bundle
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.recogniser = _recogniser(bundle.path("recogniser.npz"))
        self.restorers = g1.Restorers()
        self.review = SelectiveThreshold(**bundle.manifest["review_threshold"])
        self._looks, self._net = {}, None

    def _look(self, category, size):
        from activevision.experiments import cad3_g3 as g3
        if (category, size) not in self._looks:
            config = SimpleNamespace(backbone=self.bundle.manifest["backbone"], device=self.device)
            self._looks[category, size] = g3.load_look(self.bundle.path(f"looks/{category}_{size}.pt"), config)
        return self._looks[category, size]

    def _restorer(self):
        from activevision.experiments import cad3_g3_restorer as restorer
        if self._net is None:
            self._net, _ = restorer.load(self.bundle.path("restorer.pt"), self.device)
        return self._net

    def warm_up(self):
        """One throwaway pass through the restorer and the first category's looks, so the first real inspection is
        not timed with CUDA start-up."""
        import torch
        m = self.bundle.manifest
        with torch.inference_mode():
            self._restorer()(torch.zeros(1, 3, m["second_px"], m["second_px"], device=self.device))
        for size in (m["look_px"], m["second_px"]):
            self._probability(m["categories"][0], "none", size, np.zeros((size, size, 3), dtype=np.uint8))

    def _probability(self, category, key, size, view):
        """One look's recalibrated probability of an anomaly; ``key`` names the restoration the view went through."""
        import torch
        from activevision.data.mvtec import to_tensor
        from activevision.experiments import cad3_g3 as g3
        runner, calibration = self._look(category, size)
        clean = calibration.apply(runner.predict(torch.stack([to_tensor(np.ascontiguousarray(view))])).prob)
        return _sigmoid(g3.logit(clean)[0] - self.bundle.manifest["recalibration"][category][f"{key}@{size}"])

    def inspect(self, capture, category):
        from activevision.experiments import cad3_g1 as g1
        from activevision.experiments import cad3_g3 as g3
        from activevision.experiments import cad3_g3_gate as gate
        from activevision.experiments import cad3_g3_restorer as restorer
        m = self.bundle.manifest
        look, second, prices, learned = m["look_px"], m["second_px"], m["prices"], m["learned"]
        if category not in m["categories"]:
            raise ValueError(f"category {category!r} is not in this bundle")
        capture = np.asarray(capture)
        if capture.dtype != np.uint8 or capture.shape != (second, second, 3):
            raise ValueError(f"a capture is a {second} px uint8 RGB image; use read_capture")
        started = time.perf_counter()

        small = g1.view(capture, look)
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
            restored = restorer.restore_one(self._restorer(), capture, self.device)
            first, key = g1.view(restored, look), learned["restorer"]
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
            probability = _sigmoid(w * g3.logit(probability) + (1 - w) * g3.logit(stop) - m["fusion_shifts"][category])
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
        automated = not outside and bool(self.review.accept(np.array([1 - confidence]))[0])
        steps.append(f"Review threshold: uncertainty {1 - confidence:.3f} against {self.review.threshold}: "
                     + ("decided automatically" if automated else "sent to a person"))
        return Decision(category=category, condition=condition, restoration=restoration, fused=fused, second_look=again,
                        first_probability=first_probability, first_confidence=first_confidence,
                        probability=probability, confidence=confidence,
                        label="anomalous" if probability >= .5 else "normal", in_scope=not outside,
                        automated=automated,
                        cost_units=float(cost), seconds=time.perf_counter() - started, steps=steps, views=views)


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
