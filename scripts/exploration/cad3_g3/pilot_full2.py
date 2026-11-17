"""Report-only, development pool: pilot_full's rules with category-relative gate features (each state's statistics
against its category's clean training-pool reference) and an axis-or-condition recogniser. Not evidence."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf  # noqa: E402

from activevision.experiments import cad3_g2 as g2  # noqa: E402

RAW = pf.FEATURES
LOG_RATIO = ("luma_mean", "luma_std", "noise_mad")
DIFF = ("log_laplacian_var", "blockiness")
REL = tuple(f"rel_{f}" for f in RAW)


def with_relative(w, reference):
    med = reference.groupby("category")[list(RAW)].median()
    out = w.copy()
    for f in LOG_RATIO:
        floor = 1 / 510  # noise_mad is quantized in steps of 1/255 and can be 0 (e.g. Middle_Frame's median)
        out[f"rel_{f}"] = np.log(np.maximum(out[f], floor) / np.maximum(out.category.map(med[f]), floor))
    for f in DIFF:
        out[f"rel_{f}"] = out[f] - out.category.map(med[f])
    return out


class Gate(pf.Gate):
    def __init__(self, kind, min_gain, features, target):
        super().__init__(kind, min_gain)
        self.features, self.target = tuple(features), target

    def labels(self, w):
        return (w.axis.astype(str) + "|" + w.severity.astype(str)).to_numpy() if self.target == "condition" \
            else w.axis.to_numpy()

    def fit(self, tr, P):
        pf.FEATURES = self.features
        if self.kind != "recognise":
            return super().fit(tr, P)
        r128 = P[0]
        x = tr[list(self.features)].to_numpy(float)
        stop = tr["correct128|none"].to_numpy(int)
        self.model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x, self.labels(tr))
        predicted = self.model.predict(x)
        self.table = {}
        for key in sorted(set(predicted)):
            m = predicted == key
            gains = {r: float((tr[f"correct128|{r}"].to_numpy(int)[m] - stop[m]).mean() - pf.W * r128[r])
                     for r in pf.RESTORE}
            best = max(gains, key=gains.get)
            self.table[key] = best if gains[best] > self.min_gain else "none"
        return self

    def choose(self, w):
        pf.FEATURES = self.features
        return super().choose(w)


class Design(pf.Design):
    def __init__(self, kind, min_gain, features, target):
        self.gate = Gate(kind, min_gain, features, target)


def recogniser_accuracy(w, features, target, train_mask, test_mask):
    g = Gate("recognise", 0., features, target)
    y = g.labels(w)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(
        w.loc[train_mask, list(features)].to_numpy(float), y[train_mask])
    return float((model.predict(w.loc[test_mask, list(features)].to_numpy(float)) == y[test_mask]).mean())


def main(out_path, designs):
    P = pf.measured_prices()
    w = with_relative(pf.load(), pd.read_csv(pf.OUT / "reference_features.csv"))
    folds = list(GroupKFold(5).split(w, groups=w.source_sha256))
    cas, fix = [], []
    for tr, va in folds:
        cas.append(pf.Cascade(False).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
        fix.append(pf.Cascade(True).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va]))
    cascade, fixed = pd.concat(cas).loc[w.index], pd.concat(fix).loc[w.index]
    print("cascade gain", round(cascade.utility.mean(), 4), "best fixed gain", round(fixed.utility.mean(), 4), flush=True)
    sets = {"raw": RAW, "rel": REL, "rel+raw": REL + RAW}
    report = {}
    for spec in designs:
        kind, min_gain, fset, target = spec.split("|")
        feats = sets[fset]
        parts = [Design(kind, float(min_gain), feats, target).fit(w.iloc[tr], P).apply(w.iloc[va], P).set_index(w.index[va])
                 for tr, va in folds]
        applied = pd.concat(parts).loc[w.index]
        m = pf.metrics(w, applied, cascade, fixed, P)
        loco, acc = {}, {}
        for c in sorted(set(w.category)):
            inside = (w.category == c).to_numpy()
            loco[c] = float(Design(kind, float(min_gain), feats, target).fit(w[~inside], P).apply(w[inside], P).utility.mean())
            acc[c] = recogniser_accuracy(w, feats, target, ~inside, inside)
        deploy = g2.deployment_feasibility(applied)
        rl = pf.rules(m, loco, deploy)
        rec = {**pf.r4(m), "loco": pf.r4(loco), "loco_recogniser_accuracy": pf.r4(acc),
               "deployment": [pf.r4({k: v for k, v in h.items() if k in ("evaluation_coverage", "evaluation_selective_risk")})
                              for h in deploy["halves"]],
               "restorations_used": applied.restoration.value_counts().to_dict(),
               "rules": rl, "qualifies": all(rl.values()), "failed": [k for k, v in rl.items() if not v]}
        report[spec] = rec
        print(f"\n{spec}: failed {rec['failed']}", flush=True)
        print(json.dumps({k: rec[k] for k in ("gain_over_stop", "gain_over_cascade_at_mix", "gain_over_best_fixed",
                                              "harm_at_half_anomalous", "restoration_rate", "restoration_harm_reduction",
                                              "min_restored_per_category", "loco", "loco_recogniser_accuracy",
                                              "deployment", "restorations_used")}), flush=True)
    with open(out_path, "w", newline="\n") as handle:
        json.dump(report, handle, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
