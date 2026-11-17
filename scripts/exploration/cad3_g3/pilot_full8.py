"""Report-only, development pool: pilot_full6 with restoration-aware look calibration. For each category, look size,
restoration r (restored views only; the unrestored looks and STOP keep their clean calibration) and recognised axis k,
a recalibration of the look's calibrated probability is fitted on that category's own validation pool (val_*.csv,
weighted to the protocol's 1/3 anomalous mix) and applied to development states the recogniser assigns to k.
kind "platt": p' = sigmoid(a * logit(p) + b), decide p' >= 0.5; kind "shift": the accuracy-best threshold t,
p' = sigmoid(logit(p) - logit(t)). Feature price is passed in (measured separately). Not evidence.

Usage: pilot_full8.py <menu> <out.json> <platt|shift> <feature_price_units> "global|axis|v2" ..."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
import pilot_full as pf  # noqa: E402
import pilot_full6 as p6  # noqa: E402

EPS, MIN_STATES, MIX = 1e-6, 60, 1 / 3


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def weights(y):
    n1, n0 = max(int(y.sum()), 1), max(int((1 - y).sum()), 1)
    return np.where(y == 1, MIX / n1, (1 - MIX) / n0)


def fit_map(p, y, kind):
    """A monotone map from the look's probability to a recalibrated one; None when the cell is too thin."""
    if len(y) < MIN_STATES or y.min() == y.max():
        return None
    z, sw = logit(p), weights(y)
    if kind == "platt":
        m = LogisticRegression(C=1e4).fit(z[:, None], y, sample_weight=sw * len(y))
        a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
        if a <= 0:
            return None
        return lambda q: 1 / (1 + np.exp(-(a * logit(q) + b)))
    order = np.argsort(z)
    zs, ys, ws = z[order], y[order], sw[order]
    # weighted accuracy when the first i sorted states are called normal and the rest anomalous
    below_normal = np.concatenate([[0.], np.cumsum(ws * (ys == 0))])
    above_anom = np.concatenate([np.cumsum((ws * (ys == 1))[::-1])[::-1], [0.]])
    i = int(np.argmax(below_normal + above_anom))
    c = zs[0] - 1. if i == 0 else zs[-1] + 1. if i == len(zs) else (zs[i - 1] + zs[i]) / 2
    return lambda q: 1 / (1 + np.exp(-(logit(q) - c)))


def recalibrate(w, kind, menu, model, cols):
    w = w.copy()
    dev_feats = pd.read_csv(pf.OUT / "dev_features_v2.csv")
    dv = w[["source_sha256", "axis", "severity"]].merge(dev_feats, on=["source_sha256", "axis", "severity"], how="left")
    w["_k"] = model.predict(dv[list(cols)].to_numpy(float))
    method, scope, keying = (kind.split(":") + ["restored", "axis"])[:3] if ":" in kind else (kind, "restored", "axis")
    # scope "all" also recalibrates the unrestored looks, STOP included, so restoration must beat a recalibrated STOP;
    # keying "pooled" fits one map per category, look size and restoration over every validation condition
    restored = [r for r in menu if r != "none" or scope == "all"]
    fitted, fallback = 0, 0
    for c in sorted(set(w.category)):
        val = pd.read_csv(pf.OUT / f"val_{c}.csv")
        vf = pd.read_csv(pf.OUT / f"val_features_{c}.csv")
        keys = vf[["source_sha256", "axis", "severity"]].copy()
        keys["_k"] = model.predict(vf[list(cols)].to_numpy(float))
        val = val.merge(keys, on=["source_sha256", "axis", "severity"], how="left", validate="many_to_one")
        rows_c = (w.category == c).to_numpy()
        for r in restored:
            vr = val[val.restoration == r]
            for s in (128, 512):
                pooled = fit_map(vr[f"p{s}"].to_numpy(), vr.label.to_numpy(int), method)
                for k in sorted(set(w.loc[rows_c, "_k"])):
                    vk = vr[vr._k == k]
                    f = None if keying == "pooled" else fit_map(vk[f"p{s}"].to_numpy(), vk.label.to_numpy(int), method)
                    if f is None:
                        f, fallback = pooled, fallback + 1
                    else:
                        fitted += 1
                    if f is None:
                        continue
                    m = rows_c & (w._k == k).to_numpy()
                    q = f(w.loc[m, f"p{s}|{r}"].to_numpy())
                    w.loc[m, f"p{s}|{r}"] = q
                    w.loc[m, f"correct{s}|{r}"] = ((q >= .5).astype(int) == w.loc[m, "label"].to_numpy(int)).astype(int)
    print(f"recalibrated cells: {fitted} fitted, {fallback} pooled fallbacks", flush=True)
    return w.drop(columns="_k")


if __name__ == "__main__":
    menu_name, out_path, kind, fc = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    designs = sys.argv[5:]
    import pilot_full3 as p3
    from sklearn.ensemble import HistGradientBoostingClassifier
    menu = p3.MENUS[menu_name]
    cols = p6.SETS["v2"]
    p6.TRAIN = pd.read_csv(pf.OUT / "recogniser_train_features_v3.csv")  # same statistics, faster code

    def depth6(cols, target):  # the priced recogniser (gate_prices.json: hgb300_depth6)
        assert target == "axis"
        return HistGradientBoostingClassifier(max_iter=300, max_depth=6, random_state=0).fit(
            p6.TRAIN[list(cols)].to_numpy(float), p6.TRAIN.axis.to_numpy())
    p6.recogniser = depth6
    model = p6.recogniser(cols, "axis")
    original = pf.load
    pf.load = lambda extra=(): recalibrate(original(extra), kind, menu, model, cols)
    p6.feature_price = lambda name: fc
    if any(d.startswith("robusttrim|") for d in designs):
        # per recognised axis, the (restoration, second-look mode, tau) with the best mean over training categories
        # after dropping the single most favourable category (pilot_full7.Robust with a trimmed aggregate)
        import pilot_full7 as p7

        def trimmed(part, rf, rs, tau, P):
            u = pf.outcome(part, rf, rs, tau, P).utility.to_numpy()
            v = np.sort(pd.Series(u).groupby(part.category.to_numpy()).mean().to_numpy())
            return float(v[:-1].mean()) if len(v) > 1 else float(v.mean())
        p7.median_over_categories = trimmed
        p6.PerKey = lambda model, cols, fc, menu, target: p7.Robust(model, cols, fc, menu, "perkey")
        designs = [d.replace("robusttrim|", "perkey|") for d in designs]
    p6.main(menu_name, out_path, designs)
