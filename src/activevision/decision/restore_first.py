"""Restore-first gating: decide from image statistics, restore, then classify once.

r1 gated restoration after a first classifier pass, so every restoration paid for a
second pass: 1.0 of classical restoration's 1.1568 incremental cost. Here the gate
sees only image statistics, so the restored view replaces the first view and a
restoration's incremental cost is its tier price alone. Outcomes are unchanged: the
classifier still scores either the degraded view (STOP) or the restored one.
"""

import numpy as np
import pandas as pd

IMAGE_FEATURES = ("luma_mean", "luma_std", "log_laplacian_var", "noise_mad", "blockiness")
LAMBDAS = (0., .5, 1., 2., 3.)
FOLDS = 5


def restore_first_prices(tier_costs, actions):
    """Incremental cost per action: the tier price only, because no extra pass is made."""
    prices = {}
    for action in actions:
        if action == "stop":
            prices[action] = 0.0
        elif action.startswith("classical:"):
            prices[action] = float(tier_costs["CLASSICAL"])
        elif action == "esrgan":
            prices[action] = float(tier_costs["SUPER_RESOLUTION"])
        else:
            raise ValueError(f"no price for {action}")
    return prices


def reprice(rows, prices, cost_weight):
    """Re-derive utility from the observed correctness change and restore-first prices."""
    unknown = set(rows.action_key) - set(prices)
    if unknown:
        raise ValueError(f"no price for {sorted(unknown)}")
    cost = rows.action_key.map(prices).astype(float)
    reduction = rows.after_correct.astype(int) - rows.before_correct.astype(int)
    return rows.assign(incremental_cost=cost, risk_reduction=reduction,
                       helpful=(reduction > 0).astype(int), harmful=(reduction < 0).astype(int),
                       expected_utility=reduction - cost_weight * cost)


class ConstantHarm:
    def __init__(self, value):
        self.value = float(value)

    def predict_proba(self, features):
        return np.column_stack([np.full(len(features), 1 - self.value), np.full(len(features), self.value)])


def _boosting(kind, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor if kind == "regressor" else HistGradientBoostingClassifier
    return model(learning_rate=.06, max_iter=120, max_leaf_nodes=31, l2_regularization=1.0,
                 random_state=seed, early_stopping=False)


def fit_models(rows, features=IMAGE_FEATURES, seed=0):
    """Per restoration action: a utility regressor and a harm classifier on ``features``."""
    models = {}
    for action in sorted(set(rows.action_key) - {"stop"}):
        part = rows[rows.action_key == action]
        x = part[list(features)].to_numpy(dtype=float)
        utility = _boosting("regressor", seed).fit(x, part.expected_utility.to_numpy(dtype=float))
        harm = part.harmful.to_numpy(dtype=int)
        harm_model = (_boosting("classifier", seed).fit(x, harm) if len(np.unique(harm)) == 2
                      else ConstantHarm(harm.mean() if len(harm) else 0.0))
        models[action] = (utility, harm_model)
    return models


def select(models, rows, penalty, features=IMAGE_FEATURES):
    """Per state, the best restoration score if above zero, else STOP."""
    stop = rows[rows.action_key == "stop"].set_index("state_id")
    x = stop[list(features)].to_numpy(dtype=float)
    scores = pd.DataFrame({action: utility.predict(x) - penalty * harm.predict_proba(x)[:, 1]
                           for action, (utility, harm) in models.items()}, index=stop.index)
    choice = scores.idxmax(axis=1).where(scores.max(axis=1) > 0, "stop")
    indexed = rows.set_index(["state_id", "action_key"])
    return indexed.loc[list(zip(choice.index, choice))].reset_index()


def out_of_fold(rows, features=IMAGE_FEATURES, lambdas=LAMBDAS, folds=FOLDS):
    """Selections at every λ from models fitted on the other source-grouped folds."""
    from sklearn.model_selection import GroupKFold
    stop = rows[rows.action_key == "stop"]
    picks = {penalty: [] for penalty in lambdas}
    for fold, (train, _) in enumerate(GroupKFold(folds).split(stop, groups=stop.source_sha256)):
        sources = set(stop.iloc[train].source_sha256)
        models = fit_models(rows[rows.source_sha256.isin(sources)], features, seed=fold)
        held = rows[~rows.source_sha256.isin(sources)]
        if set(held.source_sha256) & sources:
            raise ValueError("source leakage across folds")
        for penalty in lambdas:
            picks[penalty].append(select(models, held, penalty, features))
    return {penalty: pd.concat(frames, ignore_index=True) for penalty, frames in picks.items()}
