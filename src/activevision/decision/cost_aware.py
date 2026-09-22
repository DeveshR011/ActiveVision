"""Experimental pre-cost value regression with exact measured-cost subtraction."""

import math

import numpy as np

from activevision.decision.ranking import _regressor, engineer_transfer_features, state_relative_utility


class CostAwareUtility:
    """Separate uncertain action value from its known price; STOP remains zero."""

    def __init__(self, config, cost_weight, seed=20260901):
        if not math.isfinite(cost_weight) or cost_weight < 0 or config.objective != "regression":
            raise ValueError("cost-aware model needs regression and a finite nonnegative cost weight")
        self.cost_weight = cost_weight
        self.model = _regressor(config, seed)

    @staticmethod
    def features(table):
        features = engineer_transfer_features(table)
        # Price must not be learned a second time inside the value head.
        for column in ("incremental_cost", "cost_fraction_of_budget", "log_incremental_cost"):
            features[column] = 0.0
        features["budget_slack"] = features["remaining_budget_fraction"]
        return features

    @staticmethod
    def costs(table):
        costs = table.incremental_cost.to_numpy(dtype=float)
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("costs must be finite and nonnegative")
        if (costs[table.action_kind.to_numpy() == "STOP"] != 0).any():
            raise ValueError("STOP must have zero incremental cost")
        return costs

    def fit(self, table):
        if set(table.protocol_split) != {"development"}:
            raise ValueError("cost-aware fitting requires development only")
        target = state_relative_utility(table) + self.cost_weight * self.costs(table)
        self.model.fit(self.features(table), target)
        return self

    def predict(self, table):
        costs = self.costs(table)
        values = self.model.predict(self.features(table)) - self.cost_weight * costs
        values[table.action_kind.to_numpy() == "STOP"] = 0.0
        return values
