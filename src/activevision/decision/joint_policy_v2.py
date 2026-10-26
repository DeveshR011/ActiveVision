"""Penalised joint utility/harm rule shared by v2 selection and any later certification.

Kept separate from ``joint_policy``: v1 bundles hash that module, so it stays
byte-identical. With penalty 0 and every action kind allowed, this rule
reproduces ``select_joint_actions`` exactly.
"""

import math

import numpy as np

from activevision.decision.ranking import RankedVOIEstimator, choose_actions, engineer_transfer_features


def validate_rule(margin, harm_cap, penalty, action_kinds):
    if (not math.isfinite(margin) or margin < 0 or not 0 <= harm_cap <= 1
            or not math.isfinite(penalty) or penalty < 0):
        raise ValueError("invalid frozen margin/harm cutoff/penalty")
    if action_kinds is not None and (not action_kinds or "STOP" in action_kinds
            or not all(isinstance(kind, str) and kind for kind in action_kinds)):
        raise ValueError("action set must be None or non-empty non-STOP kinds")


def select_penalised_actions(table, scores, harms, margin, harm_cap, penalty, action_kinds=None):
    validate_rule(margin, harm_cap, penalty, action_kinds)
    scores, harms = np.asarray(scores, dtype=float), np.asarray(harms, dtype=float)
    adjusted = scores - penalty * harms - margin
    if action_kinds is not None:
        # Zero, like STOP, is never strictly positive, so excluded kinds cannot be chosen.
        allowed = table.action_kind.isin(action_kinds).to_numpy() | (table.action_kind == "STOP").to_numpy()
        adjusted = np.where(allowed, adjusted, 0.)
    return choose_actions(table, adjusted, harms, harm_cap)


class PenalisedJointPolicy(RankedVOIEstimator):
    def __init__(self, config, margin, harm_cap, penalty, action_kinds=None):
        super().__init__(config)
        action_kinds = None if action_kinds is None else tuple(action_kinds)
        validate_rule(margin, harm_cap, penalty, action_kinds)
        self.margin, self.harm_cap, self.penalty, self.action_kinds = margin, harm_cap, penalty, action_kinds

    def select(self, table):
        if self.harm_bound is None:
            raise ValueError("joint policy is not fitted")
        return select_penalised_actions(table, self.predict(table),
            self.harm_bound.predict_mean(engineer_transfer_features(table)),
            self.margin, self.harm_cap, self.penalty, self.action_kinds)
