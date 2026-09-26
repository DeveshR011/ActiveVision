"""Frozen joint utility/harm rule shared by selection, calibration and inference."""

import math

from activevision.decision.ranking import RankedVOIEstimator, choose_actions, engineer_transfer_features


def select_joint_actions(table, scores, harms, margin, harm_cap):
    if not math.isfinite(margin) or margin < 0 or not 0 <= harm_cap <= 1:
        raise ValueError("invalid frozen margin/harm cutoff")
    return choose_actions(table, scores - margin, harms, harm_cap)


class FrozenJointPolicy(RankedVOIEstimator):
    def __init__(self, config, margin, harm_cap):
        super().__init__(config)
        if not math.isfinite(margin) or margin < 0 or not 0 <= harm_cap <= 1:
            raise ValueError("invalid frozen policy rule")
        self.margin, self.harm_cap = margin, harm_cap

    def select(self, table):
        if self.harm_bound is None:
            raise ValueError("joint policy is not fitted")
        return select_joint_actions(table, self.predict(table),
            self.harm_bound.predict_mean(engineer_transfer_features(table)), self.margin, self.harm_cap)
