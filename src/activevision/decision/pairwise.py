"""Optional linear pairwise logistic ranking experiment, fitted within states."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from activevision.decision.model import STATE_COLUMNS, TARGET_COLUMN


class PairwiseRanker:
    def __init__(self, transform):
        self.transform = transform
        self.model = LogisticRegression(fit_intercept=False, max_iter=1000, C=1.0)

    def fit(self, features, table):
        matrix = self.transform.fit_transform(features)
        differences, labels, weights = [], [], []
        frame = table.reset_index(drop=True)
        for indices in frame.groupby(list(STATE_COLUMNS), sort=False).indices.values():
            pairs = []
            for position, left in enumerate(indices):
                for right in indices[position + 1:]:
                    gap = frame.iloc[left][TARGET_COLUMN] - frame.iloc[right][TARGET_COLUMN]
                    if gap != 0:
                        pairs.append((left, right, gap > 0))
            for left, right, preferred in pairs:
                difference = matrix[left] - matrix[right]
                differences.extend((difference, -difference))
                labels.extend((int(preferred), int(not preferred)))
                weights.extend((1 / len(pairs), 1 / len(pairs)))
        if not differences:
            raise ValueError("pairwise training requires unequal within-state utilities")
        self.model.fit(np.asarray(differences), labels, sample_weight=weights)
        return self

    def predict(self, features):
        return self.model.decision_function(self.transform.transform(features))


def stop_relative_scores(table, predictions):
    frame = table.reset_index(drop=True)
    scores = np.asarray(predictions, dtype=float).copy()
    if scores.shape != (len(frame),) or not np.isfinite(scores).all():
        raise ValueError("invalid ranking scores")
    for indices in frame.groupby(list(STATE_COLUMNS), sort=False).indices.values():
        stops = [i for i in indices if frame.iloc[i].action_kind == "STOP"]
        if len(stops) != 1:
            raise ValueError("each state needs exactly one STOP")
        scores[indices] -= scores[stops[0]]
    return scores
