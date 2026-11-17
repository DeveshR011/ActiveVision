"""A fitted sklearn HistGradientBoostingClassifier evaluated for one state with vectorised NumPy: every tree is
walked at once, one level per step, for the model's maximum depth. Same trees, same thresholds (x <= threshold goes
left), same argmax; inputs must be finite (the gate statistics always are)."""
import numpy as np


class FastHGB:
    def __init__(self, model):
        k = model.n_trees_per_iteration_
        feature, threshold, left, right, leaf, value, roots, cls = [], [], [], [], [], [], [], []
        offset, depth = 0, 0
        for iteration in model._predictors:
            for c, tree in enumerate(iteration):
                nodes = tree.nodes
                roots.append(offset)
                cls.append(c)
                feature.append(nodes["feature_idx"].astype(np.int64))
                threshold.append(nodes["num_threshold"].astype(np.float64))
                left.append(nodes["left"].astype(np.int64) + offset)
                right.append(nodes["right"].astype(np.int64) + offset)
                leaf.append(nodes["is_leaf"].astype(bool))
                value.append(nodes["value"].astype(np.float64))
                depth = max(depth, int(nodes["depth"].max()))
                offset += len(nodes)
        self.feature, self.threshold = np.concatenate(feature), np.concatenate(threshold)
        self.left, self.right = np.concatenate(left), np.concatenate(right)
        self.leaf, self.value = np.concatenate(leaf), np.concatenate(value)
        self.roots, self.cls, self.depth, self.k = np.array(roots), np.array(cls), depth, k
        self.baseline = np.asarray(model._baseline_prediction, dtype=np.float64).ravel()
        self.classes = model.classes_
        # internal nodes point left/right; leaves point to themselves so a fixed number of steps is safe
        self.left[self.leaf] = np.flatnonzero(self.leaf)
        self.right[self.leaf] = np.flatnonzero(self.leaf)
        self.feature[self.leaf] = 0

    def raw(self, x):
        idx = self.roots
        for _ in range(self.depth):
            idx = np.where(x[self.feature[idx]] <= self.threshold[idx], self.left[idx], self.right[idx])
        return self.baseline + np.bincount(self.cls, weights=self.value[idx], minlength=self.k)

    def predict_one(self, x):
        return self.classes[int(np.argmax(self.raw(np.asarray(x, dtype=np.float64))))]
