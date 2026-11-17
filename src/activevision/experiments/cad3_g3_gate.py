"""3CAD g3 gate: eight statistics of the unrestored 128 px view and a priced condition recogniser.

Spec: docs/superpowers/specs/2026-11-08-cad3-g3-design.md, section D. The statistics are those of the exploration's
``features_v3`` (the faster implementation of ``features_v2``). The recogniser is a depth-6 histogram gradient boosting
classifier of the degradation axis, evaluated for one state at a time by :class:`FastRecogniser`, a vectorised walk of
the same trees, which is what the gate price measures.
"""

import numpy as np

STATISTICS = ("v2_noise", "v2_noise_rel", "v2_p01", "v2_p50", "v2_p99", "v2_sharp_rel", "v2_lap_rel", "v2_dark_frac")
IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
RECOGNISER = {"max_iter": 300, "max_depth": 6, "random_state": 0}
_LEVELS = np.arange(256, dtype=np.float64)
_QUANTILES = np.array([.01, .5, .99])


def statistics(view):
    """The eight gate statistics of a uint8 RGB view."""
    import cv2
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    n = float(h * w)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    cdf = np.cumsum(hist) / n
    p01, p50, p99 = np.searchsorted(cdf, _QUANTILES).astype(float)
    mean = float(hist @ _LEVELS) / n
    std = float(np.sqrt(max(float(hist @ (_LEVELS * _LEVELS)) / n - mean * mean, 0.)))
    g = gray.astype(np.float32)
    residual = cv2.filter2D(g, -1, IMMERKAER)
    noise = float(np.sqrt(np.pi / 2) * cv2.norm(residual[1:-1, 1:-1], cv2.NORM_L1) / (6 * (w - 2) * (h - 2)))
    sharp = (cv2.norm(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.NORM_L1) + cv2.norm(cv2.Sobel(g, cv2.CV_32F, 0, 1), cv2.NORM_L1)) / n
    _, lap_std = cv2.meanStdDev(cv2.Laplacian(g, cv2.CV_32F))
    lap = float(lap_std[0, 0]) ** 2
    return {"v2_noise": noise, "v2_noise_rel": noise / (mean + 1.), "v2_p01": p01, "v2_p50": p50, "v2_p99": p99,
            "v2_sharp_rel": sharp / (std + 1.), "v2_lap_rel": float(np.log((lap + 1e-3) / (std ** 2 + 1.))),
            "v2_dark_frac": float(cdf[20])}


def matrix(frame):
    return frame[list(STATISTICS)].to_numpy(float)


def train_recogniser(table):
    """The recogniser of the degradation axis, trained once on the training-pool statistics table."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    if set(STATISTICS) - set(table) or "axis" not in table:
        raise ValueError("the recogniser table needs the eight statistics and the axis")
    with threadpool_limits(2):
        return HistGradientBoostingClassifier(**RECOGNISER).fit(matrix(table), table.axis.to_numpy())


class FastRecogniser:
    """A fitted sklearn HistGradientBoostingClassifier evaluated for one state with NumPy.

    Every tree is walked at once, one level per step, for the model's maximum depth. The trees, thresholds
    (``x <= threshold`` goes left) and argmax are sklearn's. Inputs must be finite, as the gate statistics are.
    """

    def __init__(self, model):
        k = model.n_trees_per_iteration_
        if k < 3:
            raise ValueError("the recogniser is a multiclass model; binary models decide by the sign instead")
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
        leaves = np.flatnonzero(self.leaf)  # leaves point to themselves, so a fixed number of steps is safe
        self.left[leaves], self.right[leaves], self.feature[leaves] = leaves, leaves, 0

    def raw(self, x):
        idx = self.roots
        for _ in range(self.depth):
            idx = np.where(x[self.feature[idx]] <= self.threshold[idx], self.left[idx], self.right[idx])
        return self.baseline + np.bincount(self.cls, weights=self.value[idx], minlength=self.k)

    def predict_one(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (len(STATISTICS),) or not np.isfinite(x).all():
            raise ValueError("one finite vector of the eight statistics")
        return self.classes[int(np.argmax(self.raw(x)))]


def gate_call(fast):
    """The priced gate step: statistics of a uint8 view, then the recogniser's axis."""
    def call(view):
        s = statistics(view)
        return fast.predict_one(np.array([s[name] for name in STATISTICS]))
    return call
