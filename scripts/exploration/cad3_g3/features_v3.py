"""The v2 gate statistics (features_v2.V2), computed with fewer passes: filters run on a float32 copy, the mean
and spread come from the 256-bin histogram (exact), and L1 sums use cv2.norm. Same definitions as features_v2."""
import numpy as np

from features_v2 import IMMERKAER, V2

LEVELS = np.arange(256, dtype=np.float64)
QUANTILES = np.array([.01, .5, .99])


def features(view):
    import cv2
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    n = float(h * w)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    cdf = np.cumsum(hist) / n
    p01, p50, p99 = np.searchsorted(cdf, QUANTILES).astype(float)
    mean = float(hist @ LEVELS) / n
    std = float(np.sqrt(max(float(hist @ (LEVELS * LEVELS)) / n - mean * mean, 0.)))
    g = gray.astype(np.float32)  # the float filter paths are several times faster than uint8 -> float
    residual = cv2.filter2D(g, -1, IMMERKAER)
    noise = float(np.sqrt(np.pi / 2) * cv2.norm(residual[1:-1, 1:-1], cv2.NORM_L1) / (6 * (w - 2) * (h - 2)))
    sharp = (cv2.norm(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.NORM_L1)
             + cv2.norm(cv2.Sobel(g, cv2.CV_32F, 0, 1), cv2.NORM_L1)) / n
    _, lap_std = cv2.meanStdDev(cv2.Laplacian(g, cv2.CV_32F))
    lap = float(lap_std[0, 0]) ** 2
    return {"v2_noise": noise, "v2_noise_rel": noise / (mean + 1.), "v2_p01": p01, "v2_p50": p50, "v2_p99": p99,
            "v2_sharp_rel": sharp / (std + 1.), "v2_lap_rel": float(np.log((lap + 1e-3) / (std ** 2 + 1.))),
            "v2_dark_frac": float(cdf[20])}
