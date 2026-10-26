"""One-sided empirical-Bernstein bounds for independent source means.

Maurer and Pontil (2009), theorem 4: for i.i.d. values in an interval of
width R, with probability at least 1 - delta,

    E[Z] <= mean + sqrt(2 * var * log(2/delta) / n) + 7 * R * log(2/delta) / (3 * (n - 1))

where var is the unbiased sample variance. The bound adapts to small variance,
which matters when most sources carry zero harm. It does not repair adaptive
reuse of the same sources or external distribution shift.
"""

import math

import numpy as np


def eb_upper(mean, variance, n, *, delta, value_range):
    """Vectorised bound from summary statistics; arrays broadcast elementwise."""
    if type(n) is not int or n < 2 or not 0 < delta < 1 or not value_range > 0:
        raise ValueError("invalid empirical-Bernstein inputs")
    mean, variance = np.asarray(mean, dtype=float), np.asarray(variance, dtype=float)
    if not (np.isfinite(mean).all() and np.isfinite(variance).all()) or (variance < 0).any():
        raise ValueError("non-finite mean or negative variance")
    log_term = math.log(2 / delta)
    return (mean + np.sqrt(2 * variance * log_term / n)
            + 7 * value_range * log_term / (3 * (n - 1)))


def sample_eb_upper(values, *, delta, value_range):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("values must be a finite vector")
    return float(eb_upper(values.mean(), values.var(ddof=1) if len(values) > 1 else 0.,
                          len(values), delta=delta, value_range=value_range))
