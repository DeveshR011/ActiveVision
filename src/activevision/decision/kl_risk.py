"""Chernoff-KL bounds for independent source means in [0, 1].

Invert n * kl(empirical, upper) = log(policy_count / delta).
The bounded-variable MGF is dominated by a Bernoulli MGF; source means need
not themselves be Bernoulli. See Kakade, Stat 928 lecture 6, theorem 2.1.
These bounds do not repair adaptive reuse or external distribution shift.
"""

import math

from activevision.decision.ranking_safety import validate_harm


def bernoulli_kl(p, q):
    if not (math.isfinite(p) and math.isfinite(q) and 0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("KL arguments must be probabilities")
    if p == q:
        return 0.0
    if q in (0, 1):
        return math.inf
    return ((p * math.log(p / q) if p else 0.)
            + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.))


def kl_upper(empirical, sources, *, delta=.05, policy_count=102):
    if (type(sources) is not int or sources < 1 or type(policy_count) is not int
            or policy_count < 1 or not 0 < delta < 1
            or not math.isfinite(empirical) or not 0 <= empirical <= 1):
        raise ValueError("invalid KL risk inputs")
    radius = math.log(policy_count / delta) / sources
    if empirical == 0:
        return -math.expm1(-radius)
    lo, hi = empirical, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if bernoulli_kl(empirical, mid) > radius:
            hi = mid
        else:
            lo = mid
    return hi  # conservative side of numerical bracket


def empirical_budget(sources, *, max_risk=.1, delta=.05, policy_count=102):
    if not 0 < max_risk < 1:
        raise ValueError("invalid risk target")
    if kl_upper(0, sources, delta=delta, policy_count=policy_count) > max_risk:
        raise ValueError("KL certification infeasible even at zero harm")
    lo, hi = 0., max_risk
    for _ in range(80):
        mid = (lo + hi) / 2
        if kl_upper(mid, sources, delta=delta, policy_count=policy_count) <= max_risk:
            lo = mid
        else:
            hi = mid
    return lo


def source_kl_bound(selected, *, delta=.05, policy_count=102, stop_only=False):
    validate_harm(selected.harmful_probability)
    if selected.sample_id.isna().any() or selected.empty:
        raise ValueError("missing source groups")
    means = selected.groupby("sample_id").harmful_probability.mean()
    empirical = float(means.mean())
    upper = kl_upper(empirical, len(means), delta=delta, policy_count=policy_count)
    if stop_only:
        if empirical != 0 or not (selected.action_kind == "STOP").all():
            raise ValueError("structural STOP bound requires only harmless STOP actions")
        upper = 0.
    return empirical, upper
