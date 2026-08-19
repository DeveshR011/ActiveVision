"""Tier gating (spec section 3).

A pure function, tested as one. Given a confidence and the tier already
applied, decide whether to escalate, and to what.

The escalation ladder only means anything if the tiers have genuinely
different prices, which is why Tier 2 is feed-forward and Tier 3 is the only
latent-diffusion rung.
"""
from __future__ import annotations

from dataclasses import dataclass

from activevision.restoration.base import Tier


@dataclass(frozen=True)
class TierThresholds:
    """Confidence below which each tier escalates to the next.

    Args:
        classical: Escalate NONE -> CLASSICAL below this confidence.
        super_resolution: Escalate CLASSICAL -> SUPER_RESOLUTION below this.
        generative: Escalate SUPER_RESOLUTION -> GENERATIVE below this.

    Thresholds must be non-increasing: each rung is more expensive, so it takes
    a *lower* confidence to justify it. An increasing ladder would escalate to
    the costliest tier on cases the cheap tier already resolved.
    """

    classical: float = 0.90
    super_resolution: float = 0.80
    generative: float = 0.65

    def __post_init__(self) -> None:
        values = (self.classical, self.super_resolution, self.generative)
        for value in values:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"thresholds must lie in [0, 1], got {value}")
        if not values[0] >= values[1] >= values[2]:
            raise ValueError(
                f"thresholds must be non-increasing (each tier costs more, so "
                f"needs lower confidence to justify), got {values}"
            )


def select_next_tier(
    confidence: float,
    current_tier: Tier = Tier.NONE,
    thresholds: TierThresholds | None = None,
    max_tier: Tier = Tier.GENERATIVE,
) -> Tier | None:
    """Decide the next restoration tier to invoke.

    Args:
        confidence: Max class probability from the classifier, in [0, 1].
        current_tier: The highest tier already applied to this image.
        thresholds: Escalation thresholds. Defaults to :class:`TierThresholds`.
        max_tier: Ceiling on escalation. Set below ``GENERATIVE`` to run the
            inspection-only ablation (spec section 5 baseline F) without
            touching any other code.

    Returns:
        The next :class:`Tier` to run, or ``None`` to stop -- either because
        confidence is sufficient or because the ladder is exhausted.

    Raises:
        ValueError: If ``confidence`` lies outside [0, 1].
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must lie in [0, 1], got {confidence}")
    thresholds = thresholds or TierThresholds()

    ladder: tuple[tuple[Tier, Tier, float], ...] = (
        (Tier.NONE, Tier.CLASSICAL, thresholds.classical),
        (Tier.CLASSICAL, Tier.SUPER_RESOLUTION, thresholds.super_resolution),
        (Tier.SUPER_RESOLUTION, Tier.GENERATIVE, thresholds.generative),
    )
    for source, target, threshold in ladder:
        if current_tier is not source:
            continue
        if confidence >= threshold:
            return None
        return target if target <= max_tier else None
    return None
