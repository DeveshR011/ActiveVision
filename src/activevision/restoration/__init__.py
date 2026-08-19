"""Gated restoration tiers (spec section 3).

Three tiers with genuinely different prices, because the cost gradient is what
the cost-aware agent economises against:

* Tier 1 -- classical (CLAHE, unsharp, denoise). Effectively free, CPU.
* Tier 2 -- dedicated feed-forward restoration (Real-ESRGAN via spandrel).
  One forward pass, no sampling loop. This is what makes it cheap.
* Tier 3 -- distilled latent diffusion (SD-Turbo / LCM, 1-4 steps), loaded on
  demand and unloaded after, with the load-swap latency reported as part of the
  cost metric.

Tier 2 is deliberately **not** a latent diffusion model. Making both tiers LDMs
would collapse the price gradient, leave the escalation ladder with one rung,
and make the RL problem degenerate.
"""

from activevision.restoration.base import (
    RestorationResult,
    Restorer,
    Tier,
    TierUnavailable,
)
from activevision.restoration.consistency import ConsistencyResult, score_consistency
from activevision.restoration.gating import TierThresholds, select_next_tier

__all__ = [
    "ConsistencyResult",
    "RestorationResult",
    "Restorer",
    "Tier",
    "TierThresholds",
    "TierUnavailable",
    "score_consistency",
    "select_next_tier",
]
