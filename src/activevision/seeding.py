"""The only sanctioned randomness entry points in the project.

Global NumPy random state is banned project-wide: it is process-global, so it
silently desynchronises across ``SubprocVecEnv`` workers on Windows (spec
section 11.3 item 7). Every module takes an explicit seed and builds its own
local ``Generator`` via :func:`new_rng`.
"""
from __future__ import annotations

import os
import random

import numpy as np


def new_rng(seed: int) -> np.random.Generator:
    """Return a local, independent random generator.

    Args:
        seed: Any non-negative integer.

    Returns:
        A ``numpy.random.Generator`` that shares no state with any other.
    """
    return np.random.default_rng(seed)


def set_seed(seed: int, *, deterministic_cudnn: bool = True) -> None:
    """Seed python-random and torch for reproducible model behaviour.

    This deliberately does **not** seed global NumPy state. Use :func:`new_rng`.

    Args:
        seed: Any non-negative integer.
        deterministic_cudnn: Force deterministic cuDNN kernels. Slower, but
            required for the spec's matching-early-trajectories check.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
