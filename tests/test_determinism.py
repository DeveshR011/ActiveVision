"""Guards the project-wide rule that no module uses global NumPy random state."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from activevision.seeding import new_rng, set_seed

SRC = Path(__file__).resolve().parents[1] / "src" / "activevision"

BANNED_GLOBAL_CALLS = {
    "seed", "rand", "randn", "randint", "choice", "shuffle",
    "permutation", "uniform", "normal", "random_sample", "random",
}


def test_no_global_numpy_random_state() -> None:
    """np.random.<fn>(...) mutates process-global state and breaks SubprocVecEnv."""
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            value = node.value
            if (
                isinstance(value, ast.Attribute)
                and value.attr == "random"
                and isinstance(value.value, ast.Name)
                and value.value.id == "np"
                and node.attr in BANNED_GLOBAL_CALLS
            ):
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno} np.random.{node.attr}")
    assert not offenders, "global NumPy random state used:\n" + "\n".join(offenders)


def test_new_rng_is_a_local_generator() -> None:
    assert isinstance(new_rng(123), np.random.Generator)


def test_new_rng_is_reproducible() -> None:
    assert new_rng(7).random() == new_rng(7).random()


def test_new_rng_differs_across_seeds() -> None:
    assert new_rng(7).random() != new_rng(8).random()


def test_new_rng_does_not_touch_global_state() -> None:
    before = np.random.get_state()[1][:5].copy()
    new_rng(999).random(100)
    after = np.random.get_state()[1][:5]
    assert (before == after).all()


def test_set_seed_makes_torch_reproducible() -> None:
    torch = pytest.importorskip("torch")
    set_seed(42)
    a = torch.rand(8)
    set_seed(42)
    b = torch.rand(8)
    assert torch.equal(a, b)
