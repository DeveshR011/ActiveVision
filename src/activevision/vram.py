"""VRAM snapshots and guards for the 6 GB budget (spec section 4).

The 6141 MiB card is the binding constraint on this project, so every GPU phase
reports allocated/reserved memory before and after rather than discovering the
limit as a mid-run OOM.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Iterator

_MIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class VramSnapshot:
    """A point-in-time view of GPU memory, in MiB."""

    allocated_mb: float
    reserved_mb: float
    total_mb: float
    available: bool

    def __str__(self) -> str:
        if not self.available:
            return "VRAM: no CUDA device"
        return (
            f"VRAM: {self.allocated_mb:7.1f} MiB allocated / "
            f"{self.reserved_mb:7.1f} MiB reserved / {self.total_mb:7.1f} MiB total"
        )


def snapshot() -> VramSnapshot:
    """Capture current GPU memory usage. Safe to call without CUDA."""
    try:
        import torch
    except ImportError:
        return VramSnapshot(0.0, 0.0, 0.0, available=False)
    if not torch.cuda.is_available():
        return VramSnapshot(0.0, 0.0, 0.0, available=False)
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return VramSnapshot(
        allocated_mb=torch.cuda.memory_allocated() / _MIB,
        reserved_mb=torch.cuda.memory_reserved() / _MIB,
        total_mb=properties.total_memory / _MIB,
        available=True,
    )


def free_mb() -> float:
    """MiB currently unreserved on the device. Returns ``inf`` without CUDA."""
    state = snapshot()
    if not state.available:
        return float("inf")
    return state.total_mb - state.reserved_mb


def require_free(required_mb: float) -> None:
    """Raise before starting work that cannot fit.

    Raises:
        MemoryError: If less than ``required_mb`` is unreserved.
    """
    available = free_mb()
    if available < required_mb:
        raise MemoryError(
            f"need {required_mb:.0f} MiB free VRAM, only {available:.0f} MiB available. "
            f"{snapshot()}"
        )


def empty_cache() -> None:
    """Release cached blocks back to the driver. No-op without CUDA."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def vram_report(label: str, *, verbose: bool = True) -> Iterator[None]:
    """Print VRAM before and after a phase, plus the delta.

    Args:
        label: Phase name, printed alongside the numbers.
        verbose: Set False to keep the guard without the printing.
    """
    before = snapshot()
    if verbose:
        print(f"[vram] {label}: before -> {before}")
    try:
        yield
    finally:
        after = snapshot()
        if verbose:
            delta = after.allocated_mb - before.allocated_mb
            print(f"[vram] {label}: after  -> {after} (delta {delta:+.1f} MiB)")
