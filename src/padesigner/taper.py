"""Amplitude tapers (per axis, normalized to a maximum of 1)."""
from __future__ import annotations

import warnings

import numpy as np


def taper_1d(kind: str, n: int, sll_db: float = 25.0, nbar: int = 4) -> np.ndarray:
    if n == 1 or kind == "uniform":
        return np.ones(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "chebyshev":
            from scipy.signal.windows import chebwin
            a = chebwin(n, at=sll_db, sym=True)
        elif kind == "taylor":
            from scipy.signal.windows import taylor
            a = taylor(n, nbar=nbar, sll=sll_db, norm=False, sym=True)
        else:
            raise ValueError(f"Unknown taper: {kind}")
    a = np.asarray(a, dtype=float)
    return a / np.max(a)


def taper_efficiency(a: np.ndarray) -> float:
    """Taper efficiency |Σa|² / (N Σa²)."""
    a = np.asarray(a, dtype=float).ravel()
    return float(np.sum(a) ** 2 / (a.size * np.sum(a ** 2)))


def is_monotonic_from_center(a: np.ndarray) -> bool:
    """True if the amplitude decreases from the center toward the edges (checks for edge spikes)."""
    a = np.asarray(a, dtype=float)
    half = a[(a.size - 1) // 2::-1] if a.size > 1 else a
    return bool(np.all(np.diff(half) <= 1e-12))
