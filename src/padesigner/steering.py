"""Beam-steering coordinate conversions: Azimuth/Elevation <-> spherical (θ, φ) <-> direction cosines (u, v, w).

Array coordinates
    Array face = xy plane, broadside = +z.
    x axis (Nx direction) = horizontal = Azimuth, y axis (Ny direction) = vertical = Elevation.
    u = sinθ cosφ (x component), v = sinθ sinφ (y component), w = cosθ (z component).

Az/El definitions (two are supported because instruments and tools differ)
    A (default; same as azel in the MATLAB Phased Array Toolbox)
        u = cosEl · sinAz,  v = sinEl,  w = cosEl · cosAz
        El is measured up from the horizontal (xz) plane; Az is measured from broadside within that plane.
    B
        u = sinAz,  v = cosAz · sinEl,  w = cosAz · cosEl
        Az is measured sideways from the vertical (yz) plane; El is measured from broadside within that plane.

Both definitions agree when only Az or only El is nonzero; with both, they diverge as the angles grow.
"""
from __future__ import annotations

import numpy as np

AZEL_CONVS = ("A", "B")
AZEL_CONV_NAMES = {"A": "A (MATLAB azel)", "B": "B"}
AZEL_CONV_FORMULAS = {
    "A": "u = cosEl·sinAz, v = sinEl",
    "B": "u = sinAz, v = cosAz·sinEl",
}


def _check(conv: str) -> None:
    if conv not in AZEL_CONVS:
        raise ValueError(f"Az/El definition must be one of {AZEL_CONVS} (got: {conv})")


def azel_to_uvw(az_deg, el_deg, conv: str = "A"):
    """Az/El [deg] -> direction cosines (u, v, w). Accepts arrays."""
    _check(conv)
    a = np.radians(np.asarray(az_deg, dtype=float))
    e = np.radians(np.asarray(el_deg, dtype=float))
    if conv == "A":
        return np.cos(e) * np.sin(a), np.sin(e) + 0.0 * a, np.cos(e) * np.cos(a)
    return np.sin(a) + 0.0 * e, np.cos(a) * np.sin(e), np.cos(a) * np.cos(e)


def uvw_to_azel(u, v, w, conv: str = "A"):
    """Direction cosines (u, v, w) -> Az/El [deg]."""
    _check(conv)
    u, v, w = (np.asarray(x, dtype=float) for x in (u, v, w))
    if conv == "A":
        el = np.degrees(np.arcsin(np.clip(v, -1.0, 1.0)))
        az = np.degrees(np.arctan2(u, w))
    else:
        az = np.degrees(np.arcsin(np.clip(u, -1.0, 1.0)))
        el = np.degrees(np.arctan2(v, w))
    return az, el


def azel_to_thetaphi(az_deg, el_deg, conv: str = "A"):
    """Az/El [deg] -> (θ, φ) [deg]. φ in (-180, 180]; φ = 0 at broadside (θ = 0)."""
    u, v, w = azel_to_uvw(az_deg, el_deg, conv)
    th = np.degrees(np.arccos(np.clip(w, -1.0, 1.0)))
    ph = np.degrees(np.arctan2(v, u))
    ph = np.where(np.hypot(u, v) < 1e-12, 0.0, ph)
    return th, ph


def thetaphi_to_azel(theta_deg, phi_deg, conv: str = "A"):
    """(θ, φ) [deg] -> Az/El [deg]."""
    t = np.radians(np.asarray(theta_deg, dtype=float))
    p = np.radians(np.asarray(phi_deg, dtype=float))
    return uvw_to_azel(np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t), conv)


def clean(x: float, nd: int = 9) -> float:
    """Remove floating-point noise (30.000000000000004 -> 30.0, -0.0 -> 0.0)."""
    return round(float(x), nd) + 0.0
