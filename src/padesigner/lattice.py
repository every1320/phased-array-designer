"""Array lattice geometry, reciprocal lattice and grating-lobe checks.

Coordinates: array in the x-y plane, boresight +z. Direction cosines u = sinθ cosφ, v = sinθ sinφ.
Element (m, n) position: x = x_m + off_n, y = y_n  (m: column 0..Nx-1, n: row 0..Ny-1)
The triangular lattice shifts odd rows by dx/2; the array is centered on the origin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import C0


@dataclass(frozen=True)
class Lattice:
    nx: int
    ny: int
    dx_m: float
    dy_m: float
    kind: str = "rect"   # "rect" | "tri"

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.nx) - (self.nx - 1) / 2.0) * self.dx_m

    @property
    def y(self) -> np.ndarray:
        return (np.arange(self.ny) - (self.ny - 1) / 2.0) * self.dy_m

    @property
    def off(self) -> np.ndarray:
        """Per-row x offset (centered)."""
        if self.kind != "tri" or self.ny < 2:
            return np.zeros(self.ny)
        o = (np.arange(self.ny) % 2) * self.dx_m / 2.0
        return o - o.mean()

    @property
    def n_elements(self) -> int:
        return self.nx * self.ny

    def positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Element positions (x, y) [m], index = iy * nx + ix."""
        X = self.x[None, :] + self.off[:, None]
        Y = np.broadcast_to(self.y[:, None], X.shape)
        return X.ravel().copy(), Y.ravel().copy()

    def reciprocal_vectors(self) -> list[np.ndarray]:
        """Reciprocal-lattice basis along the periodic directions [1/m] (a_i · b_j = δ_ij)."""
        vecs = []
        if self.ny == 1:
            return [np.array([1.0 / self.dx_m, 0.0])]
        if self.nx == 1:
            return [np.array([0.0, 1.0 / self.dy_m])]
        if self.kind == "tri":
            vecs.append(np.array([1.0 / self.dx_m, -1.0 / (2.0 * self.dy_m)]))
            vecs.append(np.array([0.0, 1.0 / self.dy_m]))
        else:
            vecs.append(np.array([1.0 / self.dx_m, 0.0]))
            vecs.append(np.array([0.0, 1.0 / self.dy_m]))
        return vecs

    def grating_vectors(self, f_ghz: float, order: int = 4) -> np.ndarray:
        """Nonzero reciprocal-lattice vectors g in direction-cosine units (= λ·b), shape (K x 2)."""
        lam = C0 / (f_ghz * 1e9)
        b = self.reciprocal_vectors()
        out = []
        rng = range(-order, order + 1)
        if len(b) == 1:
            for i in rng:
                if i:
                    out.append(lam * i * b[0])
        else:
            for i in rng:
                for j in rng:
                    if i or j:
                        out.append(lam * (i * b[0] + j * b[1]))
        return np.array(out)


def grating_free_scan_deg(lat: Lattice, f_ghz: float, phi_deg: float | None = None) -> float:
    """Largest scan angle [deg] with no grating lobe in visible space.

    phi_deg=None : all azimuths (cone) → sinθ_max = min|g| - 1
    phi_deg given : limit when scanning only in that plane (exact)
    """
    g = lat.grating_vectors(f_ghz)
    if phi_deg is None:
        s = float(np.min(np.hypot(g[:, 0], g[:, 1]))) - 1.0
    else:
        e = np.array([math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))])
        s = math.inf
        for gv in g:
            c = float(e @ gv)
            g2 = float(gv @ gv)
            if g2 <= 1.0:          # grating lobe already at broadside
                s = 0.0
                break
            disc = c * c - (g2 - 1.0)
            if disc < 0:
                continue
            r1 = c - math.sqrt(disc)
            if r1 >= 0:
                s = min(s, r1)
    if s >= 1.0:
        return 90.0
    if s <= 0.0:
        return 0.0
    return math.degrees(math.asin(s))


def grating_lobe_positions(lat: Lattice, f_ghz: float, u0: float, v0: float) -> np.ndarray:
    """Grating-lobe positions in visible space (u²+v² < 1) for a main beam at (u0, v0), shape (K x 2)."""
    g = lat.grating_vectors(f_ghz)
    p = np.array([u0, v0])[None, :] - g
    vis = np.hypot(p[:, 0], p[:, 1]) < 1.0
    return p[vis]
