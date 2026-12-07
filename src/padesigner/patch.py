"""Quick design of a rectangular microstrip patch (transmission-line model).

References: C. A. Balanis, Antenna Theory, Ch. 14 (transmission-line model, slot conductance, inset feed)
      D. R. Jackson & N. G. Alexopoulos, IEEE TAP 1991 (bandwidth approximation)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.integrate import quad
from scipy.special import j0

from .config import C0


@dataclass
class PatchDesign:
    f_ghz: float
    er: float
    h_mm: float
    W_mm: float
    L_mm: float
    Le_mm: float
    dL_mm: float
    eeff: float
    lambda0_mm: float
    h_over_lambda0: float
    G1_S: float
    G12_S: float
    rin_edge_ohm: float
    inset_mm: float | None          # 50 Ω inset depth (from the edge)
    bw_pct: float | None            # VSWR ≤ 2 bandwidth (approximation)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _slot_integrand(theta: float, a: float) -> float:
    c = math.cos(theta)
    s = math.sin(theta)
    # sin(a cosθ)/cosθ = a · sinc(a cosθ / π)  (stable as cosθ → 0)
    t = a * float(np.sinc(a * c / math.pi))
    return t * t * s ** 3


def slot_conductances(W_m: float, L_m: float, f_ghz: float) -> tuple[float, float]:
    """Radiating-slot self conductance G1 and mutual conductance G12 [S] (Balanis Ch. 14)."""
    k0 = 2 * math.pi * f_ghz * 1e9 / C0
    a = k0 * W_m / 2.0
    i1, _ = quad(_slot_integrand, 0.0, math.pi, args=(a,), limit=200)
    i12, _ = quad(lambda t: _slot_integrand(t, a) * float(j0(k0 * L_m * math.sin(t))),
                  0.0, math.pi, limit=200)
    k = 1.0 / (120.0 * math.pi ** 2)
    return i1 * k, i12 * k


def design_patch(f_ghz: float, er: float, h_mm: float, z0_ohm: float = 50.0) -> PatchDesign:
    c = C0
    f = f_ghz * 1e9
    h = h_mm * 1e-3
    W = c / (2 * f) * math.sqrt(2.0 / (er + 1.0))
    eeff = (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h / W) ** -0.5
    dL = 0.412 * h * (eeff + 0.3) * (W / h + 0.264) / ((eeff - 0.258) * (W / h + 0.8))
    L = c / (2 * f * math.sqrt(eeff)) - 2 * dL
    lam0 = c / f
    notes: list[str] = []
    if L <= 0:
        raise ValueError("Computed patch length is zero or negative. The substrate is too thick.")
    G1, G12 = slot_conductances(W, L, f_ghz)
    rin = 1.0 / (2.0 * (G1 + G12))
    inset = None
    if rin >= z0_ohm:
        inset = L / math.pi * math.acos(math.sqrt(z0_ohm / rin))
    else:
        notes.append(f"Edge input resistance ({rin:.1f} Ω) is below {z0_ohm:g} Ω, so an inset feed cannot match it")
    bw = None
    if er > 1.0:
        bw = 3.77 * (er - 1) / er ** 2 * (W / L) * (h / lam0) * 100.0
    hl = h / lam0
    if not (0.003 <= hl <= 0.05):
        notes.append(f"h/λ0 = {hl:.4f} is outside the usual range of the transmission-line model (0.003–0.05); verify with EM simulation")
    if not (2.2 <= er <= 12.0):
        notes.append(f"εr = {er:g} is outside the usual range (2.2–12); the approximation error may be larger")
    return PatchDesign(
        f_ghz=f_ghz, er=er, h_mm=h_mm, W_mm=W * 1e3, L_mm=L * 1e3, Le_mm=(L + 2 * dL) * 1e3,
        dL_mm=dL * 1e3, eeff=eeff, lambda0_mm=lam0 * 1e3, h_over_lambda0=hl,
        G1_S=G1, G12_S=G12, rin_edge_ohm=rin,
        inset_mm=None if inset is None else inset * 1e3, bw_pct=bw, notes=notes,
    )
