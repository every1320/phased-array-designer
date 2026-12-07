"""Inverse design: choose element counts, tapers and spacing from target specs."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import DesignInput
from .model import ArrayModel, cut_metrics

MAX_N = 128


@dataclass
class SynthResult:
    design: DesignInput
    achieved: dict
    log: list[str] = field(default_factory=list)
    ok: bool = True


def choose_taper(n: int, sll_db: float | None) -> tuple[str, float, int]:
    """Taper for a sidelobe target (Chebyshev for few elements, Taylor for many)."""
    if n < 2 or sll_db is None or sll_db <= 13.3:
        return "uniform", 25.0, 4
    if n < 8:
        return "chebyshev", float(sll_db), 4
    nbar = 4 if sll_db <= 30 else (6 if sll_db <= 40 else 8)
    nbar = min(nbar, max(2, n // 2))
    return "taylor", float(sll_db), nbar


def _axis_inp(base: DesignInput, axis: str, n: int, sll_design: float | None) -> DesignInput:
    kind, s, nb = choose_taper(n, sll_design)
    if axis == "x":
        return base.replace(nx=n, taper_x=kind, sll_x_db=s, nbar_x=nb)
    return base.replace(ny=n, taper_y=kind, sll_y_db=s, nbar_y=nb)


def _axis_cut(inp: DesignInput, axis: str):
    """Metrics of the broadside principal-plane cuts (x axis: φ = 0 plane, y axis: φ = 90 plane)."""
    probe = inp.replace(theta0_deg=0.0, phi0_deg=0.0 if axis == "x" else 90.0)
    m = ArrayModel(probe)
    a, p = m.cut_scan_plane()
    return cut_metrics(a, p, 0.0)


def _min_n_for_hpbw(base, axis, target_deg, sll_design, log):
    """Smallest element count with HPBW ≤ target (binary search)."""
    lo, hi = 1, MAX_N
    hp_hi = _axis_cut(_axis_inp(base, axis, hi, sll_design), axis).hpbw_deg
    if not (hp_hi <= target_deg):
        log.append(f"{axis} axis: even {MAX_N} elements give HPBW {hp_hi:.2f}°, which misses the {target_deg:g}° target")
        return MAX_N, False
    while hi - lo > 1:
        mid = (lo + hi) // 2
        hp = _axis_cut(_axis_inp(base, axis, mid, sll_design), axis).hpbw_deg
        if hp <= target_deg:
            hi = mid
        else:
            lo = mid
    return hi, True


def _gain(inp: DesignInput, realized: bool) -> float:
    m = ArrayModel(inp.replace(theta0_deg=0.0))
    prad, _ = m.radiated_power()
    d = m.directivity_dbi(0.0, 0.0, prad=prad)
    if realized:
        d += 10 * math.log10(inp.efficiency_pct / 100.0) - inp.feed_loss_db
    return d


def synthesize(base: DesignInput, gain_dbi: float | None = None, hpbw_x_deg: float | None = None,
               hpbw_y_deg: float | None = None, sll_db: float | None = None,
               realized: bool = True) -> SynthResult:
    """Targets: gain (broadside), per-axis HPBW (broadside, at most), PSL (at most, positive dB).

    Spacing, element model, lattice, band, scan angle and efficiency come from base (spacing is automatic if unset).
    """
    if gain_dbi is None and hpbw_x_deg is None and hpbw_y_deg is None:
        raise ValueError("At least one gain or beamwidth target is required")
    log: list[str] = []
    ok = True
    base = base.replace(theta0_deg=0.0, phi0_deg=0.0)
    sll_design = {"x": sll_db, "y": sll_db}

    def solve_axes(nx0, ny0):
        nonlocal ok
        nx, ny = nx0, ny0
        cur = _axis_inp(_axis_inp(base, "x", nx, sll_design["x"]), "y", ny, sll_design["y"])
        if hpbw_x_deg is not None:
            nx, good = _min_n_for_hpbw(cur, "x", hpbw_x_deg, sll_design["x"], log)
            ok &= good
        if hpbw_y_deg is not None:
            cur = _axis_inp(cur, "x", nx, sll_design["x"])
            ny, good = _min_n_for_hpbw(cur, "y", hpbw_y_deg, sll_design["y"], log)
            ok &= good
        return nx, ny

    nx, ny = solve_axes(1 if hpbw_x_deg is None else 2, 1 if hpbw_y_deg is None else 2)
    if hpbw_x_deg is None and hpbw_y_deg is None:
        # Gain only: start from a square array using the aperture approximation
        dx, dy = base.dx_mm, base.dy_mm
        from .config import resolve_spacing, wavelength_mm
        dx, dy, _, _ = resolve_spacing(base.replace(nx=2, ny=2))
        lam = wavelength_mm(base.f0_ghz)
        ntot = 10 ** (gain_dbi / 10) / (4 * math.pi * dx * dy / lam ** 2)
        nx = ny = max(2, int(math.floor(math.sqrt(ntot))))
    elif hpbw_x_deg is None:
        nx = 1
    elif hpbw_y_deg is None:
        ny = 1
    log.append(f"Initial array from the beamwidth targets: {nx} × {ny}")

    def make(nx_, ny_):
        return _axis_inp(_axis_inp(base, "x", nx_, sll_design["x"]), "y", ny_, sll_design["y"])

    # Check the sidelobe target: if missed, raise the design SLL in 1 dB steps (up to +6 dB)
    if sll_db is not None:
        for ax in ("x", "y"):
            n_ax = nx if ax == "x" else ny
            if n_ax < 2:
                continue
            for extra in range(0, 7):
                sll_design[ax] = sll_db + extra
                psl = _axis_cut(make(nx, ny), ax).psl_db
                if psl <= -sll_db + 1e-6:
                    if extra:
                        log.append(f"{ax} axis: raised the design SLL to {sll_db + extra:g} dB to meet the PSL target")
                    break
            else:
                ok = False
                log.append(f"{ax} axis: even with a higher design SLL, PSL is {psl:.2f} dB, short of the -{sll_db:g} dB target")
        nx, ny = solve_axes(nx, ny) if (hpbw_x_deg or hpbw_y_deg) else (nx, ny)

    # Gain target
    if gain_dbi is not None:
        for _ in range(40):
            gcur = _gain(make(nx, ny), realized)
            if gcur >= gain_dbi:
                break
            r = 10 ** ((gain_dbi - gcur) / 10)
            f = math.sqrt(r) if (nx > 1 and ny > 1) else r
            nx2 = nx if nx == 1 else min(MAX_N, max(nx + 1, int(math.ceil(nx * f))))
            ny2 = ny if ny == 1 else min(MAX_N, max(ny + 1, int(math.ceil(ny * f))))
            if (nx2, ny2) == (nx, ny):
                ok = False
                log.append("Reached the element-count limit without meeting the gain target")
                break
            nx, ny = nx2, ny2
        # Trim: shrink one axis at a time while every target is still met
        changed = True
        while changed:
            changed = False
            for ax in ("x", "y"):
                n_ax = nx if ax == "x" else ny
                if n_ax <= 2:
                    continue
                cand = (nx - 1, ny) if ax == "x" else (nx, ny - 1)
                trial = make(*cand)
                if _gain(trial, realized) < gain_dbi:
                    continue
                if ax == "x" and hpbw_x_deg is not None and not (_axis_cut(trial, "x").hpbw_deg <= hpbw_x_deg):
                    continue
                if ax == "y" and hpbw_y_deg is not None and not (_axis_cut(trial, "y").hpbw_deg <= hpbw_y_deg):
                    continue
                if sll_db is not None and _axis_cut(trial, ax).psl_db > -sll_db + 1e-6:
                    continue
                nx, ny = cand
                changed = True
        log.append(f"Array after applying the gain target: {nx} × {ny}")

    design = make(nx, ny)
    m = ArrayModel(design)
    prad, _ = m.radiated_power()
    D = m.directivity_dbi(prad=prad)
    G = D + 10 * math.log10(design.efficiency_pct / 100.0) - design.feed_loss_db
    cx = _axis_cut(design, "x") if nx > 1 else None
    cy = _axis_cut(design, "y") if ny > 1 else None
    ach = {
        "nx": nx, "ny": ny, "n_elements": nx * ny, "dx_mm": m.dx_mm, "dy_mm": m.dy_mm,
        "directivity_dbi": D, "realized_gain_dbi": G,
        "hpbw_x_deg": None if cx is None else cx.hpbw_deg,
        "hpbw_y_deg": None if cy is None else cy.hpbw_deg,
        "psl_x_db": None if cx is None else cx.psl_db,
        "psl_y_db": None if cy is None else cy.psl_db,
        "taper_x": f"{design.taper_x}" + ("" if design.taper_x == "uniform" else f" {design.sll_x_db:g} dB"),
        "taper_y": f"{design.taper_y}" + ("" if design.taper_y == "uniform" else f" {design.sll_y_db:g} dB"),
    }
    # Check against the targets
    if gain_dbi is not None and (G if realized else D) < gain_dbi - 1e-9:
        ok = False
    if hpbw_x_deg is not None and not (ach["hpbw_x_deg"] is not None and ach["hpbw_x_deg"] <= hpbw_x_deg):
        ok = False
    if hpbw_y_deg is not None and not (ach["hpbw_y_deg"] is not None and ach["hpbw_y_deg"] <= hpbw_y_deg):
        ok = False
    if sll_db is not None:
        for key in ("psl_x_db", "psl_y_db"):
            if ach[key] is not None and ach[key] > -sll_db + 1e-6:
                ok = False
    return SynthResult(design=design, achieved=ach, log=log, ok=ok)
