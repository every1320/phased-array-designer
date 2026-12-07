"""Design analysis: metrics, scan performance and sweeps."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .config import DesignInput, wavelength_mm
from .element import PatchElement, element_directivity_dbi
from .lattice import grating_free_scan_deg, grating_lobe_positions
from .model import ArrayModel, cut_metrics
from .patch import PatchDesign
from .steering import uvw_to_azel
from .taper import is_monotonic_from_center, taper_efficiency

# Metric names and units (shared by GUI, CLI and export)
METRIC_LABELS: dict[str, tuple[str, str]] = {
    "steer_az_deg": ("Steering Azimuth Az0", "°"),
    "steer_el_deg": ("Steering Elevation El0", "°"),
    "steer_theta_deg": ("Steering θ0 (from broadside)", "°"),
    "steer_phi_deg": ("Steering φ0", "°"),
    "directivity_dbi": ("Directivity D (steering direction)", "dBi"),
    "directivity_peak_dbi": ("Directivity D (beam peak)", "dBi"),
    "realized_gain_dbi": ("Realized gain (efficiency and losses)", "dBi"),
    "directivity_broadside_dbi": ("Directivity D (broadside)", "dBi"),
    "scan_loss_db": ("Scan loss", "dB"),
    "hpbw_scan_deg": ("HPBW (scan plane)", "°"),
    "hpbw_cross_deg": ("HPBW (orthogonal plane)", "°"),
    "fnbw_scan_deg": ("FNBW (scan plane)", "°"),
    "fnbw_cross_deg": ("FNBW (orthogonal plane)", "°"),
    "psl_scan_db": ("PSL (scan plane)", "dB"),
    "psl_cross_db": ("PSL (orthogonal plane)", "dB"),
    "psl_2d_db": ("PSL (full 2-D)", "dB"),
    "psl_scan_deg": ("Peak sidelobe angle (scan plane)", "°"),
    "pointing_error_deg": ("Pointing error (scan plane)", "°"),
    "beam_az_deg": ("Beam peak Az", "°"),
    "beam_el_deg": ("Beam peak El", "°"),
    "pointing_error_az_deg": ("Pointing error Az", "°"),
    "pointing_error_el_deg": ("Pointing error El", "°"),
    "hpbw_az_deg": ("HPBW (Azimuth cut, El0 fixed)", "°"),
    "hpbw_el_deg": ("HPBW (Elevation cut, Az0 fixed)", "°"),
    "psl_az_db": ("PSL (Azimuth cut)", "dB"),
    "psl_el_db": ("PSL (Elevation cut)", "dB"),
    "taper_eff_db": ("Taper efficiency", "dB"),
    "element_directivity_dbi": ("Element directivity", "dBi"),
    "n_elements": ("Number of elements", ""),
    "aperture_x_mm": ("Aperture x", "mm"),
    "aperture_y_mm": ("Aperture y", "mm"),
    "dx_mm": ("Spacing dx", "mm"),
    "dy_mm": ("Spacing dy", "mm"),
    "dx_lambda": ("dx / λ", ""),
    "dy_lambda": ("dy / λ", ""),
    "scan_free_cone_deg": ("Grating-lobe-free scan limit (all azimuths)", "°"),
    "scan_free_plane_deg": ("Grating-lobe-free scan limit (φ0 plane)", "°"),
    "scan_free_cone_fhigh_deg": ("Grating-lobe-free scan limit (band upper edge, all azimuths)", "°"),
    "grating_lobes": ("Grating lobes in visible space", ""),
    "grating_max_db": ("Peak grating-lobe level (relative to main beam)", "dB"),
}


@dataclass
class Result:
    inp: DesignInput
    f_ghz: float
    dx_mm: float
    dy_mm: float
    dx_auto: bool
    dy_auto: bool
    metrics: dict
    cut_scan: tuple[np.ndarray, np.ndarray]     # (angle, dB relative to the main lobe)
    cut_cross: tuple[np.ndarray, np.ndarray]
    uv: tuple[np.ndarray, np.ndarray] | None    # (axis, 2-D dB)
    beam_uv: tuple[float, float]
    mainlobe: tuple[np.ndarray, np.ndarray] | None
    excitation: dict
    grating: list[dict]
    patch: PatchDesign | None
    element_desc: str
    integration: str
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    cut_az: tuple[np.ndarray, np.ndarray] | None = None   # Azimuth cut (El0 fixed), dB
    cut_el: tuple[np.ndarray, np.ndarray] | None = None   # Elevation cut (Az0 fixed), dB


def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(x)


def excitation_table(m: ArrayModel) -> dict:
    W = m.weight_matrix()                         # (nx, ny)
    lat = m.lat
    ix, iy = np.meshgrid(np.arange(lat.nx), np.arange(lat.ny), indexing="xy")
    x, y = lat.positions()
    w = W.T.ravel()                               # index iy*nx + ix
    amp = np.abs(w)
    amp = amp / amp.max()
    with np.errstate(divide="ignore"):
        amp_db = np.round(20 * np.log10(amp), 9) + 0.0      # remove floating-point noise
    ph = np.mod(np.round(np.degrees(np.angle(w)), 9), 360.0)
    ph = np.where(np.isclose(ph, 360.0), 0.0, ph)
    return {"ix": ix.ravel() + 1, "iy": iy.ravel() + 1, "x_mm": x * 1e3, "y_mm": y * 1e3,
            "amp": amp, "amp_db": amp_db, "phase_deg": ph}


def run_design(inp: DesignInput, f_ghz: float | None = None, quick: bool = False,
               model: ArrayModel | None = None) -> Result:
    """Full design analysis. quick=True skips the 2-D map and the broadside reference (for sweeps)."""
    t0 = time.time()
    m = model or ArrayModel(inp)
    f = f_ghz or inp.f0_ghz
    lam = wavelength_mm(f)
    warns: list[str] = []
    met: dict = {}

    # Directivity
    prad, res = m.radiated_power(f)
    integ = "exact (autocorrelation + Fourier-Bessel integrals)" if res == 0 else f"numeric integration (resolution {res:.3f}°)"
    D = m.directivity_dbi(prad=prad, f_ghz=f)
    met["directivity_dbi"] = D
    met["realized_gain_dbi"] = D + 10 * math.log10(inp.efficiency_pct / 100.0) - inp.feed_loss_db
    if not quick:
        Wb = np.outer(m.ax, m.ay).astype(complex)
        pb, _ = m.radiated_power(f, Wb)
        Db = m.directivity_dbi(0.0, 0.0, f, Wb, prad=pb)
        met["directivity_broadside_dbi"] = Db
        met["scan_loss_db"] = D - Db
    else:
        met["directivity_broadside_dbi"] = None
        met["scan_loss_db"] = None

    # Pattern cuts
    step = m.cut_step_deg(f) * (2.0 if quick else 1.0)
    a1, p1 = m.cut_scan_plane(f, step_deg=step)
    a2, p2 = m.cut_cross(f, step_deg=step)
    c1 = cut_metrics(a1, p1, inp.theta0_deg)
    c2 = cut_metrics(a2, p2, 0.0)
    met["hpbw_scan_deg"] = c1.hpbw_deg
    met["hpbw_cross_deg"] = c2.hpbw_deg
    met["fnbw_scan_deg"] = c1.fnbw_deg
    met["fnbw_cross_deg"] = c2.fnbw_deg
    met["psl_scan_db"] = c1.psl_db
    met["psl_cross_db"] = c2.psl_db
    met["psl_scan_deg"] = c1.psl_deg
    met["pointing_error_deg"] = c1.peak_deg - inp.theta0_deg
    cut_scan = (a1, _db(p1 / c1.peak_lin))
    cut_cross = (a2, _db(p2 / c2.peak_lin))

    # Azimuth / Elevation cuts
    a3, p3 = m.cut_azimuth(f, step_deg=step)
    a4, p4 = m.cut_elevation(f, step_deg=step)
    c3 = cut_metrics(a3, p3, inp.az0_deg)
    c4 = cut_metrics(a4, p4, inp.el0_deg)
    met["steer_az_deg"] = inp.az0_deg
    met["steer_el_deg"] = inp.el0_deg
    met["steer_theta_deg"] = inp.theta0_deg
    met["steer_phi_deg"] = inp.phi0_deg
    met["hpbw_az_deg"] = c3.hpbw_deg
    met["hpbw_el_deg"] = c4.hpbw_deg
    met["psl_az_db"] = c3.psl_db
    met["psl_el_db"] = c4.psl_db
    cut_az = (a3, _db(p3 / c3.peak_lin))
    cut_el = (a4, _db(p4 / c4.peak_lin))

    # Beam peak (u, v) and 2-D PSL
    u0, v0 = m.uv(inp.theta0_deg, inp.phi0_deg)
    up, vp, pk = m.find_peak_uv(u0, v0, f)
    met["directivity_peak_dbi"] = 10 * math.log10(4 * math.pi * pk / prad) if pk > 0 else None
    wp = math.sqrt(max(0.0, 1.0 - up * up - vp * vp))
    baz, bel = uvw_to_azel(up, vp, wp, inp.azel_conv)
    met["beam_az_deg"] = float(baz)
    met["beam_el_deg"] = float(bel)
    met["pointing_error_az_deg"] = float(baz) - inp.az0_deg
    met["pointing_error_el_deg"] = float(bel) - inp.el0_deg
    uvmap = None
    ml = None
    if not quick:
        g, P = m.uv_map(f)
        al, rb = m.mainlobe_rays(up, vp, f)
        U, V = np.meshgrid(g, g, indexing="xy")
        inml = m.in_mainlobe(U, V, up, vp, al, rb)
        side = np.where(np.isfinite(P) & ~inml, P, -np.inf)
        met["psl_2d_db"] = float(_db(np.max(side) / pk)) if np.isfinite(side).any() and np.max(side) > 0 else None
        uvmap = (g, _db(P / pk))
        ml = (al, rb)
    else:
        met["psl_2d_db"] = None

    # Grating lobes
    gl = []
    for gu, gv in grating_lobe_positions(m.lat, f, up, vp):
        try:
            qu, qv, qp = m.find_peak_uv(gu, gv, f, half=0.02, n=21)
        except Exception:  # noqa: BLE001
            qu, qv, qp = gu, gv, float(m.power_uv(np.array([gu]), np.array([gv]), f)[0])
        if not np.isfinite(qp) or qp <= 0:
            continue
        th = math.degrees(math.asin(min(1.0, math.hypot(qu, qv))))
        ph = math.degrees(math.atan2(qv, qu))
        gl.append({"theta_deg": th, "phi_deg": ph, "level_db": float(_db(qp / pk))})
    met["grating_lobes"] = len(gl)
    met["grating_max_db"] = max((x["level_db"] for x in gl), default=None)

    # Geometry and grating-lobe limits
    lx, ly = m.aperture_mm()
    met["n_elements"] = inp.nx * inp.ny
    met["aperture_x_mm"] = lx
    met["aperture_y_mm"] = ly
    met["dx_mm"] = m.dx_mm
    met["dy_mm"] = m.dy_mm
    met["dx_lambda"] = m.dx_mm / lam
    met["dy_lambda"] = m.dy_mm / lam
    met["scan_free_cone_deg"] = grating_free_scan_deg(m.lat, f)
    met["scan_free_plane_deg"] = grating_free_scan_deg(m.lat, f, inp.phi0_deg)
    met["scan_free_cone_fhigh_deg"] = grating_free_scan_deg(m.lat, inp.f_high_ghz)
    met["taper_eff_db"] = 10 * math.log10(taper_efficiency(np.outer(m.ax, m.ay)))
    met["element_directivity_dbi"] = element_directivity_dbi(m.element, f)

    # Warnings
    if met["scan_free_cone_fhigh_deg"] + 1e-9 < inp.scan_max_deg:
        warns.append(
            f"The element spacing is too large: at the band upper edge {inp.f_high_ghz:g} GHz the grating-lobe-free scan limit is "
            f"{met['scan_free_cone_fhigh_deg']:.1f}°, below the {inp.scan_max_deg:g}° target")
    if inp.theta0_deg > inp.scan_max_deg + 1e-9:
        if inp.steer_mode == "az_el":
            warns.append(f"The steering direction (Az {inp.az0_deg:g}°, El {inp.el0_deg:g}°) is θ0 = "
                         f"{inp.theta0_deg:.2f}° from broadside, beyond the max scan angle {inp.scan_max_deg:g}°")
        else:
            warns.append(f"Steering angle θ0 {inp.theta0_deg:g}° is beyond the max scan angle {inp.scan_max_deg:g}°")
    if gl:
        worst = max(gl, key=lambda x: x["level_db"])
        warns.append(f"{len(gl)} grating lobe(s) in visible space (peak {worst['level_db']:.1f} dB, "
                     f"θ {worst['theta_deg']:.1f}°, φ {worst['phi_deg']:.1f}°)")
    if c1.psl_db is not None and c1.psl_db > 0:
        warns.append("A lobe larger than the main beam exists in the scan plane (grating lobe or element-pattern effect)")
    for nm, c in (("Scan plane", c1), ("Orthogonal plane", c2), ("Azimuth cut", c3), ("Elevation cut", c4)):
        if (math.isfinite(c.psl_db) and c.psl_db > -10.0 and math.isfinite(c.psl_deg)
                and abs(c.psl_deg) >= 75.0 and not gl):
            warns.append(f"{nm}: endfire sidelobe ({c.psl_deg:+.0f}°) at {c.psl_db:.1f} dB. This is the tail of a grating lobe just "
                         f"outside visible space; reduce the element spacing or the scan angle")
    for ax_name, kind, a in (("x", inp.taper_x, m.ax), ("y", inp.taper_y, m.ay)):
        if kind == "chebyshev" and a.size > 2 and not is_monotonic_from_center(a):
            warns.append(f"{ax_name} axis: the Chebyshev taper's edge amplitude exceeds the inner ones. "
                         f"For many elements a Taylor taper is recommended")
    for nm, dl, n in (("dx", met["dx_lambda"], inp.nx), ("dy", met["dy_lambda"], inp.ny)):
        if n > 1 and dl < 0.3:
            warns.append(f"{nm} = {dl:.2f}λ: the spacing is small, so mutual coupling grows and the array-factor model may lose accuracy")
    if inp.lattice == "tri" and inp.effective_lattice() == "rect":
        warns.append("Linear (1-D) array computed with a rectangular lattice")
    if res and res > m.auto_res_deg(f) + 1e-9:
        warns.append(f"Large array: directivity integration resolution limited to {res:.3f}° (possible error)")
    patch = None
    if isinstance(m.element, PatchElement):
        patch = m.element.design
        warns.extend(patch.notes)
        along_x = (patch.L_mm, patch.W_mm) if inp.patch_eplane == "x" else (patch.W_mm, patch.L_mm)
        if (inp.nx > 1 and along_x[0] >= m.dx_mm) or (inp.ny > 1 and along_x[1] >= m.dy_mm):
            warns.append(f"The patch (x {along_x[0]:.3f} × y {along_x[1]:.3f} mm) is larger than the element spacing "
                         f"(dx {m.dx_mm:.3f}, dy {m.dy_mm:.3f} mm) and cannot be placed")
    if f != inp.f0_ghz:
        warns.append(f"Analysis frequency {f:g} GHz (phases set at f0 = {inp.f0_ghz:g} GHz, so beam squint is included)")

    return Result(
        inp=inp, f_ghz=f, dx_mm=m.dx_mm, dy_mm=m.dy_mm, dx_auto=m.dx_auto, dy_auto=m.dy_auto,
        metrics=met, cut_scan=cut_scan, cut_cross=cut_cross, uv=uvmap, beam_uv=(up, vp),
        mainlobe=ml, excitation=excitation_table(m), grating=gl, patch=patch,
        element_desc=m.element.describe(), integration=integ, warnings=warns,
        elapsed_s=time.time() - t0, cut_az=cut_az, cut_el=cut_el,
    )


# ----------------------------------------------------------------------
SWEEP_PARAMS = {
    "az0": "Azimuth Az0 [°] (El0 fixed)",
    "el0": "Elevation El0 [°] (Az0 fixed)",
    "theta0": "Steering angle θ0 [°] (φ0 plane)",
    "freq": "Analysis frequency [GHz] (phases fixed at f0)",
    "nx": "Nx",
    "ny": "Ny",
}

SWEEP_KEYS = ["directivity_dbi", "directivity_peak_dbi", "realized_gain_dbi", "hpbw_scan_deg", "hpbw_cross_deg",
              "psl_scan_db", "psl_cross_db", "pointing_error_deg", "hpbw_az_deg", "hpbw_el_deg", "psl_az_db",
              "psl_el_db", "pointing_error_az_deg", "pointing_error_el_deg", "steer_theta_deg",
              "grating_lobes", "grating_max_db"]


def sweep(inp: DesignInput, param: str, values, progress=None) -> list[dict]:
    """Compute the key metrics while varying one parameter."""
    if param not in SWEEP_PARAMS:
        raise ValueError(f"Sweep parameter must be one of {list(SWEEP_PARAMS)}")
    rows = []
    base_model = ArrayModel(inp) if param == "freq" else None
    vals = list(values)
    for i, v in enumerate(vals):
        if param == "freq":
            r = run_design(inp, f_ghz=float(v), quick=True, model=base_model)
        elif param == "theta0":
            r = run_design(inp.replace(theta0_deg=float(v)), quick=True)
        elif param in ("az0", "el0"):
            r = run_design(inp.replace(**{f"{param}_deg": float(v)}), quick=True)
        else:
            r = run_design(inp.replace(**{param: int(v)}), quick=True)
        row = {"value": float(v)}
        row.update({k: r.metrics.get(k) for k in SWEEP_KEYS})
        rows.append(row)
        if progress:
            progress((i + 1) / len(vals))
    return rows


def default_scan_axis(inp: DesignInput) -> str:
    """Default scan axis for the input mode: az0 for Az/El input, theta0 for θ/φ input."""
    return "az0" if inp.steer_mode == "az_el" else "theta0"


def scan_curve(inp: DesignInput, angles=None, progress=None, axis: str | None = None) -> list[dict]:
    """Directivity, beamwidth and PSL versus steering angle, plus scan loss (directivity change from broadside).

    axis = theta0 (scan θ0 in the φ0 plane), az0 (scan Az with El0 fixed), el0 (scan El with Az0 fixed). Default follows the input mode.
    """
    axis = axis or default_scan_axis(inp)
    if axis not in ("theta0", "az0", "el0"):
        raise ValueError("Scan axis must be one of theta0, az0, el0")
    if angles is None:
        top = max(5.0, inp.scan_max_deg)
        angles = np.round(np.arange(0.0, top + 1e-9, 5.0), 6)
        if angles[-1] < top - 1e-9:
            angles = np.append(angles, top)
    rows = sweep(inp, axis, angles, progress)
    if axis == "theta0":
        ref = inp.replace(theta0_deg=0.0)
    else:
        ref = inp.replace(az0_deg=0.0, el0_deg=0.0)
    d0 = run_design(ref, quick=True).metrics["directivity_dbi"]
    for r in rows:
        r["scan_loss_db"] = r["directivity_dbi"] - d0
    return rows
