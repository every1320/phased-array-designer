"""Validation checks against closed-form theory and independent computations. Shared by the CLI, GUI and pytest."""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .config import C0, DesignInput, wavelength_mm
from .element import CosQ, element_directivity_dbi
from .lattice import Lattice, grating_free_scan_deg, grating_lobe_positions
from .model import ArrayModel, cut_metrics
from .patch import design_patch, slot_conductances

LAM27 = wavelength_mm(27.0)


def _row(name, value, ref, tol, unit="", rel=False, desc=""):
    err = abs(value - ref) / abs(ref) if rel else abs(value - ref)
    return {"name": name, "value": float(value), "reference": float(ref), "error": float(err),
            "tolerance": tol, "relative": rel, "unit": unit, "passed": bool(err <= tol), "desc": desc}


def _pairwise_iso_directivity(m: ArrayModel) -> float:
    x, y = m.lat.positions()
    W = m.weight_matrix().T.ravel()
    k = m.k(m.inp.f0_ghz)
    R = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    den = float(np.real(W @ np.sinc(k * R / math.pi) @ W.conj()))
    u0, v0 = m.uv(m.inp.theta0_deg, m.inp.phi0_deg)
    num = abs(np.sum(W * np.exp(1j * k * (x * u0 + y * v0)))) ** 2
    return 10 * math.log10(num / den)


def check_ula_directivity():
    out = []
    for dl in (0.5, 0.7):
        n = 8
        kd = 2 * math.pi * dl
        mm = np.arange(1, n)
        ref = 10 * math.log10(n ** 2 / (n + 2 * np.sum((n - mm) * np.sin(mm * kd) / (mm * kd))))
        m = ArrayModel(DesignInput(nx=n, ny=1, dx_mm=dl * LAM27, element="isotropic"))
        out.append(_row(f"Isotropic 8-element linear array directivity, d={dl}λ (exact)", m.directivity_dbi(), ref, 1e-6, "dBi",
                        desc="closed form N²/(N + 2Σ(N-m)sin(mkd)/(mkd))"))
        p, _ = m.radiated_power(method="numeric", res_deg=0.25)
        out.append(_row(f"Isotropic 8-element linear array directivity, d={dl}λ (numeric)", m.directivity_dbi(prad=p), ref, 0.005,
                        "dBi", desc="independent check by midpoint-rule integration"))
    return out


def check_planar_directivity():
    out = []
    cases = [
        ("8×8 Taylor 30 dB, 0.6λ, (30°, 20°)",
         DesignInput(nx=8, ny=8, dx_mm=0.6 * LAM27, dy_mm=0.6 * LAM27, theta0_deg=30, phi0_deg=20,
                     taper_x="taylor", sll_x_db=30, element="isotropic")),
        ("6×7 triangular lattice, (45°, 60°)",
         DesignInput(nx=6, ny=7, lattice="tri", theta0_deg=45, phi0_deg=60, scan_max_deg=45, element="isotropic")),
    ]
    for name, inp in cases:
        m = ArrayModel(inp)
        out.append(_row(f"Planar array directivity, {name}", m.directivity_dbi(), _pairwise_iso_directivity(m), 1e-6, "dBi",
                        desc="compared with the pairwise sinc sum (exact)"))
    return out


def check_patch_directivity():
    m = ArrayModel(DesignInput(nx=8, ny=4, element="patch", theta0_deg=30, phi0_deg=25))
    p, _ = m.radiated_power(method="numeric", res_deg=0.25)
    return [_row("Patch 8×4 directivity (30°, 25°): exact Fourier-Bessel vs numeric", m.directivity_dbi(),
                 m.directivity_dbi(prad=p), 0.003, "dBi", desc="checks the expansion of an asymmetric element pattern")]


def check_null_and_hpbw():
    out = []
    lam = LAM27
    m = ArrayModel(DesignInput(nx=8, ny=1, dx_mm=lam / 2, element="isotropic"))
    a, p = m.cut_scan_plane(step_deg=0.001)
    c = cut_metrics(a, p, 0.0)
    out.append(_row("Uniform 8-element first null (d=λ/2) = asin(1/(N d/λ))", c.fnbw_deg / 2, math.degrees(math.asin(0.25)),
                    0.002, "°"))
    n = 16
    m = ArrayModel(DesignInput(nx=n, ny=1, dx_mm=lam / 2, element="isotropic"))
    a, p = m.cut_scan_plane(step_deg=0.001)
    c = cut_metrics(a, p, 0.0)
    psi = brentq(lambda s: (math.sin(n * s / 2) / (n * math.sin(s / 2))) ** 2 - 0.5, 1e-6, 2 * math.pi / n)
    ref = 2 * math.degrees(math.asin(psi / math.pi))
    out.append(_row("Uniform 16-element HPBW (d=λ/2, exact)", c.hpbw_deg, ref, 0.002, "°"))
    return out


def check_tapers():
    out = []
    lam = LAM27
    m = ArrayModel(DesignInput(nx=8, ny=1, dx_mm=lam / 2, element="isotropic", taper_x="chebyshev", sll_x_db=25))
    a, p = m.cut_scan_plane(step_deg=0.002)
    out.append(_row("Chebyshev 8-element 25 dB design PSL", cut_metrics(a, p, 0).psl_db, -25.0, 0.01, "dB"))
    m = ArrayModel(DesignInput(nx=32, ny=1, dx_mm=lam / 2, element="isotropic", taper_x="taylor",
                               sll_x_db=30, nbar_x=5))
    a, p = m.cut_scan_plane(step_deg=0.002)
    out.append(_row("Taylor 32-element 30 dB (n̄=5) PSL", cut_metrics(a, p, 0).psl_db, -30.0, 0.5, "dB",
                    desc="discrete Taylor lands near the design value (0.5 dB tolerance)"))
    return out


def check_grating():
    out = []
    lam = LAM27 * 1e-3
    d = 0.6 * lam
    lat = Lattice(8, 8, d, d, "rect")
    out.append(_row("Rectangular lattice grating-lobe-free scan (0.6λ) = asin(λ/d - 1)", grating_free_scan_deg(lat, 27.0),
                    math.degrees(math.asin(1 / 0.6 - 1)), 1e-9, "°"))
    th = 45.0
    dx = 2 * lam / (math.sqrt(3) * (1 + math.sin(math.radians(th))))
    tri = Lattice(8, 8, dx, dx * math.sqrt(3) / 2, "tri")
    out.append(_row("Triangular lattice grating-lobe-free scan (dx = 2λ/(√3(1+sinθ)))", grating_free_scan_deg(tri, 27.0), th,
                    1e-9, "°"))
    # Independent check: steering 2° past the limit in the worst azimuth must produce a 0 dB grating lobe
    g = tri.grating_vectors(27.0)
    gm = g[np.argmin(np.hypot(g[:, 0], g[:, 1]))]
    phw = math.degrees(math.atan2(gm[1], gm[0]))
    inp = DesignInput(nx=8, ny=8, lattice="tri", dx_mm=dx * 1e3, dy_mm=dx * math.sqrt(3) / 2 * 1e3,
                      theta0_deg=th + 2, phi0_deg=phw, scan_max_deg=th, element="isotropic")
    m = ArrayModel(inp)
    u0, v0 = m.uv(inp.theta0_deg, inp.phi0_deg)
    up, vp, pk = m.find_peak_uv(u0, v0)
    gls = grating_lobe_positions(tri, 27.0, up, vp)
    lvl = -99.0
    for gu, gv in gls:
        _, _, q = m.find_peak_uv(gu, gv, half=0.05)
        lvl = max(lvl, 10 * math.log10(q / pk))
    out.append(_row("Triangular lattice, steered 2° past the limit: grating-lobe level (isotropic, 0 dB expected)", lvl, 0.0, 0.05, "dB",
                    desc="independent check of grating-lobe onset from the pattern"))
    return out


def check_steering():
    m = ArrayModel(DesignInput(nx=32, ny=32, theta0_deg=37.0, phi0_deg=0.0, element="isotropic"))
    a, p = m.cut_scan_plane(step_deg=0.001)
    return [_row("Steering accuracy (isotropic 32×32, 37°)", cut_metrics(a, p, 37.0).peak_deg, 37.0, 0.002, "°")]


def check_patch_formulas():
    out = []
    pd = design_patch(10.0, 2.2, 1.588)
    out.append(_row("Patch width W (Balanis Example 14.1: 1.186 cm)", pd.W_mm, 11.86, 0.005, "mm", rel=True))
    out.append(_row("Effective permittivity εeff (Example 14.1: 1.972)", pd.eeff, 1.972, 0.002, "", rel=True))
    out.append(_row("Length extension ΔL (Example 14.1: 0.081 cm)", pd.dL_mm, 0.81, 0.01, "mm", rel=True))
    out.append(_row("Patch length L (Example 14.1: 0.906 cm)", pd.L_mm, 9.06, 0.005, "mm", rel=True))
    lam = C0 / 10e9
    g1, _ = slot_conductances(0.01 * lam, 0.5 * lam, 10.0)
    out.append(_row("Slot conductance G1 (W ≪ λ): (W/λ)²/90", g1, (0.01) ** 2 / 90, 0.002, "S", rel=True))
    g1, _ = slot_conductances(30 * lam, 0.5 * lam, 10.0)
    out.append(_row("Slot conductance G1 (W ≫ λ): W/(120λ)", g1, 30 / 120, 0.03, "S", rel=True,
                    desc="asymptotic formula, 3 % tolerance"))
    return out


def check_element_models():
    out = []
    q = 1.2
    out.append(_row("cos^q element directivity = 2(q+1)", element_directivity_dbi(CosQ(q), 27.0, 0.25),
                    10 * math.log10(2 * (q + 1)), 0.005, "dBi"))
    # CST-format file round trip
    th = np.arange(0, 181, 1.0)
    ph = np.arange(0, 360, 1.0)
    T, P = np.meshgrid(th, ph, indexing="ij")
    val = CosQ(q).power(np.radians(T), np.radians(P), 27.0)
    db = 10 * np.log10(np.clip(val, 1e-12, None)) + 6.0
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "cst_export.txt"
        lines = ["Theta [deg.]  Phi   [deg.]  Abs(Dir.)[dBi   ]   Abs(Theta)[dBi   ]  Phase(Theta)[deg.]",
                 "-" * 90]
        for t_, p_, v_ in zip(T.ravel(), P.ravel(), db.ravel()):
            lines.append(f"{t_:16.3f}{p_:16.3f}{v_:17.3f}{v_:17.3f}{0.0:17.3f}")
        f.write_text("\n".join(lines), encoding="utf-8")
        base = dict(nx=8, ny=8, theta0_deg=30, phi0_deg=40)
        d_file = ArrayModel(DesignInput(element="file", element_file=str(f), **base)).directivity_dbi()
    d_cos = ArrayModel(DesignInput(element="cos", cos_q=q, **base)).directivity_dbi()
    out.append(_row("CST-format pattern file → array directivity (vs cos^1.2)", d_file, d_cos, 0.02, "dBi",
                    desc="includes interpolation error of the 1° file grid"))
    return out


def check_separable():
    m = ArrayModel(DesignInput(nx=7, ny=6, lattice="tri", theta0_deg=33, phi0_deg=-50, taper_x="taylor",
                               taper_y="chebyshev", sll_y_db=20, element="isotropic"))
    rng = np.random.default_rng(0)
    u = rng.uniform(-0.7, 0.7, 500)
    v = rng.uniform(-0.7, 0.7, 500)
    a1 = m.af(u, v)
    a2 = m.af(u, v, W=m.weight_matrix())
    x, y = m.lat.positions()
    k = m.k(27.0)
    w = m.weight_matrix().T.ravel()
    a3 = np.exp(1j * k * (np.outer(u, x) + np.outer(v, y))) @ w
    err = max(np.max(np.abs(a1 - a3)), np.max(np.abs(a2 - a3))) / np.max(np.abs(a3))
    return [_row("Fast array factor vs direct sum (triangular lattice, max relative error)", err, 0.0, 1e-10)]


def check_montecarlo():
    from .montecarlo import run_montecarlo
    inp = DesignInput(nx=16, ny=16, taper_x="taylor", taper_y="taylor", sll_x_db=30, sll_y_db=30,
                      sigma_phase_deg=10.0, sigma_amp_db=1.0, mc_trials=400, seed=3)
    r = run_montecarlo(inp)
    return [_row("Monte Carlo mean gain change vs theory (σφ 10°, σA 1 dB)", r["gain_mean_db"], r["gain_theory_db"],
                 0.03, "dB")]


def check_azel():
    """Az/El steering: closed-form conversions, round trip, beam-peak position, agreement with θ/φ input."""
    from .analysis import run_design
    from .steering import azel_to_thetaphi, thetaphi_to_azel
    rows = []
    a, e = math.radians(30.0), math.radians(20.0)
    th_ref = math.degrees(math.acos(math.cos(e) * math.cos(a)))            # same for both definitions
    for conv, ph_ref in (("A", math.degrees(math.atan2(math.tan(e), math.sin(a)))),
                         ("B", math.degrees(math.atan2(math.sin(e), math.tan(a))))):
        th, ph = azel_to_thetaphi(30.0, 20.0, conv)
        rows.append(_row(f"Az 30°, El 20° → θ0 (definition {conv}, cosθ = cosEl·cosAz)", float(th), th_ref, 1e-9, "°"))
        rows.append(_row(f"Az 30°, El 20° → φ0 (definition {conv}, closed form)", float(ph), ph_ref, 1e-9, "°"))
    rng = np.random.default_rng(7)
    az = rng.uniform(-85, 85, 2000)
    el = rng.uniform(-85, 85, 2000)
    err = 0.0
    for conv in ("A", "B"):
        th, ph = azel_to_thetaphi(az, el, conv)
        az2, el2 = thetaphi_to_azel(th, ph, conv)
        err = max(err, float(np.max(np.abs(az2 - az))), float(np.max(np.abs(el2 - el))))
    rows.append(_row("Az/El → θ/φ → Az/El round-trip max error (2000 points, definitions A and B)", err, 0.0, 1e-9, "°"))
    perr = 0.0
    for conv in ("A", "B"):
        r = run_design(DesignInput(nx=16, ny=16, element="isotropic", steer_mode="az_el", az0_deg=25.0,
                                   el0_deg=-15.0, azel_conv=conv), quick=True)
        perr = max(perr, abs(r.metrics["pointing_error_az_deg"]), abs(r.metrics["pointing_error_el_deg"]))
    rows.append(_row("Beam peak = commanded Az/El (16×16 isotropic, Az 25°, El -15°, definitions A and B)", perr, 0.0, 1e-3, "°"))
    d = 0.0
    for (az0, el0), (th0, ph0) in (((30.0, 0.0), (30.0, 0.0)), ((0.0, 20.0), (20.0, 90.0)), ((-40.0, 0.0), (40.0, 180.0))):
        base = dict(nx=8, ny=6, taper_x="taylor", sll_x_db=25.0, element="patch")
        r1 = run_design(DesignInput(steer_mode="az_el", az0_deg=az0, el0_deg=el0, **base), quick=True)
        r2 = run_design(DesignInput(theta0_deg=th0, phi0_deg=ph0, **base), quick=True)
        d = max(d, abs(r1.metrics["directivity_dbi"] - r2.metrics["directivity_dbi"]),
                abs(r1.metrics["hpbw_scan_deg"] - r2.metrics["hpbw_scan_deg"]))
    rows.append(_row("Az-only or El-only steering = same direction via θ/φ (max difference in directivity and HPBW)", d, 0.0, 1e-9))
    return rows


ALL_CHECKS = [check_ula_directivity, check_planar_directivity, check_patch_directivity, check_null_and_hpbw,
              check_tapers, check_grating, check_steering, check_patch_formulas, check_element_models,
              check_separable, check_azel, check_montecarlo]


def run_all(progress=None) -> tuple[list[dict], float]:
    t0 = time.time()
    rows = []
    for i, fn in enumerate(ALL_CHECKS):
        try:
            rows.extend(fn())
        except Exception as exc:  # noqa: BLE001
            rows.append({"name": fn.__name__, "value": float("nan"), "reference": float("nan"),
                         "error": float("nan"), "tolerance": 0, "relative": False, "unit": "",
                         "passed": False, "desc": f"execution error: {exc}"})
        if progress:
            progress((i + 1) / len(ALL_CHECKS))
    return rows, time.time() - t0
