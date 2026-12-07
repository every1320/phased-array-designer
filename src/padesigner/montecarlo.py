"""Monte Carlo analysis of manufacturing errors (random per-channel phase and amplitude errors)."""
from __future__ import annotations

import math
import time

import numpy as np

from .config import DesignInput
from .model import ArrayModel


def _vrows(t, n, start):
    M = np.empty((n, t.size), dtype=complex)
    M[0] = np.exp(1j * t * start)
    z = np.exp(1j * t)
    for m in range(1, n):
        np.multiply(M[m - 1], z, out=M[m])
    return M


def theory_gain_change_db(sig_ph_deg: float, sig_amp_db: float, n_eff: float) -> float:
    """Expected gain change normalized to input power (approximation): ρ + (1-ρ)/N_eff,  ρ = exp(-(σφ² + s²))."""
    s = sig_amp_db * math.log(10) / 20
    sp = math.radians(sig_ph_deg)
    rho = math.exp(-(sp ** 2 + s ** 2))
    return 10 * math.log10(rho + (1 - rho) / n_eff)


def run_montecarlo(inp: DesignInput, trials: int | None = None, seed: int | None = None,
                   model: ArrayModel | None = None, progress=None) -> dict:
    """Independent per-element errors: phase N(0, σφ²) [deg], amplitude N(0, σA²) [dB].

    PSL is taken on a (u, v) grid (main-lobe region fixed from the error-free pattern); gain change is
    evaluated at the error-free beam peak, normalized to input power; pointing error uses the grid peak + parabolic interpolation.
    """
    t0 = time.time()
    m = model or ArrayModel(inp)
    T = int(trials or inp.mc_trials)
    rng = np.random.default_rng(inp.seed if seed is None else seed)
    f = inp.f0_ghz
    k = m.k(f)
    lat = m.lat
    W0 = m.weight_matrix()
    u0, v0 = m.uv(inp.theta0_deg, inp.phi0_deg)
    up, vp, _ = m.find_peak_uv(u0, v0, f)
    al, rb = m.mainlobe_rays(up, vp, f)

    # Grid: 1/6 of the beamwidth, at most 241 x 241
    hp = m.hpbw_estimate_rad(f)
    step = float(np.clip(hp / 6.0, 2.0 / 240, 0.04))
    g = np.arange(-1.0, 1.0 + step / 2, step)
    n = g.size
    U, V = np.meshgrid(g, g, indexing="xy")
    vis = np.hypot(U, V) < 1.0
    uu, vv = U[vis], V[vis]
    th = np.arcsin(np.clip(np.hypot(uu, vv), 0, 1))
    ep = m.element.power(th, np.arctan2(vv, uu), f)
    inml = m.in_mainlobe(uu, vv, up, vp, al, rb)
    cx, cy = (lat.nx - 1) / 2, (lat.ny - 1) / 2
    A = _vrows(k * lat.dx_m * uu, lat.nx, -cx)
    B = _vrows(k * lat.dy_m * vv, lat.ny, -cy)
    if np.any(lat.off != 0):
        B[0::2] *= np.exp(1j * k * lat.off[0] * uu)
        B[1::2] *= np.exp(1j * k * lat.off[1] * uu)
    # Reference direction (error-free beam peak)
    a_pk = _vrows(np.array([k * lat.dx_m * up]), lat.nx, -cx)[:, 0]
    b_pk = _vrows(np.array([k * lat.dy_m * vp]), lat.ny, -cy)[:, 0]
    if np.any(lat.off != 0):
        b_pk[0::2] *= np.exp(1j * k * lat.off[0] * up)
        b_pk[1::2] *= np.exp(1j * k * lat.off[1] * up)

    def eval_batch(Ws):                       # Ws: (t, nx, ny)
        t = Ws.shape[0]
        M = (Ws.transpose(0, 2, 1).reshape(t * lat.ny, lat.nx) @ A).reshape(t, lat.ny, -1)
        return np.abs(np.einsum("tnp,np->tp", M, B)) ** 2 * ep[None, :]

    def metrics(Ws, P):
        pk_ml = np.max(np.where(inml[None, :], P, -np.inf), axis=1)
        side = np.max(np.where(~inml[None, :], P, -np.inf), axis=1)
        psl = 10 * np.log10(side / pk_ml)
        coh = np.abs(np.einsum("m,tmn,n->t", a_pk, Ws, b_pk)) ** 2
        gin = coh / np.sum(np.abs(Ws) ** 2, axis=(1, 2))
        # Pointing error: grid peak + parabolic interpolation
        full = np.full((P.shape[0], n * n), -np.inf)
        full[:, vis.ravel()] = np.where(inml[None, :], P, -np.inf)
        idx = np.argmax(full, axis=1)
        iv, iu = np.divmod(idx, n)
        Lg = 10 * np.log10(np.clip(full.reshape(-1, n, n), 1e-300, None))
        tt = np.arange(P.shape[0])
        iu_c = np.clip(iu, 1, n - 2)
        iv_c = np.clip(iv, 1, n - 2)
        y1 = Lg[tt, iv_c, iu_c]

        def par(a, c):
            den = a - 2 * y1 + c
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.where(den < 0, 0.5 * (a - c) / den, 0.0)
            return np.clip(np.nan_to_num(d), -1, 1)
        du = par(Lg[tt, iv_c, iu_c - 1], Lg[tt, iv_c, iu_c + 1])
        dv = par(Lg[tt, iv_c - 1, iu_c], Lg[tt, iv_c + 1, iu_c])
        pu = g[iu_c] + du * step
        pv = g[iv_c] + dv * step
        return psl, gin, pu, pv

    P0 = eval_batch(W0[None])
    psl0, g0, pu0, pv0 = metrics(W0[None], P0)
    sp = inp.sigma_phase_deg
    sa = inp.sigma_amp_db
    out_psl = np.empty(T)
    out_g = np.empty(T)
    out_pt = np.empty(T)
    bs = max(1, int(6e6 // (vis.sum() * lat.ny + 1)))
    w0n = np.cos(np.arcsin(min(1.0, math.hypot(pu0[0], pv0[0]))))
    for s in range(0, T, bs):
        t = min(bs, T - s)
        ph = rng.normal(0.0, 1.0, (t,) + W0.shape) * math.radians(sp)
        am = rng.normal(0.0, 1.0, (t,) + W0.shape) * sa
        Ws = W0[None] * 10 ** (am / 20) * np.exp(1j * ph)
        P = eval_batch(Ws)
        psl, gin, pu, pv = metrics(Ws, P)
        out_psl[s:s + t] = psl
        out_g[s:s + t] = 10 * np.log10(gin / g0[0])
        wz = np.sqrt(np.clip(1 - pu ** 2 - pv ** 2, 0, None))
        dot = np.clip(pu * pu0[0] + pv * pv0[0] + wz * w0n, -1, 1)
        out_pt[s:s + t] = np.degrees(np.arccos(dot))
        if progress:
            progress(min(1.0, (s + t) / T))
    n_eff = W0.size * float(np.abs(W0).sum() ** 2 / (W0.size * (np.abs(W0) ** 2).sum()))

    def pct(x, q):
        return float(np.percentile(x, q))
    return {
        "trials": T, "sigma_phase_deg": sp, "sigma_amp_db": sa, "grid_step_u": step,
        "psl_error_free_db": float(psl0[0]),
        "psl_db": out_psl, "gain_change_db": out_g, "pointing_deg": out_pt,
        "psl_p50": pct(out_psl, 50), "psl_p95": pct(out_psl, 95), "psl_max": float(out_psl.max()),
        "gain_mean_db": float(10 * np.log10(np.mean(10 ** (out_g / 10)))),
        "gain_p05_db": pct(out_g, 5),
        "gain_theory_db": theory_gain_change_db(sp, sa, n_eff),
        "pointing_p50_deg": pct(out_pt, 50), "pointing_p95_deg": pct(out_pt, 95),
        "elapsed_s": time.time() - t0,
    }
