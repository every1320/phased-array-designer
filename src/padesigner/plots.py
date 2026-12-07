"""PNG figures (matplotlib). The GUI uses plotly; CLI and report files use this module."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
REF = "#8a8a8a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": True, "legend.edgecolor": "white", "legend.framealpha": 0.9,
    "lines.linewidth": 1.8, "figure.facecolor": "white",
})


def _save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cuts(res, path, floor_db: float = -50.0):
    inp = res.inp
    azel = inp.steer_mode == "az_el" and res.cut_az is not None
    if azel:
        (a1, d1), (a2, d2) = res.cut_az, res.cut_el
        mark1, mark2 = inp.az0_deg, inp.el0_deg
        lab1 = f"Azimuth [deg] (El = {inp.el0_deg:g} deg)"
        lab2 = f"Elevation [deg] (Az = {inp.az0_deg:g} deg)"
        steer = f"Az {inp.az0_deg:g}, El {inp.el0_deg:g} deg (def. {inp.azel_conv})"
    else:
        (a1, d1), (a2, d2) = res.cut_scan, res.cut_cross
        mark1, mark2 = inp.theta0_deg, None
        lab1 = f"theta [deg] in phi = {inp.phi0_deg:g} deg plane"
        lab2 = "angle from beam, orthogonal plane [deg]"
        steer = f"theta {inp.theta0_deg:g}, phi {inp.phi0_deg:g} deg"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    axes[0].plot(a1, np.maximum(d1, floor_db), color=C1)
    axes[0].axvline(mark1, color=REF, ls=":", lw=1)
    axes[0].set_xlabel(lab1)
    axes[1].plot(a2, np.maximum(d2, floor_db), color=C2)
    if mark2 is not None:
        axes[1].axvline(mark2, color=REF, ls=":", lw=1)
    axes[1].set_xlabel(lab2)
    axes[0].set_ylabel("Normalized pattern [dB]")
    for ax in axes:
        ax.set_xlim(-90, 90)
        ax.set_ylim(floor_db, 3)
    fig.suptitle(f"f = {res.f_ghz:g} GHz, {inp.nx} x {inp.ny}, steer {steer}", fontsize=10, color=INK)
    _save(fig, path)


def uvmap(res, path, floor_db: float = -40.0):
    if res.uv is None:
        return
    g, P = res.uv
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.grid(False)
    im = ax.imshow(np.maximum(P, floor_db), origin="lower", extent=[g[0], g[-1], g[0], g[-1]],
                   cmap="Blues", vmin=floor_db, vmax=0)
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(t), np.sin(t), color=INK2, lw=0.8)
    up, vp = res.beam_uv
    ax.plot(up, vp, "+", color=C2, ms=10, mew=1.5)
    ax.set_xlabel("u = sin(theta) cos(phi)")
    ax.set_ylabel("v = sin(theta) sin(phi)")
    ax.set_aspect("equal")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Normalized pattern [dB]")
    _save(fig, path)


def excitation(res, path):
    e = res.excitation
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    fig.subplots_adjust(wspace=0.45)
    amin = min(float(np.min(np.maximum(e["amp_db"], -40))), -1.0)
    for ax, key, lab, cmap, vmin, vmax in ((axes[0], "amp_db", "Amplitude [dB]", "Blues", amin, 0),
                                           (axes[1], "phase_deg", "Phase [deg]", "twilight", 0, 360)):
        ax.grid(False)
        val = np.maximum(e[key], -40) if key == "amp_db" else e[key]
        sc = ax.scatter(e["x_mm"], e["y_mm"], c=val, cmap=cmap, vmin=vmin, vmax=vmax, s=60,
                        edgecolors=INK2, linewidths=0.4)
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        fig.colorbar(sc, ax=ax, label=lab)
    _save(fig, path)


SWEEP_LABELS_EN = {"theta0": "Scan angle theta0 [deg]", "az0": "Azimuth Az0 [deg]", "el0": "Elevation El0 [deg]",
                   "freq": "Frequency [GHz] (phase fixed at f0)", "nx": "Nx", "ny": "Ny"}


def _beam_series(azel: bool):
    if azel:
        return (("hpbw_az_deg", "psl_az_db", "Azimuth cut"), ("hpbw_el_deg", "psl_el_db", "Elevation cut"))
    return (("hpbw_scan_deg", "psl_scan_db", "scan plane"), ("hpbw_cross_deg", "psl_cross_db", "orthogonal"))


def _metric_plot(rows, xlabel, path, azel: bool):
    x = [r["value"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].plot(x, [r["directivity_dbi"] for r in rows], color=C1, marker="o", ms=4)
    axes[0].set_ylabel("Directivity [dBi]")
    for (hk, pk, lab), col in zip(_beam_series(azel), (C1, C2)):
        axes[1].plot(x, [r[hk] for r in rows], color=col, marker="o", ms=4, label=lab)
        axes[2].plot(x, [r[pk] for r in rows], color=col, marker="o", ms=4, label=lab)
    axes[1].set_ylabel("HPBW [deg]")
    axes[2].set_ylabel("PSL [dB]")
    axes[1].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel(xlabel)
    _save(fig, path)


def scan(rows, path, axis: str = "theta0", azel: bool = False):
    _metric_plot(rows, SWEEP_LABELS_EN.get(axis, axis), path, azel or axis in ("az0", "el0"))


def sweep(rows, param, path, azel: bool = False):
    _metric_plot(rows, SWEEP_LABELS_EN.get(param, str(param)), path, azel or param in ("az0", "el0"))


def montecarlo(mc, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    v = np.sort(mc["psl_db"])
    axes[0].plot(v, np.arange(1, v.size + 1) / v.size * 100, color=C1)
    axes[0].axvline(mc["psl_error_free_db"], color=REF, ls="--", lw=1)
    axes[0].axhline(95, color=REF, ls=":", lw=1)
    axes[0].set_xlabel("PSL [dB]")
    axes[0].set_ylabel("Cumulative probability [%]")
    g = np.sort(mc["gain_change_db"])
    axes[1].plot(g, np.arange(1, g.size + 1) / g.size * 100, color=C2)
    axes[1].axvline(mc["gain_theory_db"], color=REF, ls="--", lw=1)
    axes[1].set_xlabel("Gain change [dB]")
    fig.suptitle(f"sigma_phi = {mc['sigma_phase_deg']:g} deg, sigma_A = {mc['sigma_amp_db']:g} dB, "
                 f"{mc['trials']} trials", fontsize=10)
    _save(fig, path)
