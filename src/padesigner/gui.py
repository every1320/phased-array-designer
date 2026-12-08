"""Streamlit web GUI.  Run: padesign gui  or  streamlit run app.py"""
from __future__ import annotations

import hashlib
import io
import json
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from padesigner import __version__
from padesigner.analysis import METRIC_LABELS, SWEEP_PARAMS, run_design, sweep
from padesigner.config import DesignInput, auto_spacing_mm, validate, wavelength_mm
from padesigner.export import (
    config_yaml_text,
    cuts_csv_text,
    excitation_csv_text,
    export_all,
    json_text,
    load_config,
    rows_csv_text,
)
from padesigner.lattice import Lattice, grating_free_scan_deg
from padesigner.model import ArrayModel
from padesigner.steering import AZEL_CONV_NAMES, azel_to_thetaphi, thetaphi_to_azel

C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
REF = "#8a8a8a"
TAPER_NAMES = {"uniform": "Uniform", "chebyshev": "Chebyshev", "taylor": "Taylor"}
ELEMENT_NAMES = {"cos": "cos^q approximation", "patch": "Rectangular patch (analytic)", "isotropic": "Isotropic", "file": "Pattern file (CST/HFSS)"}
LATTICE_NAMES = {"rect": "Rectangular", "tri": "Triangular"}
STEER_MODE_NAMES = {"az_el": "Az / El", "theta_phi": "θ / φ"}
DEFAULTS = DesignInput()


def _stretch() -> dict:
    """'Fill width' argument for the installed Streamlit version."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except ValueError:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 46) else {"use_container_width": True}


WIDE = _stretch()


# ----------------------------------------------------------------------
# State initialization / input assembly
# ----------------------------------------------------------------------
def init_state():
    ss = st.session_state
    if "_init" in ss:
        return
    d = DEFAULTS.to_dict()
    for k, v in d.items():
        if k in ("dx_mm", "dy_mm", "fmin_ghz", "fmax_ghz", "element_file", "element_file_column"):
            continue
        ss[k] = v
    ss["use_band"] = False
    ss["fmin_ghz"] = 26.5
    ss["fmax_ghz"] = 29.5
    ss["auto_spacing"] = True
    ss["dx_mm"] = 5.55
    ss["dy_mm"] = 5.55
    ss["element_file_column"] = 0
    ss["steer_mode"] = "az_el"          # the GUI defaults to Az/El steering input
    ss["_init"] = True


def current_auto_spacing() -> tuple[float, float]:
    ss = st.session_state
    fh = ss["fmax_ghz"] if ss["use_band"] else ss["f0_ghz"]
    lat = ss["lattice"] if (ss["nx"] > 1 and ss["ny"] > 1) else "rect"
    return auto_spacing_mm(fh, ss["scan_max_deg"], lat)


def _snap(v: float, step: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, round(round(v / step) * step, 6)))) + 0.0


def on_steer_mode_change():
    """When the input mode changes, carry the current beam direction over to the new mode."""
    ss = st.session_state
    conv = ss["azel_conv"]
    if ss["steer_mode"] == "az_el":
        az, el = thetaphi_to_azel(ss["theta0_deg"], ss["phi0_deg"], conv)
        ss["az0_deg"], ss["el0_deg"] = _snap(float(az), 0.5, -89, 89), _snap(float(el), 0.5, -89, 89)
    else:
        th, ph = azel_to_thetaphi(ss["az0_deg"], ss["el0_deg"], conv)
        ss["theta0_deg"], ss["phi0_deg"] = _snap(float(th), 0.5, 0, 89), _snap(float(ph), 1.0, -180, 180)


def on_auto_toggle():
    ss = st.session_state
    if not ss["auto_spacing"]:
        dx, dy = current_auto_spacing()
        ss["dx_mm"], ss["dy_mm"] = dx, dy


def build_input(element_file: str | None) -> DesignInput:
    ss = st.session_state
    d = {k: ss[k] for k in DEFAULTS.to_dict() if k in ss and k not in
         ("dx_mm", "dy_mm", "fmin_ghz", "fmax_ghz", "element_file", "element_file_column")}
    d["dx_mm"] = None if ss["auto_spacing"] else float(ss["dx_mm"])
    d["dy_mm"] = None if ss["auto_spacing"] else float(ss["dy_mm"])
    d["fmin_ghz"] = float(ss["fmin_ghz"]) if ss["use_band"] else None
    d["fmax_ghz"] = float(ss["fmax_ghz"]) if ss["use_band"] else None
    d["element_file"] = element_file
    d["element_file_column"] = int(ss["element_file_column"]) or None
    return DesignInput.from_dict(d)


def apply_input(inp: DesignInput):
    """Copy a DesignInput into the widget state (config load, applying an inverse design)."""
    ss = st.session_state
    for k, v in inp.to_dict().items():
        if k in ("dx_mm", "dy_mm", "fmin_ghz", "fmax_ghz", "element_file", "element_file_column"):
            continue
        ss[k] = v
    ss["phi0_deg"] = float((inp.phi0_deg + 180.0) % 360.0 - 180.0)
    ss["az0_deg"] = float(min(89.0, max(-89.0, inp.az0_deg)))
    ss["el0_deg"] = float(min(89.0, max(-89.0, inp.el0_deg)))
    ss["auto_spacing"] = inp.dx_mm is None and inp.dy_mm is None
    if not ss["auto_spacing"]:
        adx, ady = auto_spacing_mm(inp.f_high_ghz, inp.scan_max_deg, inp.effective_lattice())
        ss["dx_mm"] = inp.dx_mm if inp.dx_mm is not None else adx
        ss["dy_mm"] = inp.dy_mm if inp.dy_mm is not None else ady
    ss["use_band"] = inp.fmin_ghz is not None
    if inp.fmin_ghz is not None:
        ss["fmin_ghz"], ss["fmax_ghz"] = inp.fmin_ghz, inp.fmax_ghz
    ss["element_file_column"] = inp.element_file_column or 0


# ----------------------------------------------------------------------
# Computation (cached)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def cached_run(inp_json: str, f_ghz: float | None = None):
    return run_design(DesignInput.from_dict(json.loads(inp_json)), f_ghz=f_ghz)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_sweep(inp_json: str, param: str, values: tuple):
    return sweep(DesignInput.from_dict(json.loads(inp_json)), param, list(values))


@st.cache_data(show_spinner=False, max_entries=16)
def cached_3d(inp_json: str, floor_db: float):
    inp = DesignInput.from_dict(json.loads(inp_json))
    m = ArrayModel(inp)
    th = np.radians(np.linspace(0, 90 if m.element.hemisphere else 180, 91))
    ph = np.radians(np.linspace(0, 360, 181))
    T, P = np.meshgrid(th, ph, indexing="ij")
    U = m.power_tp(T, P)
    db = 10 * np.log10(np.clip(U / U.max(), 1e-30, None))
    r = np.clip(db - floor_db, 0, None) / (-floor_db)
    return (r * np.sin(T) * np.cos(P), r * np.sin(T) * np.sin(P), r * np.cos(T), np.maximum(db, floor_db))


@st.cache_data(show_spinner=False, max_entries=8)
def cached_mc(inp_json: str):
    from padesigner.montecarlo import run_montecarlo
    return run_montecarlo(DesignInput.from_dict(json.loads(inp_json)))


@st.cache_data(show_spinner=False, max_entries=4)
def cached_validation():
    from padesigner.validation import run_all
    return run_all()


def save_upload(up) -> str | None:
    if up is None:
        return None
    data = up.getvalue()
    h = hashlib.sha1(data).hexdigest()[:16]
    ext = Path(up.name).suffix or ".txt"
    p = Path(tempfile.gettempdir()) / f"padesigner_pattern_{h}{ext}"
    if not p.exists():
        p.write_bytes(data)
    return str(p)


def fmt(v, unit="", nd=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{int(v)}{(' ' + unit) if unit else ''}"
    if abs(v) < 0.5 * 10 ** (-nd):
        v = 0.0                       # avoid showing -0.00
    return f"{v:.{nd}f}{(' ' + unit) if unit else ''}"


def fig_layout(fig, height=380, legend: str | None = "bottom"):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=55, r=20, t=50, b=50),
                      font=dict(size=13), showlegend=legend is not None)
    if legend == "bottom":
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, x=0),
                          margin=dict(l=55, r=20, t=50, b=95))
    elif legend == "top":
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def _apply_config(text: str):
    try:
        apply_input(load_config(text, is_text=True))
        st.session_state["cfg_error"] = None
    except Exception as exc:  # noqa: BLE001
        st.session_state["cfg_error"] = f"Config file error: {exc}"


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
def sidebar() -> str | None:
    ss = st.session_state
    sb = st.sidebar
    sb.header("Inputs")
    sb.caption("Results update automatically.")

    sb.subheader("Frequency and array")
    sb.number_input("Center frequency f0 [GHz]", 0.1, 1000.0, step=0.5, format="%.3f", key="f0_ghz")
    sb.checkbox("Use a band", key="use_band",
                help="Auto spacing and grating-lobe checks then use the band upper edge fmax instead of f0.")
    if ss["use_band"]:
        c1, c2 = sb.columns(2)
        c1.number_input("fmin [GHz]", 0.1, 1000.0, step=0.5, format="%.3f", key="fmin_ghz")
        c2.number_input("fmax [GHz]", 0.1, 1000.0, step=0.5, format="%.3f", key="fmax_ghz")
    c1, c2 = sb.columns(2)
    c1.number_input("Nx", 1, 256, step=1, key="nx", help="Elements along x (horizontal, Azimuth).")
    c2.number_input("Ny", 1, 256, step=1, key="ny", help="Elements along y (vertical, Elevation).")
    sb.slider("Max scan angle θmax [°]", 0.0, 89.0, step=1.0, key="scan_max_deg",
              help="Target scan range from broadside. Sets the automatic spacing and the scan warnings.")
    sb.checkbox("Auto spacing", key="auto_spacing", on_change=on_auto_toggle,
                help="Largest spacing with no grating lobe up to θmax: d = λ/(1 + sin θmax) for a rectangular lattice.")
    if ss["auto_spacing"]:
        dx, dy = current_auto_spacing()
        lam = wavelength_mm(ss["f0_ghz"])
        if abs(dx - dy) < 1e-9:
            sb.caption(f"dx = dy = {dx:.3f} mm ({dx / lam:.3f} λ at f0)")
        else:
            sb.caption(f"dx {dx:.3f} mm ({dx / lam:.3f} λ), dy {dy:.3f} mm ({dy / lam:.3f} λ) at f0")
    else:
        c1, c2 = sb.columns(2)
        c1.number_input("dx [mm]", 0.001, 10000.0, step=0.05, format="%.3f", key="dx_mm")
        c2.number_input("dy [mm]", 0.001, 10000.0, step=0.05, format="%.3f", key="dy_mm")

    sb.subheader("Beam steering")
    sb.radio("Input mode", list(STEER_MODE_NAMES), format_func=STEER_MODE_NAMES.get, horizontal=True,
             key="steer_mode", on_change=on_steer_mode_change,
             help="Az / El: Azimuth along x, Elevation along y. θ / φ: spherical angles from broadside and from +x.")
    if ss["steer_mode"] == "az_el":
        sb.slider("Azimuth Az0 [°]", -89.0, 89.0, step=0.5, key="az0_deg",
                  help="Steers along x (Nx, horizontal). Positive toward +x.")
        sb.slider("Elevation El0 [°]", -89.0, 89.0, step=0.5, key="el0_deg",
                  help="Steers along y (Ny, vertical). Positive toward +y.")
    else:
        sb.slider("θ0 [°]", 0.0, 89.0, step=0.5, key="theta0_deg", help="Angle from broadside (+z).")
        sb.slider("φ0 [°]", -180.0, 180.0, step=1.0, key="phi0_deg", help="Azimuth of the scan plane, from +x toward +y.")
    # shown in both modes (Streamlit drops the value of a hidden widget)
    sb.selectbox("Az/El definition", list(AZEL_CONV_NAMES), format_func=AZEL_CONV_NAMES.get, key="azel_conv",
                 help="A: u = cosEl·sinAz, v = sinEl (MATLAB azel). B: u = sinAz, v = cosAz·sinEl. "
                      "They agree when only Az or only El is nonzero; match the definition of your measurement system.")
    conv = ss["azel_conv"]
    if ss["steer_mode"] == "az_el":
        th, ph = azel_to_thetaphi(ss["az0_deg"], ss["el0_deg"], conv)
        sb.caption(f"= θ0 {float(th):.2f}°, φ0 {float(ph):.2f}°")
    else:
        az, el = thetaphi_to_azel(ss["theta0_deg"], ss["phi0_deg"], conv)
        sb.caption(f"= Az {float(az):.2f}°, El {float(el):.2f}° (definition {conv})")

    sb.subheader("Amplitude taper")
    for ax in ("x", "y"):
        sb.selectbox(f"{ax}-axis taper", list(TAPER_NAMES), format_func=TAPER_NAMES.get, key=f"taper_{ax}")
        if ss[f"taper_{ax}"] != "uniform":
            c1, c2 = sb.columns(2)
            c1.number_input("SLL [dB]", 13.0, 80.0, step=1.0, key=f"sll_{ax}_db",
                            help="Design sidelobe level, entered as a positive number.")
            if ss[f"taper_{ax}"] == "taylor":
                c2.number_input("n̄", 2, 20, step=1, key=f"nbar_{ax}",
                                help="Number of near-in sidelobes held at the design level.")

    with sb.expander("Element model", expanded=False):
        st.selectbox("Element pattern", list(ELEMENT_NAMES), format_func=ELEMENT_NAMES.get, key="element")
        path = None
        if ss["element"] == "cos":
            st.number_input("Exponent q", 0.0, 20.0, step=0.1, key="cos_q", help="Power pattern cos^q(θ); directivity 2(q + 1).")
        elif ss["element"] == "patch":
            st.number_input("Substrate εr", 1.0, 30.0, step=0.1, key="patch_er")
            st.number_input("Thickness h [mm]", 0.001, 100.0, step=0.01, format="%.3f", key="patch_h_mm")
            st.radio("E-plane direction", ["x", "y"], horizontal=True, key="patch_eplane")
            st.caption("Dimensions come from the transmission-line model at f0.")
        elif ss["element"] == "file":
            up = st.file_uploader("Pattern file", type=["txt", "csv", "dat", "ffe"],
                                  help="CST ASCII or HFSS CSV with θ, φ and dB columns.")
            st.number_input("Value column (0 = auto)", 0, 50, step=1, key="element_file_column")
            path = save_upload(up)
            if path is None:
                st.info("Upload a file to compute")
    with sb.expander("Lattice and efficiency", expanded=False):
        st.radio("Lattice", list(LATTICE_NAMES), format_func=LATTICE_NAMES.get, horizontal=True, key="lattice",
                 help="Triangular: odd rows shifted by dx/2, row pitch dy = dx·√3/2 (equilateral).")
        st.number_input("Radiation efficiency [%]", 1.0, 100.0, step=1.0, key="efficiency_pct")
        st.number_input("Feed loss [dB]", 0.0, 60.0, step=0.1, key="feed_loss_db")
    with sb.expander("Manufacturing errors", expanded=False):
        st.number_input("Phase error σφ [°]", 0.0, 180.0, step=1.0, key="sigma_phase_deg",
                        help="RMS per-channel phase error, used in the Manufacturing errors tab.")
        st.number_input("Amplitude error σA [dB]", 0.0, 20.0, step=0.1, key="sigma_amp_db",
                        help="RMS per-channel amplitude error.")
        st.number_input("Trials", 10, 20000, step=50, key="mc_trials")
        st.number_input("Random seed", 0, 10_000_000, step=1, key="seed")
    with sb.expander("Config file", expanded=False):
        up = st.file_uploader("Load a YAML config", type=["yaml", "yml"], key="cfg_upload")
        if up is not None:
            st.button("Apply loaded config", on_click=_apply_config, args=(up.getvalue().decode("utf-8"),))
        if ss.get("cfg_error"):
            st.error(ss["cfg_error"])
    sb.caption(f"padesigner {__version__}")
    return path


# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
def tab_pattern(res, inp_json):
    inp = res.inp
    floor = st.columns([1, 3])[0].select_slider("Display floor [dB]", options=[-30, -40, -50, -60, -80],
                                                 value=-50, key="floor")
    if inp.steer_mode == "az_el":
        (a1, d1), (a2, d2) = res.cut_az, res.cut_el
        t1, t2 = f"Azimuth cut (El = {inp.el0_deg:g}°)", f"Elevation cut (Az = {inp.az0_deg:g}°)"
        n1, n2, x1, x2 = "Azimuth", "Elevation", "Az [°]", "El [°]"
        m1, m2 = inp.az0_deg, inp.el0_deg
    else:
        (a1, d1), (a2, d2) = res.cut_scan, res.cut_cross
        t1, t2 = f"Scan plane (φ = {inp.phi0_deg:g}°)", "Orthogonal plane (angle from beam)"
        n1, n2, x1, x2 = "Scan plane", "Orthogonal plane", "θ [°]", "Angle from beam [°]"
        m1, m2 = inp.theta0_deg, None
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=(t1, t2))
    fig.add_trace(go.Scatter(x=a1, y=np.maximum(d1, floor), name=n1, line=dict(color=C1, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=a2, y=np.maximum(d2, floor), name=n2, line=dict(color=C2, width=2)), 1, 2)
    fig.add_vline(x=m1, line=dict(color=REF, dash="dot"), row=1, col=1)
    if m2 is not None:
        fig.add_vline(x=m2, line=dict(color=REF, dash="dot"), row=1, col=2)
    fig.update_xaxes(title_text=x1, range=[-90, 90], row=1, col=1)
    fig.update_xaxes(title_text=x2, range=[-90, 90], row=1, col=2)
    fig.update_yaxes(title_text="Normalized pattern [dB]", range=[floor, 2], row=1, col=1)
    st.plotly_chart(fig_layout(fig, 400, legend=None), **WIDE)

    c1, c2 = st.columns(2)
    with c1:
        g, P = res.uv
        k = max(1, int(math.ceil(g.size / 301)))
        gs, Ps = g[::k], P[::k, ::k]
        fig = go.Figure(go.Heatmap(x=gs, y=gs, z=np.maximum(Ps, floor), colorscale="Blues", reversescale=False,
                                   zmin=floor, zmax=0, colorbar=dict(title="dB")))
        t = np.linspace(0, 2 * np.pi, 361)
        fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color=REF, width=1),
                                 showlegend=False, hoverinfo="skip"))
        up, vp = res.beam_uv
        fig.add_trace(go.Scatter(x=[up], y=[vp], mode="markers", marker=dict(symbol="cross", size=10, color=C2),
                                 name="Beam peak"))
        fig.update_xaxes(title_text="u = sinθ cosφ", range=[-1.02, 1.02])
        fig.update_yaxes(title_text="v = sinθ sinφ", range=[-1.02, 1.02], scaleanchor="x", scaleratio=1)
        fig_layout(fig, 470, legend=None)
        fig.update_layout(title="(u, v) 2-D pattern (+ = beam peak)")
        st.plotly_chart(fig, **WIDE)
    with c2:
        if st.checkbox("Show 3-D pattern", value=False):
            X, Y, Z, D = cached_3d(inp_json, float(max(floor, -40)))
            fig = go.Figure(go.Surface(x=X, y=Y, z=Z, surfacecolor=D, colorscale="Blues",
                                       colorbar=dict(title="dB"), showscale=True))
            fig.update_layout(scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"))
            fig_layout(fig, 470, legend=None)
            fig.update_layout(title="3-D pattern (radius = dB above the floor)")
            st.plotly_chart(fig, **WIDE)
        else:
            rows = [{"Metric": lab, "Value": fmt(res.metrics.get(k), unit, 3)}
                    for k, (lab, unit) in METRIC_LABELS.items() if k in res.metrics]
            st.dataframe(rows, hide_index=True, **WIDE, height=470)
    if res.grating:
        st.markdown("**Grating lobes in visible space**")
        st.dataframe([{"θ [°]": round(g["theta_deg"], 2), "φ [°]": round(g["phi_deg"], 2),
                       "Level [dB]": round(g["level_db"], 2)} for g in res.grating], hide_index=True)


def tab_array(res):
    e = res.excitation
    c1, c2 = st.columns(2)
    for col, key, title, cs, fixed_rng in ((c1, "amp_db", "Amplitude [dB]", "Blues", None),
                                           (c2, "phase_deg", "Phase [°]", "Twilight", [0, 360])):
        z = np.maximum(e[key], -40) if key == "amp_db" else e[key]
        rng = [min(float(np.min(z)), -1.0), 0.0] if key == "amp_db" else fixed_rng
        fig = go.Figure(go.Scatter(
            x=e["x_mm"], y=e["y_mm"], mode="markers",
            marker=dict(size=max(6, min(22, 420 / max(res.inp.nx, res.inp.ny))), color=z, colorscale=cs,
                        cmin=None if rng is None else rng[0], cmax=None if rng is None else rng[1],
                        colorbar=dict(title=title), line=dict(color="#666", width=0.5)),
            text=[f"({i},{j})" for i, j in zip(e["ix"], e["iy"])],
            hovertemplate="Element %{text}<br>x %{x:.3f} mm<br>y %{y:.3f} mm<br>" + title + " %{marker.color:.2f}<extra></extra>"))
        fig.update_xaxes(title_text="x [mm]")
        fig.update_yaxes(title_text="y [mm]", scaleanchor="x", scaleratio=1)
        fig_layout(fig, 420, legend=None)
        fig.update_layout(title=f"{title} per element")
        col.plotly_chart(fig, **WIDE)
    st.markdown(f"Spacing dx **{res.dx_mm:.3f} mm**, dy **{res.dy_mm:.3f} mm**, "
                f"aperture {res.metrics['aperture_x_mm']:.2f} × {res.metrics['aperture_y_mm']:.2f} mm, "
                f"taper efficiency {res.metrics['taper_eff_db']:.2f} dB")
    rows = [{"ix": int(e["ix"][i]), "iy": int(e["iy"][i]), "x [mm]": round(float(e["x_mm"][i]), 4),
             "y [mm]": round(float(e["y_mm"][i]), 4), "Amplitude [dB]": round(float(max(e["amp_db"][i], -200)), 3),
             "Phase [°]": round(float(e["phase_deg"][i]), 3)} for i in range(len(e["ix"]))]
    st.dataframe(rows, hide_index=True, **WIDE, height=300)
    st.download_button("Download per-element excitation CSV (for CST/HFSS port setup)", excitation_csv_text(res),
                       file_name="excitation.csv", mime="text/csv")


def tab_sweep(inp: DesignInput, inp_json: str):
    st.markdown("**Grating-lobe-free scan limit vs frequency** (current lattice and spacing)")
    m = ArrayModel(inp) if inp.element != "file" or inp.element_file else None
    if m is not None:
        f = np.linspace(inp.f0_ghz * 0.8, inp.f0_ghz * 1.2, 161)
        lat = Lattice(inp.nx, inp.ny, m.dx_mm * 1e-3, m.dy_mm * 1e-3, inp.effective_lattice())
        cone = [grating_free_scan_deg(lat, fi) for fi in f]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=f, y=cone, name="All azimuths", line=dict(color=C1, width=2)))
        if inp.steer_mode == "az_el":
            planes = ((0.0, "Az direction (El = 0)", C2), (90.0, "El direction (Az = 0)", C3))
        else:
            planes = ((inp.phi0_deg, f"φ0 = {inp.phi0_deg:.1f}° plane", C2),)
        for phi, name, col in planes:
            fig.add_trace(go.Scatter(x=f, y=[grating_free_scan_deg(lat, fi, phi) for fi in f], name=name,
                                     line=dict(color=col, width=2)))
        fig.add_hline(y=inp.scan_max_deg, line=dict(color=REF, dash="dot"), annotation_text="target θmax")
        fig.add_vline(x=inp.f0_ghz, line=dict(color=REF, dash="dash"))
        fig.update_xaxes(title_text="Frequency [GHz]")
        fig.update_yaxes(title_text="Max scan angle [°]", range=[0, 92])
        st.plotly_chart(fig_layout(fig, 360), **WIDE)

    st.markdown("**Parameter sweep**")
    c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1])
    param = c1.selectbox("Parameter", list(SWEEP_PARAMS), format_func=SWEEP_PARAMS.get, key="sw_param")
    if param == "theta0":
        d = (0.0, max(5.0, inp.scan_max_deg), 5.0)
    elif param in ("az0", "el0"):
        top = max(5.0, inp.scan_max_deg)
        d = (-top, top, 5.0)
    elif param == "freq":
        lo, hi = (inp.fmin_ghz, inp.fmax_ghz) if inp.fmin_ghz else (inp.f0_ghz * 0.9, inp.f0_ghz * 1.1)
        d = (round(lo, 3), round(hi, 3), round((hi - lo) / 10, 4))
    else:
        n = inp.nx if param == "nx" else inp.ny
        d = (float(max(2, n // 2)), float(max(4, n * 2)), float(max(1, n // 4)))
    start = c2.number_input("Start", value=d[0], key=f"sw_start_{param}")
    stop = c3.number_input("Stop", value=d[1], key=f"sw_stop_{param}")
    step = c4.number_input("Step", value=d[2], min_value=1e-6, key=f"sw_step_{param}")
    if stop < start:
        st.error("Stop must be greater than start")
        return
    nval = int(math.floor((stop - start) / step + 1e-9)) + 1
    vals = tuple(round(start + i * step, 10) for i in range(nval))
    if param in ("nx", "ny"):
        vals = tuple(sorted({int(round(v)) for v in vals if 1 <= round(v) <= 256}))
    if nval > 200:
        st.error("Use 200 sweep points or fewer")
        return
    if st.button(f"Run sweep ({len(vals)} points)", type="primary"):
        with st.spinner("Computing..."):
            try:
                st.session_state["sweep_rows"] = (param, cached_sweep(inp_json, param, vals))
            except ValueError as exc:
                st.error(str(exc))
    if "sweep_rows" in st.session_state and st.session_state["sweep_rows"][0] == param:
        rows = st.session_state["sweep_rows"][1]
        x = [r["value"] for r in rows]
        azel = inp.steer_mode == "az_el" or param in ("az0", "el0")
        if azel:
            beams = (("hpbw_az_deg", "psl_az_db", "Az cut"), ("hpbw_el_deg", "psl_el_db", "El cut"))
        else:
            beams = (("hpbw_scan_deg", "psl_scan_db", "Scan plane"), ("hpbw_cross_deg", "psl_cross_db", "Orthogonal"))
        fig = make_subplots(rows=1, cols=3, subplot_titles=("Directivity [dBi]", "HPBW [°]", "PSL [dB]"))
        fig.add_trace(go.Scatter(x=x, y=[r["directivity_dbi"] for r in rows], name="D, steering direction",
                                 line=dict(color=C1)), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=[r["directivity_peak_dbi"] for r in rows], name="D, beam peak",
                                 line=dict(color=C3, dash="dash")), 1, 1)
        for (hk, pk, nm), col in zip(beams, (C1, C2)):
            fig.add_trace(go.Scatter(x=x, y=[r[hk] for r in rows], name=f"HPBW {nm}", line=dict(color=col)), 1, 2)
            fig.add_trace(go.Scatter(x=x, y=[r[pk] for r in rows], name=f"PSL {nm}", line=dict(color=col)), 1, 3)
        for i in (1, 2, 3):
            fig.update_xaxes(title_text=SWEEP_PARAMS[param], row=1, col=i)
        st.plotly_chart(fig_layout(fig, 430), **WIDE)

        def rd(v, n=3):
            return None if v is None or not math.isfinite(v) else round(float(v), n) + 0.0
        show = []
        for r in rows:
            row = {"Value": r["value"], "D steer [dBi]": rd(r["directivity_dbi"]),
                   "D peak [dBi]": rd(r["directivity_peak_dbi"])}
            for hk, _, nm in beams:
                row[f"HPBW {nm} [°]"] = rd(r[hk])
            for _, pk, nm in beams:
                row[f"PSL {nm} [dB]"] = rd(r[pk])
            if azel:
                row["Pointing err Az [°]"] = rd(r["pointing_error_az_deg"])
                row["Pointing err El [°]"] = rd(r["pointing_error_el_deg"])
            else:
                row["Pointing err [°]"] = rd(r["pointing_error_deg"])
            row["Grating lobes"] = r["grating_lobes"]
            show.append(row)
        st.dataframe(show, hide_index=True, **WIDE)
        st.download_button("Download sweep CSV", rows_csv_text(rows), file_name=f"sweep_{param}.csv", mime="text/csv")


def _apply_synth():
    d = st.session_state.get("synth_design")
    if d is None:
        return
    ss = st.session_state
    for k in ("nx", "ny", "taper_x", "sll_x_db", "nbar_x", "taper_y", "sll_y_db", "nbar_y"):
        ss[k] = getattr(d, k)
    ss["theta0_deg"] = 0.0
    ss["az0_deg"] = 0.0
    ss["el0_deg"] = 0.0


def tab_synth(inp: DesignInput):
    from padesigner.synth import synthesize
    st.markdown("Enter target specs to find the **element counts and tapers**. Frequency, band, max scan angle, element, lattice "
                "and efficiency come from the sidebar; spacing follows the sidebar setting (auto or fixed). Targets are at broadside.")
    c1, c2, c3, c4 = st.columns(4)
    use_g = c1.checkbox("Gain target", value=True)
    gain = c1.number_input("Gain [dBi]", 0.0, 80.0, value=25.0, step=0.5, disabled=not use_g)
    realized = c1.radio("Basis", ["Realized gain", "Directivity"], horizontal=True, disabled=not use_g) == "Realized gain"
    use_hx = c2.checkbox("x-axis HPBW target")
    hx = c2.number_input("HPBW x [°], at most", 0.1, 120.0, value=10.0, step=0.5, disabled=not use_hx)
    use_hy = c3.checkbox("y-axis HPBW target")
    hy = c3.number_input("HPBW y [°], at most", 0.1, 120.0, value=10.0, step=0.5, disabled=not use_hy)
    use_s = c4.checkbox("Sidelobe target")
    sll = c4.number_input("PSL ≤ −[dB]", 13.5, 60.0, value=25.0, step=1.0, disabled=not use_s)
    if st.button("Run inverse design", type="primary"):
        if not (use_g or use_hx or use_hy):
            st.error("Select at least one gain or beamwidth target")
        else:
            with st.spinner("Searching..."):
                try:
                    r = synthesize(inp, gain_dbi=gain if use_g else None, hpbw_x_deg=hx if use_hx else None,
                                   hpbw_y_deg=hy if use_hy else None, sll_db=sll if use_s else None,
                                   realized=realized)
                    st.session_state["synth_result"] = r
                    st.session_state["synth_design"] = r.design
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Inverse design error: {exc}")
    r = st.session_state.get("synth_result")
    if r is not None:
        a = r.achieved
        (st.success if r.ok else st.warning)("All targets met" if r.ok else "Some targets were not met (see the log)")
        m = st.columns(4)
        m[0].metric(f"Array ({a['n_elements']} elements)", f"{a['nx']} × {a['ny']}")
        m[1].metric("Realized gain", fmt(a["realized_gain_dbi"], "dBi"))
        m[2].metric("HPBW x / y [°]", f"{fmt(a['hpbw_x_deg'], nd=1)} / {fmt(a['hpbw_y_deg'], nd=1)}")
        m[3].metric("PSL x / y [dB]", f"{fmt(a['psl_x_db'], nd=1)} / {fmt(a['psl_y_db'], nd=1)}")
        st.caption(f"Spacing dx {a['dx_mm']:.3f} / dy {a['dy_mm']:.3f} mm")
        st.caption(f"Taper x: {a['taper_x']}, y: {a['taper_y']} · directivity {fmt(a['directivity_dbi'], 'dBi')}")
        for line in r.log:
            st.caption("· " + line)
        st.button("Apply this design to the inputs", on_click=_apply_synth)


def tab_mc(inp: DesignInput, inp_json: str):
    if inp.sigma_phase_deg == 0 and inp.sigma_amp_db == 0:
        st.info("Set σφ or σA above 0 under 'Manufacturing errors' in the sidebar")
        return
    st.markdown(f"Independent per-element errors σφ **{inp.sigma_phase_deg:g}°**, σA **{inp.sigma_amp_db:g} dB**, "
                f"{inp.mc_trials} trials (seed {inp.seed})")
    if st.button("Run Monte Carlo", type="primary"):
        with st.spinner("Computing..."):
            st.session_state["mc"] = (inp_json, cached_mc(inp_json))
    if st.session_state.get("mc") and st.session_state["mc"][0] == inp_json:
        mc = st.session_state["mc"][1]
        c = st.columns(4)
        c[0].metric("PSL, 95th percentile", f"{mc['psl_p95']:.2f} dB", f"{mc['psl_p95'] - mc['psl_error_free_db']:+.2f} dB",
                    delta_color="inverse")
        c[1].metric("Mean gain change", f"{mc['gain_mean_db']:.3f} dB", help=f"Theory: {mc['gain_theory_db']:.3f} dB.")
        c[2].metric("Pointing error, 95th pct.", f"{mc['pointing_p95_deg']:.3f}°")
        c[3].metric("Run time", f"{mc['elapsed_s']:.1f} s")
        fig = make_subplots(rows=1, cols=2, subplot_titles=("PSL cumulative distribution", "Gain change cumulative distribution"))
        v = np.sort(mc["psl_db"])
        fig.add_trace(go.Scatter(x=v, y=np.arange(1, v.size + 1) / v.size * 100, name="PSL",
                                 line=dict(color=C1)), 1, 1)
        fig.add_vline(x=mc["psl_error_free_db"], line=dict(color=REF, dash="dash"), row=1, col=1)
        g = np.sort(mc["gain_change_db"])
        fig.add_trace(go.Scatter(x=g, y=np.arange(1, g.size + 1) / g.size * 100, name="Gain change",
                                 line=dict(color=C2)), 1, 2)
        fig.add_vline(x=mc["gain_theory_db"], line=dict(color=REF, dash="dash"), row=1, col=2)
        fig.update_xaxes(title_text="PSL [dB]", row=1, col=1)
        fig.update_xaxes(title_text="Gain change [dB]", row=1, col=2)
        fig.update_yaxes(title_text="Cumulative probability [%]", row=1, col=1)
        st.plotly_chart(fig_layout(fig, 360, legend=None), **WIDE)
        st.caption(f"Error-free PSL {mc['psl_error_free_db']:.2f} dB (same grid, step Δu {mc['grid_step_u']:.4f}) · "
                   "dashed lines: error-free value and theoretical gain change")


def tab_patch():
    from padesigner.patch import design_patch
    ss = st.session_state
    c = st.columns(4)
    f = c[0].number_input("Resonant frequency [GHz]", 0.1, 1000.0, value=float(ss["f0_ghz"]), step=0.5, key="pc_f")
    er = c[1].number_input("Substrate εr", 1.0, 30.0, value=float(ss["patch_er"]), step=0.1, key="pc_er")
    h = c[2].number_input("Thickness h [mm]", 0.001, 100.0, value=float(ss["patch_h_mm"]), step=0.01,
                          format="%.3f", key="pc_h")
    z0 = c[3].number_input("Matching impedance [Ω]", 1.0, 500.0, value=50.0, step=1.0, key="pc_z0")
    try:
        pd = design_patch(f, er, h, z0)
    except ValueError as exc:
        st.error(str(exc))
        return
    m = st.columns(4)
    m[0].metric("Width W", f"{pd.W_mm:.4f} mm")
    m[1].metric("Length L", f"{pd.L_mm:.4f} mm")
    m[2].metric(f"{z0:g} Ω inset depth", fmt(pd.inset_mm, "mm", 4))
    m[3].metric("Bandwidth (VSWR ≤ 2, approx.)", fmt(pd.bw_pct, "%"))
    rows = [("Effective permittivity εeff", f"{pd.eeff:.4f}"), ("Length extension ΔL", f"{pd.dL_mm:.4f} mm"),
            ("Effective length Le", f"{pd.Le_mm:.4f} mm"), ("Free-space wavelength λ0", f"{pd.lambda0_mm:.4f} mm"),
            ("h / λ0", f"{pd.h_over_lambda0:.4f}"), ("Slot conductance G1", f"{pd.G1_S:.4e} S"),
            ("Mutual conductance G12", f"{pd.G12_S:.4e} S"), ("Edge input resistance", f"{pd.rin_edge_ohm:.2f} Ω")]
    st.dataframe([{"Item": a, "Value": b} for a, b in rows], hide_index=True)
    for n in pd.notes:
        st.warning(n)
    st.caption("Transmission-line model (Balanis Ch. 14); bandwidth from the Jackson-Alexopoulos approximation. Valid for thin substrates; confirm final dimensions with EM simulation.")


def tab_validation():
    st.markdown("Checks the analysis engine against closed-form theory and independent computations.")
    if st.button("Run validation", type="primary"):
        with st.spinner("Validating..."):
            st.session_state["val"] = cached_validation()
    if "val" in st.session_state:
        rows, t = st.session_state["val"]
        n_ok = sum(r["passed"] for r in rows)
        (st.success if n_ok == len(rows) else st.error)(f"{n_ok} of {len(rows)} checks passed ({t:.1f} s)")
        st.dataframe([{"Result": "PASS" if r["passed"] else "FAIL", "Check": r["name"],
                       "Computed": f"{r['value']:.6g}", "Reference": f"{r['reference']:.6g}",
                       "Tolerance": (f"{r['tolerance'] * 100:g} %" if r["relative"] else f"{r['tolerance']:g} {r['unit']}"),
                       "Note": r["desc"]} for r in rows], hide_index=True, **WIDE,
                     height=min(38 * (len(rows) + 1) + 4, 1100))


def cli_command(inp: DesignInput) -> str:
    from padesigner.cli import DESIGN_OPTS
    parts = ["padesign run"]
    azel = inp.steer_mode == "az_el"
    steer = {"az0_deg", "el0_deg", "azel_conv", "theta0_deg", "phi0_deg"}
    for opt, dest, _, _ in DESIGN_OPTS:
        v = getattr(inp, dest)
        if dest in steer:
            if azel and dest in ("az0_deg", "el0_deg"):
                parts.append(f"{opt} {v:g}")          # Az/El mode: always written, even when 0 (selects the input mode)
            elif azel and dest == "azel_conv" and v != DEFAULTS.azel_conv:
                parts.append(f"{opt} {v}")
            elif not azel and dest in ("theta0_deg", "phi0_deg") and v != getattr(DEFAULTS, dest):
                parts.append(f"{opt} {v:g}")
            continue
        if v is None or v == getattr(DEFAULTS, dest) or dest == "element_file":
            continue
        parts.append(f"{opt} {v:g}" if isinstance(v, float) else f"{opt} {v}")
    if inp.fmin_ghz is not None:
        parts.append(f"--band {inp.fmin_ghz:g} {inp.fmax_ghz:g}")
    if inp.element == "file":
        parts.append('--element-file "<pattern file path>"')
    return " ".join(parts)


def tab_export(res, inp: DesignInput):
    st.markdown("**Export files**")
    c = st.columns(4)
    c[0].download_button("Result JSON", json_text(res), file_name="result.json", mime="application/json")
    c[1].download_button("Pattern cuts CSV", cuts_csv_text(res), file_name="pattern_cuts.csv", mime="text/csv")
    c[2].download_button("Excitation CSV", excitation_csv_text(res), file_name="excitation.csv", mime="text/csv")
    c[3].download_button("Config YAML", config_yaml_text(inp), file_name="config.yaml", mime="text/yaml")
    if st.button("Build ZIP with all files and figures"):
        with st.spinner("Rendering figures..."), tempfile.TemporaryDirectory() as td:
            mc = None
            if st.session_state.get("mc") and st.session_state["mc"][0] == json.dumps(inp.to_dict(), sort_keys=True):
                mc = st.session_state["mc"][1]
            files = export_all(res, td, mc=mc)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for f in files:
                    z.write(f, arcname=Path(f).name)
            st.session_state["zip"] = buf.getvalue()
    if "zip" in st.session_state:
        st.download_button("Download ZIP", st.session_state["zip"], file_name="padesign_result.zip",
                           mime="application/zip")
    st.markdown("**Reproduce this result from the CLI**")
    st.code(cli_command(inp), language="bash")
    st.caption("Or download the config YAML and run:  padesign run -c config.yaml")


# ----------------------------------------------------------------------
LOCAL_ADDRESSES = {"localhost", "127.0.0.1", "::1"}


def security_status() -> list:
    """Streamlit settings that deviate from the secure defaults (empty if safe)."""
    issues = []
    try:
        if st.get_option("browser.gatherUsageStats"):
            issues.append("usage statistics are being sent")
        addr = st.get_option("server.address")
        if addr not in LOCAL_ADDRESSES:
            issues.append("other PCs on the network can connect (server.address not set)")
    except Exception:  # if the option lookup fails, just skip the notice
        pass
    return issues


def on_streamlit_cloud() -> bool:
    """True on Streamlit Community Cloud, which clones apps under /mount/src and manages
    telemetry and the network address itself (a local security check does not apply there)."""
    return str(Path(__file__).resolve()).startswith("/mount/src/")


def security_banner():
    if on_streamlit_cloud():
        st.caption("Public demo on Streamlit Community Cloud. To keep your inputs private, run it locally with "
                   "`padesign gui` (no telemetry, reachable from your PC only).")
        return
    issues = security_status()
    if issues:
        st.warning("Check security settings: " + " / ".join(issues) + "  \n"
                   "Launch with `padesign gui`, or run `streamlit run app.py` from the repository folder "
                   "(applies .streamlit/config.toml).")
    else:
        st.sidebar.caption("🔒 Secure mode: no telemetry · localhost only")


def main():
    st.set_page_config(page_title="Phased Array Designer", layout="wide")
    init_state()
    security_banner()
    path = sidebar()
    st.title("Phased Array Quick Designer")
    st.caption("Enter the frequency and element counts to get the pattern, directivity, beamwidth, sidelobes and grating-lobe limits instantly. "
               "Model: array factor × element pattern; mutual coupling is not included.")
    ss = st.session_state
    if ss["element"] == "file" and path is None:
        st.info("Upload a pattern file under 'Element model' in the sidebar")
        return
    try:
        inp = build_input(path)
    except ValueError as exc:
        st.error(str(exc))
        return
    errs = validate(inp)
    if errs:
        st.error("Please check the inputs:\n\n- " + "\n- ".join(errs))
        return
    inp_json = json.dumps(inp.to_dict(), sort_keys=True)
    try:
        with st.spinner("Computing..."):
            res = cached_run(inp_json)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Computation error: {exc}")
        return
    for w in res.warnings:
        st.warning(w)
    mt = res.metrics
    c = st.columns(4)
    c[0].metric("Directivity", fmt(mt["directivity_dbi"], "dBi"), help="Lossless directivity toward the commanded steering direction.")
    c[1].metric("Realized gain", fmt(mt["realized_gain_dbi"], "dBi"), help="Directivity + radiation efficiency − feed loss.")
    if inp.steer_mode == "az_el":
        c[2].metric("HPBW Azimuth", fmt(mt["hpbw_az_deg"], "°"))
        c[3].metric("HPBW Elevation", fmt(mt["hpbw_el_deg"], "°"))
    else:
        c[2].metric("HPBW scan plane", fmt(mt["hpbw_scan_deg"], "°"))
        c[3].metric("HPBW orthogonal", fmt(mt["hpbw_cross_deg"], "°"))
    c = st.columns(4)
    c[0].metric("PSL (2-D)", fmt(mt["psl_2d_db"], "dB"), help="Peak sidelobe over the whole visible (u, v) space.")
    c[1].metric("Scan loss", fmt(mt["scan_loss_db"], "dB"), help="Directivity change relative to broadside.")
    c[2].metric(f"GL-free scan (target {inp.scan_max_deg:g}°)", fmt(mt["scan_free_cone_deg"], "°", 1),
                help="Largest scan angle over all azimuths with no grating lobe in visible space.")
    if res.patch:
        c[3].metric("Patch W × L [mm]", f"{res.patch.W_mm:.2f} × {res.patch.L_mm:.2f}")
    else:
        c[3].metric("Elements", f"{mt['n_elements']}", help=f"Spacing {res.dx_mm:.3f} × {res.dy_mm:.3f} mm.")
    if inp.steer_mode == "az_el":
        steer = (f"Steering Az {inp.az0_deg:g}°, El {inp.el0_deg:g}° (definition {inp.azel_conv}, "
                 f"= θ0 {inp.theta0_deg:.2f}°, φ0 {inp.phi0_deg:.2f}°)")
    else:
        steer = (f"Steering θ0 {inp.theta0_deg:g}°, φ0 {inp.phi0_deg:g}° "
                 f"(= Az {inp.az0_deg:.2f}°, El {inp.el0_deg:.2f}°, definition {inp.azel_conv})")
    st.markdown(f"**{steer}** → beam peak Az {fmt(mt['beam_az_deg'], '°')}, El {fmt(mt['beam_el_deg'], '°')} "
                f"(pointing error Az {fmt(mt['pointing_error_az_deg'], '°')}, El {fmt(mt['pointing_error_el_deg'], '°')})")
    st.caption(f"Element: {res.element_desc} · directivity: {res.integration} · {res.elapsed_s:.2f} s")

    tabs = st.tabs(["Pattern", "Array & excitation", "Scan & sweep", "Inverse design", "Manufacturing errors", "Patch calculator", "Validation", "Export"])
    with tabs[0]:
        tab_pattern(res, inp_json)
    with tabs[1]:
        tab_array(res)
    with tabs[2]:
        tab_sweep(inp, inp_json)
    with tabs[3]:
        tab_synth(inp)
    with tabs[4]:
        tab_mc(inp, inp_json)
    with tabs[5]:
        tab_patch()
    with tabs[6]:
        tab_validation()
    with tabs[7]:
        tab_export(res, inp)


if __name__ == "__main__":
    main()
