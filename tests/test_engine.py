import math

import numpy as np
import pytest

from padesigner.analysis import METRIC_LABELS, run_design, scan_curve, sweep
from padesigner.config import (
    DesignInput,
    auto_spacing_mm,
    resolve_spacing,
    validate,
    wavelength_mm,
)
from padesigner.element import FileElement, PatchElement
from padesigner.export import config_yaml_text, load_config
from padesigner.model import ArrayModel
from padesigner.montecarlo import run_montecarlo
from padesigner.patch import design_patch
from padesigner.synth import synthesize
from padesigner.validation import run_all

_ROWS = None


def _rows():
    global _ROWS
    if _ROWS is None:
        _ROWS, _ = run_all()
    return _ROWS


N_CHECKS = 32


@pytest.mark.parametrize("i", range(N_CHECKS))
def test_validation_suite(i):
    rows = _rows()
    assert len(rows) == N_CHECKS
    r = rows[i]
    assert r["passed"], f"{r['name']}: {r['value']} vs {r['reference']} ({r['desc']})"


def test_config_yaml_roundtrip():
    inp = DesignInput(f0_ghz=28.5, fmin_ghz=27.0, fmax_ghz=30.0, nx=12, ny=6, lattice="tri",
                      taper_x="taylor", sll_x_db=32.0, nbar_x=5, element="patch", dx_mm=5.1)
    back = load_config(config_yaml_text(inp), is_text=True)
    assert back == inp


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        DesignInput.from_dict({"f0": 27})


@pytest.mark.parametrize("changes", [
    {"f0_ghz": -1.0}, {"nx": 0}, {"nx": 1, "ny": 1}, {"theta0_deg": 95.0}, {"taper_x": "hann"},
    {"taper_x": "taylor", "nbar_x": 1}, {"fmin_ghz": 26.0}, {"fmin_ghz": 30.0, "fmax_ghz": 28.0},
    {"element": "file"}, {"dx_mm": -2.0}, {"sll_x_db": 5.0, "taper_x": "chebyshev"},
])
def test_invalid_inputs(changes):
    assert validate(DesignInput().replace(**changes))


def test_auto_spacing():
    lam = wavelength_mm(27.0)
    dx, dy = auto_spacing_mm(27.0, 60.0, "rect")
    assert dx == dy == math.floor(lam / (1 + math.sin(math.radians(60))) * 1000) / 1000
    tx, ty = auto_spacing_mm(27.0, 60.0, "tri")
    assert tx == pytest.approx(2 * lam / (math.sqrt(3) * (1 + math.sin(math.radians(60)))), abs=1e-3)
    assert ty == pytest.approx(tx * math.sqrt(3) / 2, abs=1e-3)
    # based on the band upper edge
    inp = DesignInput(f0_ghz=27.0, fmin_ghz=26.0, fmax_ghz=30.0, scan_max_deg=45.0)
    dx, dy, ax, ay = resolve_spacing(inp)
    assert ax and ay and dx == auto_spacing_mm(30.0, 45.0, "rect")[0]


def test_patch_element_normalized():
    el = PatchElement(design_patch(27.0, 3.0, 0.25), "x")
    assert float(el.power(np.array(0.0), np.array(0.0), 27.0)) == pytest.approx(1.0)
    th = np.radians(np.linspace(0, 90, 91))
    for ph in (0.0, 0.5, 1.2):
        assert np.all(el.power(th, np.full_like(th, ph), 27.0) <= 1.0 + 1e-12)
    # E-plane rotation
    ely = PatchElement(design_patch(27.0, 3.0, 0.25), "y")
    a = el.power(np.radians(40.0), 0.0, 27.0)
    b = ely.power(np.radians(40.0), math.pi / 2, 27.0)
    assert float(a) == pytest.approx(float(b))


def test_broadside_symmetry_and_metrics():
    r = run_design(DesignInput(nx=10, ny=6, taper_x="taylor", sll_x_db=30))
    a, d = r.cut_scan
    m = (d > -150) & (d[::-1] > -150)          # exclude numerical noise at the horizon (element pattern ≈ 0)
    assert np.allclose(d[m], d[::-1][m], atol=1e-9)
    assert r.metrics["pointing_error_deg"] == pytest.approx(0.0, abs=1e-6)
    for k in METRIC_LABELS:
        assert k in r.metrics
    assert r.metrics["scan_loss_db"] == pytest.approx(0.0, abs=1e-9)


def test_scan_loss_negative_and_grating_detection():
    r = run_design(DesignInput(nx=8, ny=8, theta0_deg=40))
    assert r.metrics["scan_loss_db"] < 0
    r2 = run_design(DesignInput(nx=8, ny=8, dx_mm=8.0, dy_mm=8.0, theta0_deg=40))
    assert r2.metrics["grating_lobes"] >= 1
    assert any("grating lobe" in w for w in r2.warnings)


def test_sweep_and_scan_curve():
    rows = sweep(DesignInput(nx=8, ny=8, theta0_deg=20), "freq", [25.0, 27.0, 29.0])
    assert [r["value"] for r in rows] == [25.0, 27.0, 29.0]
    # phases fixed at f0 → as frequency rises the beam moves toward broadside (negative pointing error)
    assert rows[0]["pointing_error_deg"] > 0 > rows[2]["pointing_error_deg"]
    sc = scan_curve(DesignInput(nx=8, ny=8, scan_max_deg=30))
    assert sc[0]["value"] == 0 and sc[-1]["value"] == 30
    assert sc[-1]["scan_loss_db"] < 0


def test_synthesize_meets_targets():
    base = DesignInput(f0_ghz=28.0, fmin_ghz=26.5, fmax_ghz=29.5, scan_max_deg=45, element="patch")
    r = synthesize(base, gain_dbi=25.0, sll_db=25.0)
    assert r.ok
    assert r.achieved["realized_gain_dbi"] >= 25.0
    assert r.achieved["psl_x_db"] <= -25.0 and r.achieved["psl_y_db"] <= -25.0
    r2 = synthesize(base, hpbw_x_deg=8.0, hpbw_y_deg=15.0)
    assert r2.ok and r2.achieved["hpbw_x_deg"] <= 8.0 and r2.achieved["hpbw_y_deg"] <= 15.0


def test_montecarlo_reproducible():
    inp = DesignInput(nx=8, ny=8, sigma_phase_deg=5.0, sigma_amp_db=0.5, mc_trials=50, seed=7)
    a = run_montecarlo(inp)
    b = run_montecarlo(inp)
    assert np.array_equal(a["psl_db"], b["psl_db"])
    assert a["psl_p95"] >= a["psl_p50"]


def test_hfss_csv_element(tmp_path):
    th = np.arange(0, 181, 2.0)
    ph = np.arange(0, 360, 5.0)
    lines = ['"Phi[deg]","Theta[deg]","dB(GainTotal) []"']
    for p in ph:
        for t in th:
            c = math.cos(math.radians(t))
            v = 10 * math.log10(max(c, 0) ** 1.2) + 5.0 if c > 1e-6 else -200.0
            lines.append(f"{p},{t},{v}")
    f = tmp_path / "hfss.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    el = FileElement(f)
    assert el.column_name.lower().startswith("db(gaintotal")
    base = dict(nx=8, ny=8, theta0_deg=25, phi0_deg=10)
    d_file = ArrayModel(DesignInput(element="file", element_file=str(f), **base)).directivity_dbi()
    d_cos = ArrayModel(DesignInput(element="cos", cos_q=1.2, **base)).directivity_dbi()
    assert d_file == pytest.approx(d_cos, abs=0.05)


# ---------------- Az/El steering ----------------

def test_azel_mode_inference_and_conflict():
    a = DesignInput(steer_mode="az_el", az0_deg=30.0, el0_deg=20.0)
    assert a.theta0_deg == pytest.approx(35.531347763, abs=1e-9)
    assert a.phi0_deg == pytest.approx(36.052388732, abs=1e-9)
    assert a.replace(theta0_deg=10.0).steer_mode == "theta_phi"      # changing θ0 selects θ/φ mode
    b = DesignInput(theta0_deg=20.0).replace(el0_deg=5.0)              # changing El selects Az/El mode
    assert b.steer_mode == "az_el" and b.az0_deg == pytest.approx(20.0) and b.el0_deg == 5.0
    assert DesignInput.from_dict({"az0_deg": -30}).phi0_deg == 180.0
    assert DesignInput.from_dict({"theta0_deg": 30}).steer_mode == "theta_phi"
    with pytest.raises(ValueError):
        DesignInput.from_dict({"az0_deg": 10, "theta0_deg": 5})
    with pytest.raises(ValueError):
        DesignInput().replace(az0_deg=10, phi0_deg=5)
    # definitions A and B agree when only one axis is nonzero
    for az, el in ((25.0, 0.0), (0.0, -35.0)):
        ia = DesignInput(steer_mode="az_el", az0_deg=az, el0_deg=el, azel_conv="A")
        ib = DesignInput(steer_mode="az_el", az0_deg=az, el0_deg=el, azel_conv="B")
        assert (ia.theta0_deg, ia.phi0_deg) == pytest.approx((ib.theta0_deg, ib.phi0_deg), abs=1e-9)


@pytest.mark.parametrize("changes", [
    dict(steer_mode="az_el", az0_deg=95.0),
    dict(steer_mode="az_el", el0_deg=-90.0),
    dict(steer_mode="az_el", az0_deg=89.0, el0_deg=89.0),     # 89.98° from broadside
    dict(steer_mode="bogus"),
    dict(azel_conv="C"),
])
def test_azel_invalid(changes):
    assert validate(DesignInput(**changes))


def test_azel_cuts_metrics_and_export(tmp_path):
    from padesigner.export import cuts_csv_text
    inp = DesignInput(nx=12, ny=8, element="patch", steer_mode="az_el", az0_deg=20.0, el0_deg=-10.0)
    r = run_design(inp)
    m = r.metrics
    a, d = r.cut_az
    assert a[np.argmax(d)] == pytest.approx(m["beam_az_deg"], abs=0.2)
    a, d = r.cut_el
    assert a[np.argmax(d)] == pytest.approx(m["beam_el_deg"], abs=0.2)
    assert abs(m["pointing_error_az_deg"]) < 1.0 and abs(m["pointing_error_el_deg"]) < 1.0
    assert m["hpbw_az_deg"] > 0 and m["hpbw_el_deg"] > m["hpbw_az_deg"]      # Ny < Nx → wider El beam
    head = cuts_csv_text(r).splitlines()[0]
    assert head == "angle_deg,scan_plane_db,orthogonal_db,az_cut_db,el_cut_db"
    back = load_config(config_yaml_text(inp), is_text=True)
    assert back == inp


def test_azel_sweep_and_scan_curve():
    inp = DesignInput(nx=8, ny=8, steer_mode="az_el", el0_deg=0.0, scan_max_deg=30.0)
    rows = sweep(inp, "az0", [-20.0, 0.0, 20.0])
    assert [r["steer_theta_deg"] for r in rows] == pytest.approx([20.0, 0.0, 20.0])
    assert rows[0]["hpbw_az_deg"] == pytest.approx(rows[2]["hpbw_az_deg"], rel=1e-9)   # left-right symmetric
    sc = scan_curve(inp)                                  # default axis = az0
    assert sc[0]["value"] == 0 and sc[0]["scan_loss_db"] == pytest.approx(0.0, abs=1e-12)
    assert sc[-1]["scan_loss_db"] < 0
    sc2 = scan_curve(inp.replace(el0_deg=10.0), axis="az0")
    assert sc2[0]["scan_loss_db"] < 0                     # El 10°, so there is loss relative to broadside


@pytest.mark.parametrize("kw", [
    dict(steer_mode="az_el", az0_deg=60.0, el0_deg=20.0, element="patch", scan_max_deg=70.0),
    dict(steer_mode="az_el", az0_deg=60.0, el0_deg=20.0, element="isotropic", scan_max_deg=70.0),
    dict(theta0_deg=70.0, phi0_deg=30.0, element="isotropic", scan_max_deg=75.0),
    dict(theta0_deg=0.0, element="cos"),
])
def test_psl2d_worst_lobe_is_separated_by_null(kw):
    """Independent check that the lobe reported as the 2-D PSL is separated from the main lobe by a null (regression test for beams near the horizon)."""
    inp = DesignInput(**kw)
    r = run_design(inp)
    m = ArrayModel(inp)
    g, P = r.uv
    al, rb = r.mainlobe
    up, vp = r.beam_uv
    U, V = np.meshgrid(g, g, indexing="xy")
    side = np.where(np.isfinite(P) & ~m.in_mainlobe(U, V, up, vp, al, rb), P, -np.inf)
    i = np.unravel_index(np.argmax(side), side.shape)
    assert side[i] == pytest.approx(r.metrics["psl_2d_db"], abs=1e-9)
    t = np.linspace(0.0, 1.0, 801)[1:-1]
    us, vs = up + t * (U[i] - up), vp + t * (V[i] - vp)
    pk = float(m.power_uv(np.array([up]), np.array([vp]))[0])
    seg = 10 * np.log10(np.maximum(m.power_uv(us, vs) / pk, 1e-30))
    assert seg.min() < side[i] - 1.0          # a null (minimum) in between makes it a sidelobe


def test_psl2d_matches_cut_near_horizon():
    """Az 60°, El 20° (θ0 62°), patch 8×8: 2-D PSL within 1 dB of the Az-cut PSL (up to v1.1.1 it was misreported as -5.5 dB)."""
    r = run_design(DesignInput(steer_mode="az_el", az0_deg=60.0, el0_deg=20.0, element="patch", scan_max_deg=70.0))
    assert abs(r.metrics["psl_2d_db"] - r.metrics["psl_az_db"]) < 1.0
    assert r.metrics["psl_2d_db"] < -10.0
