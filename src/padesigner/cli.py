"""Command-line interface: padesign {run, sweep, synth, patch, validate, init, gui}."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
from pathlib import Path

from . import __version__
from .config import DesignInput, validate

EXAMPLE_CONFIG = """# padesigner example config (units: GHz, mm, deg). Removed or empty keys use the defaults.
f0_ghz: 27.0          # center frequency
fmin_ghz: 26.5        # band lower edge (optional, null if none)
fmax_ghz: 29.5        # band upper edge (optional) - used for auto spacing and grating-lobe checks
nx: 8                 # elements along x
ny: 8                 # elements along y
dx_mm: null           # null = automatic (largest spacing with no grating lobe)
dy_mm: null
lattice: rect         # rect (rectangular) | tri (equilateral, odd rows shifted by dx/2)
scan_max_deg: 60.0    # target max scan angle
steer_mode: az_el     # steering input: az_el (Azimuth/Elevation) | theta_phi (θ0/φ0)
az0_deg: 0.0          # Azimuth: along x (Nx, horizontal), positive toward +x
el0_deg: 0.0          # Elevation: along y (Ny, vertical), positive toward +y
azel_conv: A          # Az/El definition A: u=cosEl·sinAz, v=sinEl (MATLAB) | B: u=sinAz, v=cosAz·sinEl
theta0_deg: 0.0       # steering angle from broadside (steer_mode: theta_phi)
phi0_deg: 0.0         # steering azimuth from +x (steer_mode: theta_phi)
taper_x: taylor       # uniform | chebyshev | taylor
sll_x_db: 25.0        # taper design sidelobe level (positive dB)
nbar_x: 4             # Taylor n̄
taper_y: taylor
sll_y_db: 25.0
nbar_y: 4
element: patch        # isotropic | cos | patch | file
cos_q: 1.2            # cos^q(θ) power pattern (element: cos)
patch_er: 3.0         # substrate permittivity (element: patch)
patch_h_mm: 0.25      # substrate thickness
patch_eplane: x       # patch E-plane direction (x | y)
element_file: null    # CST/HFSS pattern file path (element: file)
element_file_column: null
efficiency_pct: 100.0 # radiation efficiency
feed_loss_db: 0.0     # feed loss
sigma_phase_deg: 0.0  # manufacturing error (0 skips Monte Carlo)
sigma_amp_db: 0.0
mc_trials: 300
seed: 1
"""

# (option, DesignInput field, type, help)
DESIGN_OPTS = [
    ("--f0", "f0_ghz", float, "center frequency [GHz]"),
    ("--nx", "nx", int, "elements along x"),
    ("--ny", "ny", int, "elements along y"),
    ("--dx", "dx_mm", float, "x spacing [mm] (automatic if omitted)"),
    ("--dy", "dy_mm", float, "y spacing [mm] (automatic if omitted)"),
    ("--lattice", "lattice", str, "rect | tri"),
    ("--scan-max", "scan_max_deg", float, "target max scan angle [deg]"),
    ("--az", "az0_deg", float, "steering Azimuth [deg] (x axis = Nx = horizontal)"),
    ("--el", "el0_deg", float, "steering Elevation [deg] (y axis = Ny = vertical)"),
    ("--azel-conv", "azel_conv", str, "Az/El definition A (MATLAB, default) | B"),
    ("--theta0", "theta0_deg", float, "steering angle θ0 [deg] (spherical input instead of --az/--el)"),
    ("--phi0", "phi0_deg", float, "steering azimuth φ0 [deg]"),
    ("--taper-x", "taper_x", str, "uniform | chebyshev | taylor"),
    ("--sll-x", "sll_x_db", float, "x-axis design SLL [dB, positive]"),
    ("--nbar-x", "nbar_x", int, "x-axis Taylor n̄"),
    ("--taper-y", "taper_y", str, "uniform | chebyshev | taylor"),
    ("--sll-y", "sll_y_db", float, "y-axis design SLL [dB, positive]"),
    ("--nbar-y", "nbar_y", int, "y-axis Taylor n̄"),
    ("--element", "element", str, "isotropic | cos | patch | file"),
    ("--q", "cos_q", float, "cos^q exponent"),
    ("--er", "patch_er", float, "patch substrate εr"),
    ("--h", "patch_h_mm", float, "patch substrate thickness [mm]"),
    ("--eplane", "patch_eplane", str, "patch E-plane direction x | y"),
    ("--element-file", "element_file", str, "element pattern file (CST ASCII / HFSS CSV)"),
    ("--element-column", "element_file_column", int, "value column in the pattern file (1-based)"),
    ("--eff", "efficiency_pct", float, "radiation efficiency [%%]"),
    ("--feed-loss", "feed_loss_db", float, "feed loss [dB]"),
    ("--sigma-phase", "sigma_phase_deg", float, "channel phase error RMS [deg]"),
    ("--sigma-amp", "sigma_amp_db", float, "channel amplitude error RMS [dB]"),
    ("--trials", "mc_trials", int, "Monte Carlo trials"),
    ("--seed", "seed", int, "random seed"),
]


def _add_design_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", help="YAML config file (command-line options take precedence)")
    for opt, dest, typ, hlp in DESIGN_OPTS:
        p.add_argument(opt, dest=dest, type=typ, default=None, help=hlp)
    p.add_argument("--band", nargs=2, type=float, metavar=("FMIN", "FMAX"), help="band [GHz]")


def _build_input(args) -> DesignInput:
    from .export import load_config
    changes = {dest: getattr(args, dest) for _, dest, _, _ in DESIGN_OPTS if getattr(args, dest, None) is not None}
    if getattr(args, "band", None):
        changes["fmin_ghz"], changes["fmax_ghz"] = args.band
    try:
        inp = load_config(args.config) if getattr(args, "config", None) else DesignInput()
        if changes:
            inp = inp.replace(**changes)
    except ValueError as exc:
        raise SystemExit(f"Input error: {exc}") from None
    errs = validate(inp)
    if errs:
        raise SystemExit("Input errors:\n  - " + "\n  - ".join(errs))
    return inp


def _dispw(s: str) -> int:
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _dispw(s))


def _fmt(v, unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, int):
        return f"{v}{(' ' + unit) if unit else ''}"
    if abs(v) < 5e-4:
        v = 0.0                       # avoid printing -0.000
    return f"{v:.3f}{(' ' + unit) if unit else ''}"


def steer_text(inp) -> str:
    """Steering input as a human-readable phrase."""
    if inp.steer_mode == "az_el":
        return (f"steering Az {inp.az0_deg:g}°, El {inp.el0_deg:g}° (definition {inp.azel_conv}) "
                f"= θ0 {inp.theta0_deg:.3f}°, φ0 {inp.phi0_deg:.3f}°")
    return (f"steering θ0 {inp.theta0_deg:g}°, φ0 {inp.phi0_deg:g}° "
            f"= Az {inp.az0_deg:.3f}°, El {inp.el0_deg:.3f}° (definition {inp.azel_conv})")


def _print_result(res, mc=None) -> None:
    from .analysis import METRIC_LABELS
    inp = res.inp
    print(f"\n[Design] f = {res.f_ghz:g} GHz, {inp.nx} × {inp.ny} ({inp.effective_lattice()}), {steer_text(inp)}")
    print(f"         spacing dx {res.dx_mm:.3f} mm{' (auto)' if res.dx_auto else ''}, "
          f"dy {res.dy_mm:.3f} mm{' (auto)' if res.dy_auto else ''}")
    print(f"         element: {res.element_desc}")
    print(f"         directivity: {res.integration}, {res.elapsed_s:.2f} s\n")
    w = max(_dispw(v[0]) for v in METRIC_LABELS.values())
    for key, (lab, unit) in METRIC_LABELS.items():
        if key in res.metrics:
            print(f"  {_pad(lab, w)}  {_fmt(res.metrics[key], unit)}")
    if res.patch:
        pd = res.patch
        print(f"\n[Patch] W {pd.W_mm:.3f} mm, L {pd.L_mm:.3f} mm, εeff {pd.eeff:.3f}, "
              f"edge Rin {pd.rin_edge_ohm:.1f} Ω, 50 Ω inset {_fmt(pd.inset_mm, 'mm')}, "
              f"bandwidth (approx.) {_fmt(pd.bw_pct, '%')}")
    if mc:
        print(f"\n[Manufacturing errors] σφ {mc['sigma_phase_deg']:g}°, σA {mc['sigma_amp_db']:g} dB, {mc['trials']} trials")
        print(f"  PSL error-free {mc['psl_error_free_db']:.2f} dB → 50% {mc['psl_p50']:.2f} dB, 95% {mc['psl_p95']:.2f} dB")
        print(f"  mean gain change {mc['gain_mean_db']:.3f} dB (theory {mc['gain_theory_db']:.3f} dB), 5% {mc['gain_p05_db']:.3f} dB")
        print(f"  pointing error 50% {mc['pointing_p50_deg']:.3f}°, 95% {mc['pointing_p95_deg']:.3f}°")
    if res.warnings:
        print("\n[Warnings]")
        for x in res.warnings:
            print(f"  - {x}")


def parse_values(text: str) -> list[float]:
    """'24:30:0.5' (start:stop:step, stop included) or '24,26,28'."""
    if ":" in text:
        parts = [float(x) for x in text.split(":")]
        if len(parts) != 3 or parts[2] <= 0 or parts[1] < parts[0]:
            raise SystemExit("A range must be start:stop:step with a positive step")
        n = int(math.floor((parts[1] - parts[0]) / parts[2] + 1e-9)) + 1
        return [round(parts[0] + i * parts[2], 10) for i in range(n)]
    return [float(x) for x in text.split(",") if x.strip()]


SCAN_AXIS_NAMES = {"theta0": "θ0 (φ0 plane)", "az0": "Az0 (El0 fixed)", "el0": "El0 (Az0 fixed)"}


def _beam_cols(azel: bool, axis: str | None = None):
    """(HPBW key, PSL key, label) tuples for the table."""
    if axis == "az0":
        return [("hpbw_az_deg", "psl_az_db", "Az")]
    if axis == "el0":
        return [("hpbw_el_deg", "psl_el_db", "El")]
    if azel:
        return [("hpbw_az_deg", "psl_az_db", "Az"), ("hpbw_el_deg", "psl_el_db", "El")]
    return [("hpbw_scan_deg", "psl_scan_db", "Scan"), ("hpbw_cross_deg", "psl_cross_db", "Orth")]


def cmd_run(args) -> int:
    from .analysis import default_scan_axis, run_design, scan_curve
    from .export import export_all
    from .montecarlo import run_montecarlo
    inp = _build_input(args)
    res = run_design(inp, f_ghz=args.freq)
    mc = run_montecarlo(inp) if (inp.sigma_phase_deg > 0 or inp.sigma_amp_db > 0) else None
    axis = args.scan_axis or default_scan_axis(inp)
    sc = scan_curve(inp, axis=axis) if args.scan else None
    _print_result(res, mc)
    if sc:
        hk, pk, nm = _beam_cols(False, axis)[0] if axis != "theta0" else ("hpbw_scan_deg", "psl_scan_db", "Scan")
        print(f"\n[Scan performance] axis {SCAN_AXIS_NAMES[axis]}")
        print("  angle[°] D[dBi]  loss[dB]  HPBW[°]  PSL[dB]")
        for r in sc:
            print(f"  {r['value']:6.1f}  {r['directivity_dbi']:7.2f}  {_fmt(r['scan_loss_db']):>7}  "
                  f"{_fmt(r[hk]):>7}  {_fmt(r[pk]):>7}")
    if not args.no_files:
        files = export_all(res, args.out, mc=mc, scan_rows=sc, png=not args.no_png, scan_axis=axis)
        print(f"\nSaved: {Path(args.out).resolve()} ({len(files)} files)")
    return 0


def cmd_sweep(args) -> int:
    from .analysis import SWEEP_PARAMS, run_design, sweep
    from .export import export_all
    inp = _build_input(args)
    vals = parse_values(args.values)
    rows = sweep(inp, args.param, vals)
    azel = inp.steer_mode == "az_el" or args.param in ("az0", "el0")
    cols = _beam_cols(azel)
    print(f"\n[Sweep] {SWEEP_PARAMS[args.param]}")
    head = "  value     D_steer[dBi] D_peak[dBi]"
    for _, _, nm in cols:
        head += f" {_pad('HPBW_' + nm, 9)}"
    for _, _, nm in cols:
        head += f" {_pad('PSL_' + nm, 8)}"
    head += (" PtErr_Az  PtErr_El" if azel else " PtErr") + "  GL"
    print(head)
    for r in rows:
        line = f"  {r['value']:8.3f}  {_fmt(r['directivity_dbi']):>11}  {_fmt(r['directivity_peak_dbi']):>10}"
        for hk, _, _ in cols:
            line += f"  {_fmt(r[hk]):>8}"
        for _, pk, _ in cols:
            line += f"  {_fmt(r[pk]):>7}"
        if azel:
            line += f"  {_fmt(r['pointing_error_az_deg']):>8}  {_fmt(r['pointing_error_el_deg']):>8}"
        else:
            line += f"  {_fmt(r['pointing_error_deg']):>8}"
        line += f"  {r['grating_lobes']:>4}"
        print(line)
    if not args.no_files:
        res = run_design(inp)
        export_all(res, args.out, sweep_rows=rows, sweep_param=args.param, png=not args.no_png)
        print(f"\nSaved: {Path(args.out).resolve()}")
    return 0


def cmd_synth(args) -> int:
    from .export import config_yaml_text
    from .synth import synthesize
    inp = _build_input(args)
    r = synthesize(inp, gain_dbi=args.gain, hpbw_x_deg=args.hpbw_x, hpbw_y_deg=args.hpbw_y,
                   sll_db=args.sll, realized=not args.directivity)
    a = r.achieved
    print(f"\n[Inverse design] {'all targets met' if r.ok else 'some targets missed (see the log below)'}")
    print(f"  array {a['nx']} × {a['ny']} = {a['n_elements']} elements, spacing dx {a['dx_mm']:.3f} / dy {a['dy_mm']:.3f} mm")
    print(f"  taper x: {a['taper_x']}, y: {a['taper_y']}")
    print(f"  directivity {a['directivity_dbi']:.2f} dBi, realized gain {a['realized_gain_dbi']:.2f} dBi (broadside)")
    print(f"  HPBW x {_fmt(a['hpbw_x_deg'], '°')}, y {_fmt(a['hpbw_y_deg'], '°')}")
    print(f"  PSL x {_fmt(a['psl_x_db'], 'dB')}, y {_fmt(a['psl_y_db'], 'dB')}")
    for line in r.log:
        print(f"  · {line}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "synth_config.yaml").write_text(config_yaml_text(r.design), encoding="utf-8")
    print(f"\nRecommended design saved: {(out / 'synth_config.yaml').resolve()}")
    print(f"  to analyze: padesign run -c \"{(out / 'synth_config.yaml')}\"")
    return 0 if r.ok else 2


def cmd_patch(args) -> int:
    from .patch import design_patch
    pd = design_patch(args.f0, args.er, args.h, args.z0)
    print(f"\n[Patch] f {pd.f_ghz:g} GHz, εr {pd.er:g}, h {pd.h_mm:g} mm (h/λ0 = {pd.h_over_lambda0:.4f})")
    print(f"  W  = {pd.W_mm:.4f} mm")
    print(f"  L  = {pd.L_mm:.4f} mm  (ΔL {pd.dL_mm:.4f} mm, Le {pd.Le_mm:.4f} mm)")
    print(f"  εeff = {pd.eeff:.4f}")
    print(f"  G1 = {pd.G1_S:.4e} S, G12 = {pd.G12_S:.4e} S, edge Rin = {pd.rin_edge_ohm:.2f} Ω")
    print(f"  {args.z0:g} Ω inset depth = {_fmt(pd.inset_mm, 'mm')}")
    print(f"  bandwidth (VSWR ≤ 2, approx.) = {_fmt(pd.bw_pct, '%')}")
    for n in pd.notes:
        print(f"  ! {n}")
    if args.json:
        print(json.dumps(pd.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_validate(args) -> int:
    from .validation import run_all
    rows, t = run_all()
    for r in rows:
        flag = "PASS" if r["passed"] else "FAIL"
        tol = f"{r['tolerance'] * 100:g} %" if r["relative"] else f"{r['tolerance']:g} {r['unit']}"
        print(f"[{flag}] {r['name']}\n        {r['value']:.6g} vs {r['reference']:.6g} {r['unit']} (tolerance {tol})"
              + (f"  {r['desc']}" if r["desc"] else ""))
    n_fail = sum(not r["passed"] for r in rows)
    print(f"\n{len(rows)} checks, {len(rows) - n_fail} passed, {n_fail} failed ({t:.1f} s)")
    return 0 if n_fail == 0 else 1


def cmd_init(args) -> int:
    p = Path(args.path)
    if p.exists() and not args.force:
        raise SystemExit(f"{p} already exists (use --force to overwrite)")
    p.write_text(EXAMPLE_CONFIG, encoding="utf-8")
    print(f"Example config saved: {p.resolve()}")
    return 0


# Secure GUI defaults: usage statistics off, reachable from this PC only (localhost), no e-mail prompt,
# Deploy (cloud) button hidden. Enforced through both command-line arguments and environment variables.
SECURE_STREAMLIT_OPTIONS = {
    "browser.gatherUsageStats": "false",
    "server.address": "localhost",
    "browser.serverAddress": "localhost",
    "server.showEmailPrompt": "false",
    "client.toolbarMode": "minimal",
}


def supported_streamlit_options() -> set | None:
    """Config keys known to the installed Streamlit (None if the lookup fails)."""
    try:
        from streamlit import config
        return set(config._config_options_template)
    except Exception:
        return None


def secure_options(supported=None) -> dict:
    """Keep only the secure options the installed Streamlit supports (avoids unknown-option errors on old versions).

    The two essential ones (statistics off, localhost) are supported by every Streamlit from 1.33 on.
    """
    if supported is None:
        return dict(SECURE_STREAMLIT_OPTIONS)
    return {k: v for k, v in SECURE_STREAMLIT_OPTIONS.items() if k in supported}


def secure_streamlit_env(base=None, options=None) -> dict:
    """Return an environment with the secure options set as STREAMLIT_* variables."""
    env = dict(os.environ if base is None else base)
    for key, val in (SECURE_STREAMLIT_OPTIONS if options is None else options).items():
        sec, name = key.split(".")
        snake = "".join("_" + c if c.isupper() else c.upper() for c in name)
        env[f"STREAMLIT_{sec.upper()}_{snake}"] = val
    return env


def gui_command(port: int = 8501, headless: bool = False, options=None) -> list:
    app = Path(__file__).with_name("gui.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port)]
    for key, val in (SECURE_STREAMLIT_OPTIONS if options is None else options).items():
        cmd += [f"--{key}", val]
    if headless:
        cmd += ["--server.headless", "true"]
    return cmd


def cmd_gui(args) -> int:
    import subprocess
    opts = secure_options(supported_streamlit_options())
    url = f"http://localhost:{args.port}"
    headless = args.headless
    open_browser = False
    if "server.showEmailPrompt" not in opts and not headless:
        # Older Streamlit: start headless to skip the e-mail prompt and open the browser ourselves
        headless, open_browser = True, True
    print(f"GUI address: {url}  (this PC only, usage statistics off)")
    proc = subprocess.Popen(gui_command(args.port, headless, opts), env=secure_streamlit_env(options=opts))
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(3.0, webbrowser.open, args=(url,)).start()
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return proc.wait()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="padesign", description="Quick-design tool for planar phased-array antennas")
    ap.add_argument("--version", action="version", version=f"padesigner {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="analyze a design (metrics + saved files)")
    _add_design_args(p)
    p.add_argument("--freq", type=float, help="analysis frequency [GHz] (default f0; phases are set at f0)")
    p.add_argument("--scan", action="store_true", help="also compute performance versus scan angle")
    p.add_argument("--scan-axis", choices=["az0", "el0", "theta0"], default=None,
                   help="scan axis (default: az0 for Az/El input, theta0 for θ/φ input)")
    p.add_argument("-o", "--out", default="padesign_out", help="output folder")
    p.add_argument("--no-png", action="store_true", help="skip saving figures")
    p.add_argument("--no-files", action="store_true", help="skip saving files")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sweep", help="sweep one parameter (az0 | el0 | theta0 | freq | nx | ny)")
    p.add_argument("param", choices=["az0", "el0", "theta0", "freq", "nx", "ny"])
    p.add_argument("values", help="start:stop:step or a comma list (e.g. 0:60:5, 24,26,28)")
    _add_design_args(p)
    p.add_argument("-o", "--out", default="padesign_out", help="output folder")
    p.add_argument("--no-png", action="store_true", help="skip saving figures")
    p.add_argument("--no-files", action="store_true", help="skip saving files")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("synth", help="recommend element counts and tapers from target specs")
    p.add_argument("--gain", type=float, help="target gain [dBi] (default: realized gain including efficiency and losses)")
    p.add_argument("--directivity", action="store_true", help="treat the gain target as directivity")
    p.add_argument("--hpbw-x", type=float, help="x-axis HPBW target [deg], at most")
    p.add_argument("--hpbw-y", type=float, help="y-axis HPBW target [deg], at most")
    p.add_argument("--sll", type=float, help="sidelobe target [dB, positive] (e.g. 25 → PSL ≤ -25 dB)")
    _add_design_args(p)
    p.add_argument("-o", "--out", default="padesign_out", help="output folder")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("patch", help="rectangular patch dimensions")
    p.add_argument("--f0", type=float, required=True, help="resonant frequency [GHz]")
    p.add_argument("--er", type=float, required=True, help="substrate permittivity")
    p.add_argument("--h", type=float, required=True, help="substrate thickness [mm]")
    p.add_argument("--z0", type=float, default=50.0, help="matching impedance [Ω]")
    p.add_argument("--json", action="store_true", help="also print the result as JSON")
    p.set_defaults(func=cmd_patch)

    p = sub.add_parser("validate", help="run the validation checks against theory")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("init", help="write an example config file")
    p.add_argument("path", nargs="?", default="config.yaml", help="file to write (default config.yaml)")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("gui", help="launch the web GUI (Streamlit)")
    p.add_argument("--port", type=int, default=8501, help="port (default 8501)")
    p.add_argument("--headless", action="store_true", help="do not open a browser automatically")
    p.set_defaults(func=cmd_gui)
    return ap


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")
    argv = sys.argv[1:] if argv is None else list(argv)
    # Prefix a space so argparse does not mistake negative ranges such as '-20:20:5' or '-10,0,10' for options
    argv = [" " + a if re.match(r"^-\d+(\.\d+)?[:,]", a) else a for a in argv]
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except BrokenPipeError:
        # stdout was closed by the reader (e.g. `padesign run | head`); silence further writes
        with contextlib.suppress(OSError):
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - must stay open for interpreter shutdown
        return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
