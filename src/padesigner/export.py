"""Result export: JSON, CSV, YAML config, PNG."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import yaml

from . import __version__
from .config import DesignInput


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_clean(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def result_dict(res, mc: dict | None = None) -> dict:
    d = {
        "program": f"padesigner {__version__}",
        "input": res.inp.to_dict(),
        "analysis_frequency_ghz": res.f_ghz,
        "spacing_mm": {"dx": res.dx_mm, "dy": res.dy_mm, "dx_auto": res.dx_auto, "dy_auto": res.dy_auto},
        "element": res.element_desc,
        "directivity_method": res.integration,
        "metrics": res.metrics,
        "grating_lobes": res.grating,
        "warnings": res.warnings,
        "patch": res.patch.to_dict() if res.patch else None,
    }
    if mc:
        d["montecarlo"] = {k: v for k, v in mc.items() if not isinstance(v, np.ndarray)}
    return _clean(d)


def json_text(res, mc=None) -> str:
    return json.dumps(result_dict(res, mc), ensure_ascii=False, indent=2)


def cuts_csv_text(res) -> str:
    """Pattern-cut CSV. angle_deg means, per column: scan_plane = θ in the φ0 plane, orthogonal = angle from the beam,
    az_cut = Az (El0 fixed), el_cut = El (Az0 fixed). All values in dB relative to each cut's maximum."""
    buf = io.StringIO()
    w = csv.writer(buf)
    a1, d1 = res.cut_scan
    cols = [("scan_plane_db", res.cut_scan), ("orthogonal_db", res.cut_cross)]
    if res.cut_az is not None:
        cols += [("az_cut_db", res.cut_az), ("el_cut_db", res.cut_el)]
    w.writerow(["angle_deg"] + [c[0] for c in cols])
    vals = [np.interp(a1, a, d) for _, (a, d) in cols]
    for i, a in enumerate(a1):
        w.writerow([f"{a:.4f}"] + [f"{max(v[i], -200):.4f}" for v in vals])
    return buf.getvalue()


def excitation_csv_text(res) -> str:
    e = res.excitation
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["ix", "iy", "x_mm", "y_mm", "amplitude_lin", "amplitude_db", "phase_deg"])
    for i in range(len(e["ix"])):
        w.writerow([int(e["ix"][i]), int(e["iy"][i]), f"{e['x_mm'][i]:.4f}", f"{e['y_mm'][i]:.4f}",
                    f"{e['amp'][i]:.6f}", f"{max(e['amp_db'][i], -200):.4f}", f"{e['phase_deg'][i]:.4f}"])
    return buf.getvalue()


def rows_csv_text(rows: list[dict]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    keys = list(rows[0].keys())
    w = csv.writer(buf)
    w.writerow(keys)
    for r in rows:
        w.writerow(["" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in keys])
    return buf.getvalue()


def config_yaml_text(inp: DesignInput) -> str:
    return yaml.safe_dump(inp.to_dict(), allow_unicode=True, sort_keys=False)


def load_config(path_or_text: str | Path, is_text: bool = False) -> DesignInput:
    text = str(path_or_text) if is_text else Path(path_or_text).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError("The config file must be a 'key: value' mapping")
    return DesignInput.from_dict(data)


def export_all(res, outdir: str | Path, mc=None, scan_rows=None, sweep_rows=None,
               sweep_param: str = "", png: bool = True, scan_axis: str | None = None) -> list[Path]:
    from . import plots
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    files = []

    def put(name, text):
        p = out / name
        p.write_text(text, encoding="utf-8")
        files.append(p)
    put("result.json", json_text(res, mc))
    put("pattern_cuts.csv", cuts_csv_text(res))
    put("excitation.csv", excitation_csv_text(res))
    put("config.yaml", config_yaml_text(res.inp))
    if scan_rows:
        put("scan.csv", rows_csv_text(scan_rows))
    if sweep_rows:
        put("sweep.csv", rows_csv_text(sweep_rows))
    if png:
        for name, fn in (("pattern_cuts.png", lambda p: plots.cuts(res, p)),
                         ("uv_map.png", lambda p: plots.uvmap(res, p)),
                         ("excitation.png", lambda p: plots.excitation(res, p))):
            p = out / name
            fn(p)
            if p.exists():
                files.append(p)
        if scan_rows:
            axis = scan_axis or ("az0" if res.inp.steer_mode == "az_el" else "theta0")
            plots.scan(scan_rows, out / "scan.png", axis, res.inp.steer_mode == "az_el")
            files.append(out / "scan.png")
        if sweep_rows:
            plots.sweep(sweep_rows, sweep_param, out / "sweep.png", res.inp.steer_mode == "az_el")
            files.append(out / "sweep.png")
        if mc:
            plots.montecarlo(mc, out / "montecarlo.png")
            files.append(out / "montecarlo.png")
    return files
