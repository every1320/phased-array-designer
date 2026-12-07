"""Element pattern models. power(θ, φ, f) is the power pattern normalized to a maximum of 1."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .config import C0, DesignInput
from .patch import PatchDesign, design_patch


class Element:
    name = "element"
    hemisphere = True   # If True, zero for θ > 90° (ground plane assumed)

    def power(self, theta: np.ndarray, phi: np.ndarray, f_ghz: float) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class Isotropic(Element):
    name = "isotropic"
    hemisphere = False

    def power(self, theta, phi, f_ghz):
        return np.ones(np.broadcast(theta, phi).shape)

    def describe(self):
        return "Isotropic (full space)"


class CosQ(Element):
    name = "cos"
    hemisphere = True

    def __init__(self, q: float):
        self.q = float(q)

    def power(self, theta, phi, f_ghz):
        c = np.cos(theta) * np.ones(np.broadcast(theta, phi).shape)
        return np.where(c > 0, np.clip(c, 0, None) ** self.q, 0.0)

    def describe(self):
        return f"cos^{self.q:g}(θ) power pattern"


class PatchElement(Element):
    """Patch pattern from two radiating slots (cavity model), infinite ground plane.

    With the E-plane along x (eplane='x'), the slot spacing Le is along x and the slot length W along y:
      |E|² ∝ [cos(k Le/2 · sinθcosφ) · sinc(k h/2 · sinθcosφ) · sinc(k W/2 · sinθsinφ)]²
             × (cos²φ + cos²θ · sin²φ)
    """

    name = "patch"
    hemisphere = True

    def __init__(self, design: PatchDesign, eplane: str = "x"):
        self.design = design
        self.eplane = eplane

    def power(self, theta, phi, f_ghz):
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        k = 2 * math.pi * f_ghz * 1e9 / C0
        W = self.design.W_mm * 1e-3
        Le = self.design.Le_mm * 1e-3
        h = self.design.h_mm * 1e-3
        st = np.sin(theta)
        if self.eplane == "x":
            ce, ch = np.cos(phi), np.sin(phi)
        else:
            ce, ch = np.sin(phi), -np.cos(phi)
        a = st * ce
        b = st * ch
        f = (np.cos(k * Le / 2 * a) * np.sinc(k * h / 2 * a / math.pi)
             * np.sinc(k * W / 2 * b / math.pi))
        pol = ce ** 2 + np.cos(theta) ** 2 * ch ** 2
        p = f ** 2 * pol
        return np.where(np.cos(theta) > 0, p, 0.0)

    def describe(self):
        d = self.design
        return f"Patch W {d.W_mm:.3f} × L {d.L_mm:.3f} mm (εr {d.er:g}, h {d.h_mm:g} mm, E-plane {self.eplane})"


# ----------------------------------------------------------------------
# External pattern files (CST ASCII / HFSS CSV / generic CSV)
# ----------------------------------------------------------------------
_HEADER_RE = re.compile(r'([^,\[\]"\t]+?)\s*\[([^\]]*)\]')
_SPLIT_RE = re.compile(r"[,\s;]+")


def _parse_floats(line: str) -> list[float] | None:
    toks = [t.strip('"\'') for t in _SPLIT_RE.split(line.strip()) if t.strip('"\'')]
    if not toks:
        return None
    try:
        return [float(t) for t in toks]
    except ValueError:
        return None


def load_pattern_file(path: str | Path, column: int | None = None
                      ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, str]:
    """Read a pattern file; return (θ [deg], φ [deg] or None, value grid [dB], name of the column used).

    The value column is assumed to be in dB (power). column is a 1-based column number.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    header = None
    rows = []
    for line in text:
        vals = _parse_floats(line)
        if vals is None:
            if header is None and re.search(r"theta", line, re.I):
                header = line
            continue
        rows.append(vals)
    if not rows:
        raise ValueError("No numeric data rows found")
    ncol = len(rows[0])
    data = np.array([r for r in rows if len(r) == ncol], dtype=float)
    names = [m.group(1).strip().strip('"') for m in _HEADER_RE.finditer(header)] if header else []
    if header and len(names) != ncol:
        alt = [t.strip().strip('"') for t in header.split(",")] if "," in header else []
        names = alt if len(alt) == ncol else []
    low = [n.lower() for n in names]
    i_th = next((i for i, n in enumerate(low) if n.startswith("theta")), 0)
    i_ph = next((i for i, n in enumerate(low) if n.startswith("phi")), None)
    if not names:
        i_ph = 1 if ncol >= 3 else None
    if column is not None:
        i_val = column - 1
        if not 0 <= i_val < ncol:
            raise ValueError(f"Value column {column} is out of range (1–{ncol})")
    else:
        keys = ("abs(dir", "abs(realized", "abs(gain", "gaintotal", "realizedgain", "dir", "gain", "db(")
        i_val = None
        for key in keys:
            i_val = next((i for i, n in enumerate(low) if key in n and i not in (i_th, i_ph)), None)
            if i_val is not None:
                break
        if i_val is None:
            i_val = 2 if i_ph is not None else 1
    if i_val in (i_th, i_ph):
        raise ValueError("The value column is the θ or φ column. Specify the value column number")
    used = names[i_val] if names else f"column {i_val + 1}"

    th = data[:, i_th]
    val = data[:, i_val]
    if i_ph is None:
        order = np.argsort(np.abs(th))
        tu, idx = np.unique(np.round(np.abs(th[order]), 6), return_index=True)
        return tu, None, val[order][idx], used
    ph = data[:, i_ph]
    neg = th < 0
    th = np.where(neg, -th, th)
    ph = np.where(neg, ph + 180.0, ph)
    ph = np.mod(ph, 360.0)
    ph = np.where(np.isclose(ph, 360.0), 0.0, ph)
    tq = np.round(th, 6)
    pq = np.round(ph, 6)
    tu = np.unique(tq)
    pu = np.unique(pq)
    grid = np.full((tu.size, pu.size), np.nan)
    it = np.searchsorted(tu, tq)
    ip = np.searchsorted(pu, pq)
    grid[it, ip] = val
    # θ = 0 (or 180) does not depend on φ: fill gaps with values at the same θ
    for r in range(tu.size):
        row = grid[r]
        if np.isnan(row).any() and (np.isclose(tu[r], 0.0) or np.isclose(tu[r], 180.0)):
            fill = np.nanmean(row) if np.isfinite(row).any() else np.nan
            grid[r] = np.where(np.isnan(row), fill, row)
    if np.isnan(grid).any():
        raise ValueError("A full θ × φ grid is required (some points are missing)")
    return tu, pu, grid, used


class FileElement(Element):
    name = "file"

    def __init__(self, path: str | Path, column: int | None = None):
        from scipy.interpolate import RegularGridInterpolator, interp1d
        self.path = str(path)
        th, ph, db, used = load_pattern_file(path, column)
        self.column_name = used
        mag = 10 ** ((db - np.nanmax(db)) / 20.0)
        self.theta_max = float(th.max())
        self.hemisphere = self.theta_max <= 90.0 + 1e-6
        thr = np.radians(th)
        self._th_lo = float(thr[0])
        if ph is None:
            self._f = interp1d(thr, mag, bounds_error=False, fill_value=0.0)
            self._mode = "1d"
        else:
            phr = np.radians(ph)
            phe = np.concatenate([phr, [phr[0] + 2 * math.pi]])
            mage = np.concatenate([mag, mag[:, :1]], axis=1)
            if phr[0] > 0:   # if φ does not start at 0, extend periodically at the front too
                phe = np.concatenate([[phr[-1] - 2 * math.pi], phe])
                mage = np.concatenate([mag[:, -1:], mage], axis=1)
            self._f = RegularGridInterpolator((thr, phe), mage, bounds_error=False, fill_value=0.0)
            self._phi0 = phe[0]
            self._mode = "2d"
        self.n_theta = th.size
        self.n_phi = 0 if ph is None else ph.size

    def power(self, theta, phi, f_ghz):
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        tc = np.clip(theta, self._th_lo, math.radians(self.theta_max))
        if self._mode == "1d":
            m = self._f(tc)
        else:
            p = np.mod(phi - self._phi0, 2 * math.pi) + self._phi0
            pts = np.stack([tc.ravel(), p.ravel()], axis=1)
            m = self._f(pts).reshape(theta.shape)
        m = np.where(theta <= math.radians(self.theta_max) + 1e-9, m, 0.0)
        return np.asarray(m, float) ** 2

    def describe(self):
        return f"File {Path(self.path).name} ({self.column_name}, θ {self.n_theta} pts × φ {self.n_phi} pts)"


def make_element(inp: DesignInput) -> Element:
    if inp.element == "isotropic":
        return Isotropic()
    if inp.element == "cos":
        return CosQ(inp.cos_q)
    if inp.element == "patch":
        return PatchElement(design_patch(inp.f0_ghz, inp.patch_er, inp.patch_h_mm), inp.patch_eplane)
    if inp.element == "file":
        return FileElement(inp.element_file, inp.element_file_column)
    raise ValueError(f"Unknown element model: {inp.element}")


def element_directivity_dbi(el: Element, f_ghz: float, res_deg: float = 0.5) -> float:
    th_max = math.pi / 2 if el.hemisphere else math.pi
    d = math.radians(res_deg)
    nt = int(math.ceil(th_max / d))
    npp = int(math.ceil(2 * math.pi / d))
    th = (np.arange(nt) + 0.5) * (th_max / nt)
    ph = np.arange(npp) * (2 * math.pi / npp)
    T, P = np.meshgrid(th, ph, indexing="ij")
    U = el.power(T, P, f_ghz)
    prad = np.sum(U * np.sin(T)) * (th_max / nt) * (2 * math.pi / npp)
    umax = float(np.max(U))
    return 10 * math.log10(4 * math.pi * umax / prad)
