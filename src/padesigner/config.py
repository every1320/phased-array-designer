"""Design inputs: definition, validation and automatic element spacing."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

from .steering import AZEL_CONVS, azel_to_thetaphi, clean, thetaphi_to_azel

C0 = 299_792_458.0  # speed of light in vacuum [m/s]

TAPERS = ("uniform", "chebyshev", "taylor")
ELEMENTS = ("isotropic", "cos", "patch", "file")
LATTICES = ("rect", "tri")
STEER_MODES = ("theta_phi", "az_el")
THETA_PHI_KEYS = ("theta0_deg", "phi0_deg")
AZ_EL_KEYS = ("az0_deg", "el0_deg")
EPLANES = ("x", "y")

MAX_ELEMENTS_PER_AXIS = 256
MAX_ELEMENTS_TOTAL = 16384


def _infer_steer_mode(data: dict) -> str | None:
    """Pick the steering input mode from whether θ0/φ0 or Az0/El0 was given."""
    tp = any(k in data for k in THETA_PHI_KEYS)
    ae = any(k in data for k in AZ_EL_KEYS)
    if tp and ae:
        raise ValueError("θ0/φ0 and Az0/El0 cannot be given together. Use one pair or set steer_mode")
    if ae:
        return "az_el"
    if tp:
        return "theta_phi"
    return None


def wavelength_mm(f_ghz: float) -> float:
    return C0 / (f_ghz * 1e9) * 1e3


@dataclass
class DesignInput:
    """Quick-design inputs. Lengths in mm, angles in deg, frequencies in GHz."""

    # Required
    f0_ghz: float = 27.0
    nx: int = 8
    ny: int = 8
    dx_mm: float | None = None          # None = automatic (largest spacing with no grating lobe)
    dy_mm: float | None = None
    scan_max_deg: float = 60.0
    theta0_deg: float = 0.0             # steering angle from broadside (+z)
    phi0_deg: float = 0.0               # steering azimuth from the +x axis
    # Steering input mode: theta_phi = enter θ0/φ0, az_el = enter Az0/El0 (θ0/φ0 computed)
    steer_mode: str = "theta_phi"
    az0_deg: float = 0.0                # Azimuth (x axis = Nx direction = horizontal)
    el0_deg: float = 0.0                # Elevation (y axis = Ny direction = vertical)
    azel_conv: str = "A"                # Az/El definition (see steering.py)
    taper_x: str = "uniform"
    sll_x_db: float = 25.0
    nbar_x: int = 4
    taper_y: str = "uniform"
    sll_y_db: float = 25.0
    nbar_y: int = 4
    # Band (optional)
    fmin_ghz: float | None = None
    fmax_ghz: float | None = None
    # Element
    element: str = "cos"
    cos_q: float = 1.2
    patch_er: float = 3.0
    patch_h_mm: float = 0.25
    patch_eplane: str = "x"             # patch resonant (E-plane) direction
    element_file: str | None = None
    element_file_column: int | None = None   # value column number (1-based). None = automatic
    # Lattice and losses
    lattice: str = "rect"
    efficiency_pct: float = 100.0
    feed_loss_db: float = 0.0
    # Manufacturing errors (Monte Carlo)
    sigma_phase_deg: float = 0.0
    sigma_amp_db: float = 0.0
    mc_trials: int = 300
    seed: int = 1

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self._sync_steering()

    def _sync_steering(self) -> None:
        """Keep θ0/φ0 and Az0/El0 consistent for the input mode (validate reports invalid values)."""
        if self.azel_conv not in AZEL_CONVS:
            return
        try:
            if self.steer_mode == "az_el":
                az, el = float(self.az0_deg), float(self.el0_deg)
                if math.isfinite(az) and math.isfinite(el) and abs(az) < 90.0 and abs(el) < 90.0:
                    th, ph = azel_to_thetaphi(az, el, self.azel_conv)
                    self.theta0_deg, self.phi0_deg = clean(th), clean(ph)
            elif self.steer_mode == "theta_phi":
                th, ph = float(self.theta0_deg), float(self.phi0_deg)
                if math.isfinite(th) and math.isfinite(ph) and 0.0 <= th < 90.0:
                    az, el = thetaphi_to_azel(th, ph, self.azel_conv)
                    self.az0_deg, self.el0_deg = clean(az), clean(el)
        except (TypeError, ValueError):
            pass

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DesignInput:
        names = {f.name: f for f in fields(cls)}
        unknown = sorted(set(data) - set(names))
        if unknown:
            raise ValueError(f"Unknown input keys: {', '.join(unknown)}")
        if "steer_mode" not in data:
            data = dict(data)
            data["steer_mode"] = _infer_steer_mode(data) or "theta_phi"
        kwargs: dict[str, Any] = {}
        defaults = cls()
        for key, val in data.items():
            ref = getattr(defaults, key)
            if val is None:
                kwargs[key] = None
                continue
            if key in ("nx", "ny", "nbar_x", "nbar_y", "mc_trials", "seed", "element_file_column"):
                if isinstance(val, float) and not val.is_integer():
                    raise ValueError(f"{key} must be an integer: {val}")
                kwargs[key] = int(val)
            elif isinstance(ref, str) or key in ("element_file",):
                kwargs[key] = str(val)
            else:
                kwargs[key] = float(val)
        return cls(**kwargs)

    def replace(self, **changes) -> DesignInput:
        """New input with some values changed. Changing θ0/φ0 selects theta_phi; changing Az0/El0 selects az_el."""
        if "steer_mode" not in changes:
            mode = _infer_steer_mode(changes)
            if mode is not None:
                changes = {**changes, "steer_mode": mode}
        d = self.to_dict()
        d.update(changes)
        return DesignInput.from_dict(d)

    # ------------------------------------------------------------------
    @property
    def f_high_ghz(self) -> float:
        """Frequency used for grating-lobe checks (band upper edge, else f0)."""
        return self.fmax_ghz if self.fmax_ghz is not None else self.f0_ghz

    def effective_lattice(self) -> str:
        """Linear (1-D) arrays are treated as rectangular lattices."""
        if self.nx == 1 or self.ny == 1:
            return "rect"
        return self.lattice


def auto_spacing_mm(f_ghz: float, scan_max_deg: float, lattice: str) -> tuple[float, float]:
    """Largest spacing with no grating lobe (rounded down to 0.001 mm).

    Rectangular lattice: d = lambda / (1 + sin(theta_max))
    Equilateral triangular lattice (row offset dx/2, row pitch dy = dx*sqrt(3)/2): dx = 2*lambda / (sqrt(3) * (1 + sin(theta_max)))
    """
    lam = wavelength_mm(f_ghz)
    s = math.sin(math.radians(scan_max_deg))
    if lattice == "tri":
        dx = 2.0 * lam / (math.sqrt(3.0) * (1.0 + s))
        dy = dx * math.sqrt(3.0) / 2.0
    else:
        dx = dy = lam / (1.0 + s)
    floor = lambda v: math.floor(v * 1000.0 + 1e-9) / 1000.0  # noqa: E731
    return floor(dx), floor(dy)


def resolve_spacing(inp: DesignInput) -> tuple[float, float, bool, bool]:
    """Spacing (dx, dy) [mm] to use, and whether each was computed automatically."""
    adx, ady = auto_spacing_mm(inp.f_high_ghz, inp.scan_max_deg, inp.effective_lattice())
    dx = inp.dx_mm if inp.dx_mm is not None else adx
    dy = inp.dy_mm if inp.dy_mm is not None else ady
    return dx, dy, inp.dx_mm is None, inp.dy_mm is None


def validate(inp: DesignInput) -> list[str]:
    """List of input errors (empty if valid)."""
    e: list[str] = []

    def rng(name, val, lo, hi, unit=""):
        if val is None or not math.isfinite(val) or val < lo or val > hi:
            e.append(f"{name} must be in {lo}–{hi}{unit} (got: {val})")

    rng("Center frequency f0", inp.f0_ghz, 0.1, 1000.0, " GHz")
    if inp.fmin_ghz is not None or inp.fmax_ghz is not None:
        if inp.fmin_ghz is None or inp.fmax_ghz is None:
            e.append("A band needs both fmin and fmax")
        else:
            rng("fmin", inp.fmin_ghz, 0.1, 1000.0, " GHz")
            rng("fmax", inp.fmax_ghz, 0.1, 1000.0, " GHz")
            if inp.fmin_ghz >= inp.fmax_ghz:
                e.append("fmin must be less than fmax")
            elif not (inp.fmin_ghz <= inp.f0_ghz <= inp.fmax_ghz):
                e.append("f0 must lie within fmin–fmax")
    for name, n in (("Nx", inp.nx), ("Ny", inp.ny)):
        if not isinstance(n, int) or n < 1 or n > MAX_ELEMENTS_PER_AXIS:
            e.append(f"{name} must be an integer in 1–{MAX_ELEMENTS_PER_AXIS} (got: {n})")
    if isinstance(inp.nx, int) and isinstance(inp.ny, int) and inp.nx * inp.ny > MAX_ELEMENTS_TOTAL:
        e.append(f"Total element count must be at most {MAX_ELEMENTS_TOTAL}")
    if isinstance(inp.nx, int) and isinstance(inp.ny, int) and inp.nx * inp.ny < 2:
        e.append("At least 2 elements are required")
    for name, d in (("dx", inp.dx_mm), ("dy", inp.dy_mm)):
        if d is not None and (not math.isfinite(d) or d <= 0 or d > 1e4):
            e.append(f"{name} must be greater than 0 (got: {d})")
    rng("Max scan angle", inp.scan_max_deg, 0.0, 89.0, "°")
    if inp.steer_mode not in STEER_MODES:
        e.append(f"steer_mode must be one of {STEER_MODES} (got: {inp.steer_mode})")
    if inp.azel_conv not in AZEL_CONVS:
        e.append(f"azel_conv must be one of {AZEL_CONVS} (got: {inp.azel_conv})")
    if inp.steer_mode == "az_el":
        rng("Azimuth Az0", inp.az0_deg, -89.0, 89.0, "°")
        rng("Elevation El0", inp.el0_deg, -89.0, 89.0, "°")
        if not e and inp.theta0_deg > 89.0 + 1e-9:
            e.append(f"Az0 {inp.az0_deg:g}°, El0 {inp.el0_deg:g}° is {inp.theta0_deg:.2f}° from broadside, "
                     f"which exceeds 89°. Reduce one of the two angles")
    else:
        rng("Steering angle θ0", inp.theta0_deg, 0.0, 89.0, "°")
        rng("Steering azimuth φ0", inp.phi0_deg, -360.0, 360.0, "°")
    for ax in ("x", "y"):
        kind = getattr(inp, f"taper_{ax}")
        if kind not in TAPERS:
            e.append(f"taper_{ax} must be one of {TAPERS} (got: {kind})")
        elif kind != "uniform":
            rng(f"{ax}-axis SLL", getattr(inp, f"sll_{ax}_db"), 13.0, 80.0, " dB")
            if kind == "taylor":
                nb = getattr(inp, f"nbar_{ax}")
                if not isinstance(nb, int) or nb < 2 or nb > 20:
                    e.append(f"{ax}-axis Taylor n̄ must be an integer in 2–20 (got: {nb})")
    if inp.element not in ELEMENTS:
        e.append(f"element must be one of {ELEMENTS} (got: {inp.element})")
    if inp.element == "cos":
        rng("cos exponent q", inp.cos_q, 0.0, 20.0)
    if inp.element == "patch":
        rng("Substrate εr", inp.patch_er, 1.0, 30.0)
        rng("Substrate thickness h", inp.patch_h_mm, 1e-3, 100.0, " mm")
        if inp.patch_eplane not in EPLANES:
            e.append("patch_eplane must be 'x' or 'y'")
    if inp.element == "file" and not inp.element_file:
        e.append("element=file requires an element pattern file path")
    if inp.lattice not in LATTICES:
        e.append(f"lattice must be one of {LATTICES} (got: {inp.lattice})")
    rng("Radiation efficiency", inp.efficiency_pct, 1.0, 100.0, " %")
    rng("Feed loss", inp.feed_loss_db, 0.0, 60.0, " dB")
    rng("Phase error σφ", inp.sigma_phase_deg, 0.0, 180.0, "°")
    rng("Amplitude error σA", inp.sigma_amp_db, 0.0, 20.0, " dB")
    if not isinstance(inp.mc_trials, int) or inp.mc_trials < 10 or inp.mc_trials > 20000:
        e.append(f"Monte Carlo trials must be in 10–20000 (got: {inp.mc_trials})")
    return e
