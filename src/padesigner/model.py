"""Array model: excitation, far field, directivity, pattern cuts, (u, v) map, main-lobe region.

Far field   F(θ,φ) = AF(u,v) · E(θ,φ),  AF = Σ_m Σ_n W_mn · exp{jk[(x_m + off_n)u + y_n v]}
Directivity D = 4π |F(θ0,φ0)|² / ∫|F|² dΩ   (exact radiated-power method, mutual coupling not modeled)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import C0, DesignInput, resolve_spacing, validate
from .element import CosQ, Element, Isotropic, make_element
from .lattice import Lattice
from .steering import azel_to_uvw
from .taper import taper_1d

CHUNK = 65536          # directions evaluated per batch (memory limit)
MAX_INT_POINTS = 3_000_000   # max points for numeric directivity integration


def _vander_rows(t: np.ndarray, n: int, start: float) -> np.ndarray:
    """M[m, p] = exp(j t_p (start + m)),  m = 0..n-1 (row-contiguous memory, cumulative product)."""
    M = np.empty((n, t.size), dtype=complex)
    M[0] = np.exp(1j * t * start)
    if n > 1:
        z = np.exp(1j * t)
        for m in range(1, n):
            np.multiply(M[m - 1], z, out=M[m])
    return M


def _horner(t: np.ndarray, w: np.ndarray, start: float) -> np.ndarray:
    """Evaluate Σ_m w_m exp(j t (start + m)) with Horner's method (no matrix)."""
    z = np.exp(1j * t)
    acc = np.full(t.size, w[-1], dtype=complex)
    for m in range(w.size - 2, -1, -1):
        acc *= z
        acc += w[m]
    return acc * np.exp(1j * t * start)


@dataclass
class CutMetrics:
    peak_deg: float
    peak_lin: float
    psl_db: float          # peak sidelobe relative to the main lobe (positive if a grating lobe is larger)
    psl_deg: float         # position of the peak sidelobe
    hpbw_deg: float
    fnbw_deg: float
    i_left: int
    i_right: int


def cut_metrics(ang: np.ndarray, p: np.ndarray, target_deg: float) -> CutMetrics:
    """Metrics of a 1-D pattern cut. Main lobe = the local maximum nearest the target angle."""
    ang = np.asarray(ang, float)
    p = np.asarray(p, float)
    i = int(np.argmin(np.abs(ang - target_deg)))
    # hill-climb to the nearest local maximum
    while True:
        best = i
        if i > 0 and p[i - 1] > p[best]:
            best = i - 1
        if i < p.size - 1 and p[i + 1] > p[best]:
            best = i + 1
        if best == i:
            break
        i = best
    pk = p[i]
    left = i
    while left > 0 and p[left - 1] <= p[left]:
        left -= 1
    right = i
    while right < p.size - 1 and p[right + 1] <= p[right]:
        right += 1
    side = np.where(np.isfinite(p), p, -np.inf).copy()
    side[left:right + 1] = -np.inf
    j = int(np.argmax(side))
    if np.isfinite(side[j]) and side[j] > 0:
        psl, psl_ang = float(10 * np.log10(side[j] / pk)), float(ang[j])
    else:
        psl, psl_ang = -np.inf, math.nan
    # peak direction: parabolic interpolation in dB
    pa = ang[i]
    if 0 < i < p.size - 1 and p[i - 1] > 0 and p[i + 1] > 0:
        y0, y1, y2 = 10 * np.log10(p[i - 1:i + 2])
        den = y0 - 2 * y1 + y2
        if den < 0:
            pa = ang[i] + 0.5 * (y0 - y2) / den * (ang[i + 1] - ang[i])
    # half-power (-3.0103 dB) width
    half = 10 * math.log10(0.5)
    with np.errstate(divide="ignore"):
        pdb = 10 * np.log10(p / pk)
    hp = math.nan
    il = i
    while il > left and pdb[il] > half:
        il -= 1
    ir = i
    while ir < right and pdb[ir] > half:
        ir += 1
    if pdb[il] <= half and pdb[ir] <= half:
        tl = np.interp(half, [pdb[il], pdb[il + 1]], [ang[il], ang[il + 1]])
        tr = np.interp(half, [pdb[ir], pdb[ir - 1]], [ang[ir], ang[ir - 1]])
        hp = float(tr - tl)
    fn = float(ang[right] - ang[left]) if (left > 0 and right < p.size - 1) else math.nan
    return CutMetrics(float(pa), float(pk), psl, psl_ang, hp, fn, left, right)


class ArrayModel:
    """Builds the array geometry, excitation and element pattern from the inputs and computes patterns."""

    def __init__(self, inp: DesignInput, element: Element | None = None):
        errs = validate(inp)
        if errs:
            raise ValueError("\n".join(errs))
        self.inp = inp
        dx, dy, self.dx_auto, self.dy_auto = resolve_spacing(inp)
        self.dx_mm, self.dy_mm = dx, dy
        self.lat = Lattice(inp.nx, inp.ny, dx * 1e-3, dy * 1e-3, inp.effective_lattice())
        self.ax = taper_1d(inp.taper_x, inp.nx, inp.sll_x_db, inp.nbar_x)
        self.ay = taper_1d(inp.taper_y, inp.ny, inp.sll_y_db, inp.nbar_y)
        self.element = element if element is not None else make_element(inp)
        self.wx, self.wy = self.steering_weights(inp.theta0_deg, inp.phi0_deg, inp.f0_ghz)

    # ------------------------------------------------------------------
    @staticmethod
    def k(f_ghz: float) -> float:
        return 2 * math.pi * f_ghz * 1e9 / C0

    @staticmethod
    def uv(theta_deg: float, phi_deg: float) -> tuple[float, float]:
        t, p = math.radians(theta_deg), math.radians(phi_deg)
        return math.sin(t) * math.cos(p), math.sin(t) * math.sin(p)

    def steering_weights(self, theta_deg: float, phi_deg: float, f_ghz: float):
        k = self.k(f_ghz)
        u0, v0 = self.uv(theta_deg, phi_deg)
        lat = self.lat
        wx = self.ax * np.exp(-1j * k * lat.x * u0)
        wy = self.ay * np.exp(-1j * k * (lat.y * v0 + lat.off * u0))
        return wx, wy

    def weight_matrix(self) -> np.ndarray:
        """W[m, n] (nx x ny), m = x index, n = y index."""
        return np.outer(self.wx, self.wy)

    def aperture_mm(self) -> tuple[float, float]:
        return self.inp.nx * self.dx_mm, self.inp.ny * self.dy_mm

    def hpbw_estimate_rad(self, f_ghz: float | None = None) -> float:
        """Large-aperture half-power beamwidth estimate (used to pick resolutions)."""
        f = f_ghz or self.inp.f0_ghz
        lam = C0 / (f * 1e9)
        lx, ly = self.aperture_mm()
        L = max(lx, ly) * 1e-3
        return min(0.886 * lam / L, 1.5)

    # ------------------------------------------------------------------
    def af(self, u, v, f_ghz: float | None = None, W: np.ndarray | None = None) -> np.ndarray:
        f = f_ghz or self.inp.f0_ghz
        k = self.k(f)
        u = np.asarray(u, float).ravel()
        v = np.asarray(v, float).ravel()
        lat = self.lat
        cx, cy = (lat.nx - 1) / 2.0, (lat.ny - 1) / 2.0
        off = lat.off
        tri = bool(np.any(off != 0))
        out = np.empty(u.size, dtype=complex)
        off_e = off[0] if lat.ny > 0 else 0.0
        off_o = off[1] if lat.ny > 1 else 0.0
        for s in range(0, u.size, CHUNK):
            uu, vv = u[s:s + CHUNK], v[s:s + CHUNK]
            tx = k * lat.dx_m * uu
            ty = k * lat.dy_m * vv
            if W is None:
                ax = _horner(tx, self.wx, -cx)
                if not tri:
                    ay = _horner(ty, self.wy, -cy)
                else:
                    ay = _horner(2 * ty, self.wy[0::2], 0.0) * np.exp(1j * (k * off_e * uu - ty * cy))
                    if lat.ny > 1:
                        ay += (_horner(2 * ty, self.wy[1::2], 0.0)
                               * np.exp(1j * (k * off_o * uu + ty * (1.0 - cy))))
                out[s:s + CHUNK] = ax * ay
            else:
                A = _vander_rows(tx, lat.nx, -cx)          # (nx, P)
                B = _vander_rows(ty, lat.ny, -cy)          # (ny, P)
                if tri:
                    B[0::2] *= np.exp(1j * k * off_e * uu)
                    B[1::2] *= np.exp(1j * k * off_o * uu)
                out[s:s + CHUNK] = np.sum((W.T @ A) * B, axis=0)
        return out

    def power_tp(self, theta, phi, f_ghz=None, W=None) -> np.ndarray:
        """|F(θ,φ)|² (θ, φ in rad, any shape)."""
        f = f_ghz or self.inp.f0_ghz
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        shp = theta.shape
        t, p = theta.ravel(), phi.ravel()
        a = self.af(np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), f, W)
        return (np.abs(a) ** 2 * self.element.power(t, p, f)).reshape(shp)

    def power_uv(self, u, v, f_ghz=None, W=None) -> np.ndarray:
        """|F|² over the forward hemisphere in (u, v). NaN outside visible space."""
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        shp = np.broadcast(u, v).shape
        u, v = np.broadcast_arrays(u, v)
        r = np.hypot(u, v)
        vis = r <= 1.0
        out = np.full(shp, np.nan)
        th = np.arcsin(np.clip(r[vis], 0, 1))
        ph = np.arctan2(v[vis], u[vis])
        out[vis] = self.power_tp(th, ph, f_ghz, W)
        return out

    # ------------------------------------------------------------------
    def auto_res_deg(self, f_ghz=None) -> float:
        return float(np.clip(math.degrees(self.hpbw_estimate_rad(f_ghz)) / 15.0, 0.02, 1.0))

    def has_exact_power(self) -> bool:
        """Use the exact method (autocorrelation + Fourier-Bessel expansion) for every element model."""
        return True

    def _harmonic_table(self, f_ghz: float, rho_u: np.ndarray, psi_needed: bool):
        """Expand the element pattern in a Fourier series in φ and compute I_n(ρ) = ∫ a_n(θ) J_n(kρ sinθ) sinθ dθ.

        E(θ,φ) = Σ_n a_n(θ) e^{jnφ}  →  K(Δ) = 2π Σ_n j^n e^{jnψ} I_n(|Δ|)
        """
        from scipy.special import jv
        k = self.k(f_ghz)
        th_max = math.pi / 2 if self.element.hemisphere else math.pi
        rmax = float(np.max(rho_u)) if rho_u.size else 0.0
        nodes = int(80 + 0.75 * k * rmax * (th_max / (math.pi / 2)))
        xg, wg = np.polynomial.legendre.leggauss(nodes)
        th = (xg + 1) * (th_max / 2)
        wt = wg * (th_max / 2) * np.sin(th)
        if isinstance(self.element, (Isotropic, CosQ)):
            ns = np.array([0])
            A = self.element.power(th, np.zeros_like(th), f_ghz)[None, :].astype(complex)
        else:
            nphi = 128
            ph = np.arange(nphi) * (2 * math.pi / nphi)
            T, P = np.meshgrid(th, ph, indexing="ij")
            E = self.element.power(T, P, f_ghz)
            Fc = np.fft.fft(E, axis=1) / nphi
            nidx = np.fft.fftfreq(nphi, 1.0 / nphi).astype(int)
            amp = np.max(np.abs(Fc), axis=0)
            keep = amp > 1e-9 * amp.max()
            ns = nidx[keep]
            A = Fc[:, keep].T                     # (n_harm, n_th)
        st = np.sin(th)
        lam = C0 / (f_ghz * 1e9)
        use_table = rho_u.size * nodes > 4_000_000
        grid = np.arange(0.0, rmax + lam / 16, lam / 32) if use_table else rho_u
        I = np.empty((ns.size, grid.size), dtype=complex)
        n_abs = np.unique(np.abs(ns))
        for s0 in range(0, grid.size, 1024):
            X = k * np.outer(grid[s0:s0 + 1024], st)           # (r, n_th)
            for na in n_abs:
                Jn = jv(int(na), X)                             # J_{-n} = (-1)^n J_n
                for i in np.nonzero(np.abs(ns) == na)[0]:
                    sign = (-1.0) ** int(na) if ns[i] < 0 else 1.0
                    I[i, s0:s0 + 1024] = sign * (Jn @ (A[i] * wt))
        if use_table:
            from scipy.interpolate import CubicSpline
            I = np.stack([CubicSpline(grid, I[i].real)(rho_u) + 1j * CubicSpline(grid, I[i].imag)(rho_u)
                          for i in range(ns.size)])
        return ns, I

    def _prad_exact(self, f_ghz: float, W: np.ndarray | None) -> float:
        """∫|F|² dΩ = Σ_Δ C(Δ) K(Δ),  C = excitation autocorrelation (FFT)."""
        Wm = self.weight_matrix() if W is None else W
        lat = self.lat
        if bool(np.any(lat.off != 0)):
            G = np.zeros((2 * lat.nx, lat.ny), dtype=complex)
            for n in range(lat.ny):
                G[(n % 2)::2, n][:lat.nx] = Wm[:, n]
            sx, sy = lat.dx_m / 2.0, lat.dy_m
        else:
            G = Wm
            sx, sy = lat.dx_m, lat.dy_m
        gx, gy = G.shape
        mx, my = 2 * gx - 1, 2 * gy - 1
        F = np.fft.fft2(G, s=(mx, my))
        C = np.fft.ifft2(np.abs(F) ** 2)
        ix = np.arange(mx)
        iy = np.arange(my)
        dxv = (np.where(ix < gx, ix, ix - mx) * sx)[:, None] * np.ones((1, my))
        dyv = (np.where(iy < gy, iy, iy - my) * sy)[None, :] * np.ones((mx, 1))
        mask = np.abs(C) > 1e-15 * np.abs(C).max()
        dxs, dys, Cs = dxv[mask], dyv[mask], C[mask]
        rho = np.hypot(dxs, dys)
        if isinstance(self.element, Isotropic):
            K = 4 * math.pi * np.sinc(self.k(f_ghz) * rho / math.pi)
            return float(np.real(np.sum(Cs * K)))
        rq = np.round(rho, 12)
        rho_u, inv = np.unique(rq, return_inverse=True)
        key = (round(f_ghz, 9), rho_u.size, round(float(rho_u.sum()), 9))
        cache = self.__dict__.setdefault("_ktab_cache", {})
        if key not in cache:
            cache.clear()
            cache[key] = self._harmonic_table(f_ghz, rho_u, True)
        ns, I = cache[key]
        psi = np.arctan2(dys, dxs)
        K = np.zeros(rho.size, dtype=complex)
        for i, n in enumerate(ns):
            K += (1j ** int(n)) * np.exp(1j * n * psi) * I[i, inv]
        return float(np.real(np.sum(Cs * 2 * math.pi * K)))

    def radiated_power(self, f_ghz=None, W=None, res_deg=None, method: str = "auto"
                       ) -> tuple[float, float]:
        """∫|F|² dΩ and the integration resolution used [deg] (0 for the exact method).

        method: "auto" (exact: autocorrelation + Fourier-Bessel), "numeric" (midpoint-rule integration, for validation)
        """
        f = f_ghz or self.inp.f0_ghz
        if method == "auto":
            return self._prad_exact(f, W), 0.0
        res = res_deg or self.auto_res_deg(f_ghz)
        th_max = math.pi / 2 if self.element.hemisphere else math.pi
        span_deg = math.degrees(th_max)
        # limit the number of points
        n_pts = (span_deg / res) * (360.0 / res)
        if n_pts > MAX_INT_POINTS:
            res = math.sqrt(span_deg * 360.0 / MAX_INT_POINTS)
        nt = int(math.ceil(span_deg / res))
        npp = int(math.ceil(360.0 / res))
        dth = th_max / nt
        dph = 2 * math.pi / npp
        th = (np.arange(nt) + 0.5) * dth
        ph = np.arange(npp) * dph
        rows = max(1, 400_000 // npp)
        total = 0.0
        for i in range(0, nt, rows):
            T, P = np.meshgrid(th[i:i + rows], ph, indexing="ij")
            U = self.power_tp(T, P, f_ghz, W)
            total += float(np.sum(U * np.sin(T)))
        return total * dth * dph, res

    def directivity_dbi(self, theta_deg=None, phi_deg=None, f_ghz=None, W=None, res_deg=None,
                        prad: float | None = None) -> float:
        th = self.inp.theta0_deg if theta_deg is None else theta_deg
        ph = self.inp.phi0_deg if phi_deg is None else phi_deg
        if prad is None:
            prad, _ = self.radiated_power(f_ghz, W, res_deg)
        u0 = float(self.power_tp(math.radians(th), math.radians(ph), f_ghz, W))
        if u0 <= 0:
            return -math.inf
        return 10 * math.log10(4 * math.pi * u0 / prad)

    # ------------------------------------------------------------------
    def cut_step_deg(self, f_ghz=None) -> float:
        return float(np.clip(math.degrees(self.hpbw_estimate_rad(f_ghz)) / 40.0, 0.005, 0.1))

    def cut_scan_plane(self, f_ghz=None, W=None, step_deg=None):
        """Cut in the φ0 plane: angle -90..90 (negative = toward φ0+180°)."""
        step = step_deg or self.cut_step_deg(f_ghz)
        ang = np.arange(-90.0, 90.0 + step / 2, step)
        ph0 = math.radians(self.inp.phi0_deg)
        th = np.radians(np.abs(ang))
        ph = np.where(ang >= 0, ph0, ph0 + math.pi)
        return ang, self.power_tp(th, ph, f_ghz, W)

    def cut_cross(self, f_ghz=None, W=None, step_deg=None):
        """Great-circle cut through the beam, orthogonal to the scan plane: angle from the beam -90..90."""
        step = step_deg or self.cut_step_deg(f_ghz)
        ang = np.arange(-90.0, 90.0 + step / 2, step)
        t0, p0 = math.radians(self.inp.theta0_deg), math.radians(self.inp.phi0_deg)
        b = np.array([math.sin(t0) * math.cos(p0), math.sin(t0) * math.sin(p0), math.cos(t0)])
        n = np.array([-math.sin(p0), math.cos(p0), 0.0])
        t = np.radians(ang)[:, None]
        r = b[None, :] * np.cos(t) + n[None, :] * np.sin(t)
        th = np.arccos(np.clip(r[:, 2], -1, 1))
        ph = np.arctan2(r[:, 1], r[:, 0])
        return ang, self.power_tp(th, ph, f_ghz, W)

    def _cut_azel(self, kind: str, f_ghz=None, W=None, step_deg=None):
        step = step_deg or self.cut_step_deg(f_ghz)
        ang = np.arange(-90.0, 90.0 + step / 2, step)
        if kind == "az":
            u, v, w = azel_to_uvw(ang, self.inp.el0_deg, self.inp.azel_conv)
        else:
            u, v, w = azel_to_uvw(self.inp.az0_deg, ang, self.inp.azel_conv)
        th = np.arccos(np.clip(w, -1.0, 1.0))
        ph = np.arctan2(v, u)
        return ang, self.power_tp(th, ph, f_ghz, W)

    def cut_azimuth(self, f_ghz=None, W=None, step_deg=None):
        """Azimuth cut: El fixed at El0, Az -90..90."""
        return self._cut_azel("az", f_ghz, W, step_deg)

    def cut_elevation(self, f_ghz=None, W=None, step_deg=None):
        """Elevation cut: Az fixed at Az0, El -90..90."""
        return self._cut_azel("el", f_ghz, W, step_deg)

    # ------------------------------------------------------------------
    def uv_step(self, f_ghz=None, max_n: int = 801) -> float:
        step = float(np.clip(self.hpbw_estimate_rad(f_ghz) / 8.0, 0.002, 0.02))
        n = int(math.ceil(2.0 / step)) + 1
        if n > max_n:
            step = 2.0 / (max_n - 1)
        return step

    def uv_map(self, f_ghz=None, W=None, step=None, max_n: int = 801):
        st = step or self.uv_step(f_ghz, max_n)
        g = np.arange(-1.0, 1.0 + st / 2, st)
        U, V = np.meshgrid(g, g, indexing="xy")
        return g, self.power_uv(U, V, f_ghz, W)

    def find_peak_uv(self, u0, v0, f_ghz=None, W=None, half=None, n=41):
        """Find the peak near (u0, v0) (grid search + parabolic interpolation)."""
        h = half if half is not None else max(self.hpbw_estimate_rad(f_ghz) * 0.75, 0.003)
        for _ in range(3):
            g = np.linspace(-h, h, n)
            U, V = np.meshgrid(u0 + g, v0 + g, indexing="xy")
            P = self.power_uv(U, V, f_ghz, W)
            Pm = np.where(np.isfinite(P), P, -np.inf)
            iv, iu = np.unravel_index(int(np.argmax(Pm)), Pm.shape)
            edge = iu in (0, n - 1) or iv in (0, n - 1)
            u0, v0 = U[iv, iu], V[iv, iu]
            if not edge:
                break
        step = g[1] - g[0]
        L = 10 * np.log10(np.clip(Pm, 1e-300, None))

        def parab(a, b, c):
            den = a - 2 * b + c
            return 0.5 * (a - c) / den if den < 0 else 0.0
        if 0 < iu < n - 1:
            u0 += np.clip(parab(L[iv, iu - 1], L[iv, iu], L[iv, iu + 1]), -1, 1) * step
        if 0 < iv < n - 1:
            v0 += np.clip(parab(L[iv - 1, iu], L[iv, iu], L[iv + 1, iu]), -1, 1) * step
        pk = float(self.power_uv(np.array([u0]), np.array([v0]), f_ghz, W)[0])
        return float(u0), float(v0), pk

    def mainlobe_rays(self, up, vp, f_ghz=None, W=None, n_rays: int = 180):
        """Distance r(α) from the beam peak, along radial rays, to the first minimum (null)."""
        hp = self.hpbw_estimate_rad(f_ghz)
        dr = hp / 40.0
        rmax = min(12.0 * hp, 2.0)
        r = np.arange(dr, rmax + dr / 2, dr)
        al = np.linspace(0, 2 * math.pi, n_rays, endpoint=False)
        U = up + np.outer(np.cos(al), r)
        V = vp + np.outer(np.sin(al), r)
        P = self.power_uv(U, V, f_ghz, W)
        rb = np.empty(n_rays)
        for i in range(n_rays):
            row = P[i]
            fin = np.isfinite(row)
            lim = int(np.argmin(fin)) if not fin.all() else row.size
            j = 0
            while j < lim - 1 and row[j + 1] <= row[j]:
                j += 1
            if lim < row.size and j == lim - 1:
                # reached the edge of visible space (horizon) before any null: main lobe all the way to the horizon
                rb[i] = 4.0
            else:
                rb[i] = r[j]
        return al, rb

    @staticmethod
    def in_mainlobe(u, v, up, vp, al, rb) -> np.ndarray:
        du, dv = u - up, v - vp
        a = np.mod(np.arctan2(dv, du), 2 * math.pi)
        rr = np.hypot(du, dv)
        lim = np.interp(a, np.concatenate([al, [2 * math.pi]]), np.concatenate([rb, rb[:1]]))
        return rr < lim
