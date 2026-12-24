"""Point-spread-function models for electron-beam lithography.

Units are nanometres throughout the package.  A PSF is the expected
deposited-energy density per unit dose, normalised to unit integral over R^2.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import integrate, special


_GL4_NODES, _GL4_WEIGHTS = np.polynomial.legendre.leggauss(4)
_GL4_OFFSETS = 0.5 * _GL4_NODES  # in [-0.5, 0.5] pixel units
_GL4_W = 0.5 * _GL4_WEIGHTS  # sums to 1.0


def pixel_integrated_kernel(
    psf_or_radial,
    dy_nm: np.ndarray,
    dx_nm_arr: np.ndarray,
    dx_nm: float,
    *,
    near_radius_px: int | None = None,
) -> np.ndarray:
    """Evaluate 2D discrete PSF kernel integrated over each pixel cell [x-dx/2, x+dx/2] x [y-dx/2, y+dx/2].

    Uses closed-form separable 2D `erf` cell integration for `DoubleGaussian`, and
    4x4 Gauss-Legendre sub-pixel quadrature in the steep near-field core for arbitrary
    radial callables (preserving energy conservation when `dx_nm >= alpha_nm`).
    """
    dy = np.asarray(dy_nm, dtype=float)
    dx_v = np.asarray(dx_nm_arr, dtype=float)
    pitch = float(dx_nm)
    half = 0.5 * pitch

    if isinstance(psf_or_radial, DoubleGaussian):
        a, b, e = psf_or_radial.alpha_nm, psf_or_radial.beta_nm, psf_or_radial.eta
        # Separable 1D erf integrals over [c - dx/2, c + dx/2]
        if dy.ndim == 1 and dx_v.ndim == 1:
            ex_f = 0.5 * (special.erf((dx_v + half) / a) - special.erf((dx_v - half) / a))
            ey_f = 0.5 * (special.erf((dy + half) / a) - special.erf((dy - half) / a))
            ex_b = 0.5 * (special.erf((dx_v + half) / b) - special.erf((dx_v - half) / b))
            ey_b = 0.5 * (special.erf((dy + half) / b) - special.erf((dy - half) / b))
            return (np.outer(ey_f, ex_f) + e * np.outer(ey_b, ex_b)) / (1.0 + e)
        ex_f = 0.5 * (special.erf((dx_v + half) / a) - special.erf((dx_v - half) / a))
        ey_f = 0.5 * (special.erf((dy + half) / a) - special.erf((dy - half) / a))
        ex_b = 0.5 * (special.erf((dx_v + half) / b) - special.erf((dx_v - half) / b))
        ey_b = 0.5 * (special.erf((dy + half) / b) - special.erf((dy - half) / b))
        return (ex_f * ey_f + e * ex_b * ey_b) / (1.0 + e)

    radial_fn = psf_or_radial.radial if hasattr(psf_or_radial, "radial") else psf_or_radial
    if dy.ndim == 1 and dx_v.ndim == 1:
        xx, yy = np.meshgrid(dx_v, dy)
    else:
        xx, yy = dx_v, dy

    rr = np.hypot(xx, yy)
    out = np.asarray(radial_fn(rr), dtype=float) * (pitch**2)

    if near_radius_px is None:
        near_nm = max(40.0, 2.5 * pitch)
    else:
        near_nm = float(near_radius_px) * pitch
    near_mask = (np.abs(xx) <= near_nm + 1e-9) & (np.abs(yy) <= near_nm + 1e-9)
    if np.any(near_mask):
        xn = xx[near_mask]
        yn = yy[near_mask]
        ox = _GL4_OFFSETS * pitch
        oy = _GL4_OFFSETS * pitch
        acc = np.zeros_like(xn, dtype=float)
        for qy_i in range(4):
            yq = yn + oy[qy_i]
            wy = _GL4_W[qy_i]
            for qx_i in range(4):
                xq = xn + ox[qx_i]
                wx = _GL4_W[qx_i]
                acc += (wy * wx) * np.asarray(radial_fn(np.hypot(xq, yq)), dtype=float)
        out[near_mask] = acc * (pitch**2)
    return out


def analytic_gaussian_rect_energy(
    xx_nm: np.ndarray,
    yy_nm: np.ndarray,
    rect_nm: tuple[float, float, float, float],
    sigma_nm: float,
) -> np.ndarray:
    """Exact 2D integral of 1/(pi*sigma^2)*exp(-r^2/sigma^2) over [x0, x1] x [y0, y1]."""
    x0, x1, y0, y1 = rect_nm
    ex = 0.5 * (special.erf((xx_nm - x0) / sigma_nm) - special.erf((xx_nm - x1) / sigma_nm))
    ey = 0.5 * (special.erf((yy_nm - y0) / sigma_nm) - special.erf((yy_nm - y1) / sigma_nm))
    return ex * ey


@dataclass(frozen=True)
class DoubleGaussian:
    """Classic two-Gaussian PSF: forward scatter (alpha) + backscatter (beta).

    f(r) = 1/(pi*(1+eta)) * [exp(-r^2/alpha^2)/alpha^2
                              + eta*exp(-r^2/beta^2)/beta^2]
    """

    alpha_nm: float
    beta_nm: float
    eta: float

    def radial(self, r_nm: np.ndarray) -> np.ndarray:
        r = np.asarray(r_nm, dtype=float)
        a, b, e = self.alpha_nm, self.beta_nm, self.eta
        return (
            np.exp(-(r / a) ** 2) / a**2 + e * np.exp(-(r / b) ** 2) / b**2
        ) / (np.pi * (1.0 + e))

    def kernel(self, shape: tuple[int, int], dx_nm: float, *, pixel_integrate: bool = True) -> np.ndarray:
        """FFT-ordered discrete convolution kernel (pixel-integrated by default; no truncation renorm)."""
        ny, nx = shape
        y = np.where(np.arange(ny) <= ny // 2, np.arange(ny), np.arange(ny) - ny) * dx_nm
        x = np.where(np.arange(nx) <= nx // 2, np.arange(nx), np.arange(nx) - nx) * dx_nm
        if pixel_integrate:
            return pixel_integrated_kernel(self, y, x, dx_nm)
        xx, yy = np.meshgrid(x, y)
        return self.radial(np.hypot(xx, yy)) * dx_nm**2

    def analytic_rect_energy(
        self,
        xx_nm: np.ndarray,
        yy_nm: np.ndarray,
        rect_nm: tuple[float, float, float, float],
        dose: float = 1.0,
    ) -> np.ndarray:
        """Closed-form exact open-space energy from a uniform-dose rectangle [x0, x1] x [y0, y1]."""
        fwd = analytic_gaussian_rect_energy(xx_nm, yy_nm, rect_nm, self.alpha_nm)
        back = analytic_gaussian_rect_energy(xx_nm, yy_nm, rect_nm, self.beta_nm)
        return dose * (fwd + self.eta * back) / (1.0 + self.eta)


@dataclass(frozen=True)
class TripleGaussian:
    """Double Gaussian plus a mid-range stretched-exponential tail (urpec v2 form)."""

    alpha_nm: float
    beta_nm: float
    gamma_nm: float
    eta: float
    nu: float

    def radial(self, r_nm: np.ndarray) -> np.ndarray:
        r = np.asarray(r_nm, dtype=float)
        a, b, g, e, nu = self.alpha_nm, self.beta_nm, self.gamma_nm, self.eta, self.nu
        fwd = np.exp(-(r / a) ** 2) / (np.pi * a**2)
        back = e * np.exp(-(r / b) ** 2) / (np.pi * b**2)
        # Exact integral over R^2 of exp(-sqrt(r/g)):
        # let u = sqrt(r/g), r = g*u^2, dr = 2*g*u du -> 4*pi*g^2 * int_0^inf u^3 exp(-u) du = 24*pi*g^2
        tail = nu * np.exp(-np.sqrt(r / g)) / (24.0 * np.pi * g**2)
        return (fwd + back + tail) / (1.0 + e + nu)

    kernel = DoubleGaussian.kernel


@dataclass(frozen=True)
class PowerGaussianPSF:
    """Composite power-law forward/mid scatter + Gaussian backscatter PSF.

    Normalized analytically over R^2 for power_p > 1.0:
      f_fwd(r) = (p - 1) / (pi * alpha^2) * (1 + (r / alpha)^2)^(-p)
      f(r) = (f_fwd(r) + eta * exp(-(r/beta)^2) / (pi * beta^2)) / (1 + eta)
    """

    alpha_nm: float
    beta_nm: float
    eta: float
    power_p: float = 1.75

    def __post_init__(self) -> None:
        if self.power_p <= 1.0:
            raise ValueError(f"power_p must exceed 1.0 for finite R^2 integral, got {self.power_p}")

    def radial(self, r_nm: np.ndarray) -> np.ndarray:
        r = np.asarray(r_nm, dtype=float)
        a, b, e, p = self.alpha_nm, self.beta_nm, self.eta, self.power_p
        fwd = ((p - 1.0) / (np.pi * a**2)) * (1.0 + (r / a) ** 2) ** (-p)
        back = e * np.exp(-(r / b) ** 2) / (np.pi * b**2)
        return (fwd + back) / (1.0 + e)

    kernel = DoubleGaussian.kernel


class TabulatedRadialPSF:
    """Radially tabulated numerical PSF (e.g. Monte Carlo .lpsf / Casino profiles).

    Interpolates log-density in log(r + r_soft) and normalises 2*pi * int r * f(r) dr = 1.
    """

    def __init__(self, r_nm: np.ndarray, density: np.ndarray, *, normalize: bool = True) -> None:
        r = np.asarray(r_nm, dtype=float)
        d = np.maximum(np.asarray(density, dtype=float), 0.0)
        if r.ndim != 1 or d.shape != r.shape or len(r) < 3:
            raise ValueError("r_nm and density must be 1D arrays of matching length >= 3")
        order = np.argsort(r)
        r, d = r[order], d[order]
        if normalize:
            norm = float(2.0 * np.pi * integrate.trapezoid(r * d, r))
            if r[0] > 0.0:
                # Include inner disk [0, r[0]] matching flat clamping in radial().
                norm += float(np.pi * (r[0] ** 2) * d[0])
            if norm <= 0.0:
                raise ValueError("Tabulated PSF has zero radial integral")
            d = d / norm
        self.r_nm = r
        self.density = d
        self._r_max = float(r[-1])
        self._r_soft = max(float(r[1] - r[0]), 0.5)
        self._u = np.log(r + self._r_soft)
        self._log_d = np.log(np.maximum(d, 1e-300))

    def radial(self, r_nm: np.ndarray) -> np.ndarray:
        r = np.asarray(r_nm, dtype=float)
        u = np.log(np.maximum(r, 0.0) + self._r_soft)
        vals = np.exp(np.interp(u, self._u, self._log_d))
        return np.where(r <= self._r_max, vals, 0.0)

    kernel = DoubleGaussian.kernel


@dataclass(frozen=True)
class MultiScalePSF:
    """Smooth radial decomposition f(r) = f_short(r) + f_long(r) for 100 kV multi-scale PEC.

    Uses a Gaussian partition window w(r) = exp(-(r / split_radius_nm)^2) so:
      - f_short(r) vanishes beyond ~3.5 * split_radius_nm (compact fine-grid support),
      - f_long(r) = f(r) * (1 - w(r)) is smooth at scale split_radius_nm and can be
        sampled accurately on a coarse grid with pitch dx_coarse <= split_radius_nm / 2.
    """

    base: object
    split_radius_nm: float

    @property
    def short_cutoff_nm(self) -> float:
        return 3.75 * self.split_radius_nm

    def radial(self, r_nm: np.ndarray) -> np.ndarray:
        return self.base.radial(r_nm)

    def radial_short(self, r_nm: np.ndarray) -> np.ndarray:
        r = np.asarray(r_nm, dtype=float)
        w = np.exp(-(r / self.split_radius_nm) ** 2)
        return np.where(r <= self.short_cutoff_nm, self.base.radial(r) * w, 0.0)

    def radial_long(self, r_nm: np.ndarray) -> np.ndarray:
        r = np.asarray(r_nm, dtype=float)
        w = np.where(r <= self.short_cutoff_nm, np.exp(-(r / self.split_radius_nm) ** 2), 0.0)
        return self.base.radial(r) * (1.0 - w)

    kernel = DoubleGaussian.kernel
