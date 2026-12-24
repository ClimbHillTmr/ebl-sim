"""Forward exposure simulation: periodic FFT, exact open-boundary FFT, and 100 kV multi-scale."""
from __future__ import annotations

import sys as _sys
import types as _types
from typing import Any

import numpy as np
from scipy import fft as sp_fft


def absorbed_energy(dose: np.ndarray, psf, dx_nm: float) -> np.ndarray:
    """Absorbed-energy density for a dose map (periodic boundary).

    Pad the dose map by at least the backscatter range before calling
    for non-periodic layouts, or use `open_absorbed_energy` / `MultiScaleOperator`.
    """
    k = psf.kernel(dose.shape, dx_nm)
    return np.real(np.fft.ifft2(np.fft.fft2(dose) * np.fft.fft2(k)))


class OpenConvolutionOperator:
    """Cached exact non-periodic (open-boundary) 2D linear convolution operator.

    Evaluates E(x) = sum_{x' in ROI} D(x') * f(x - x') * dx^2 with zero periodic
    wrap-around, padded to `scipy.fft.next_fast_len` for optimal FFT throughput.
    Because f is radially symmetric, `<A(D), R> == <D, A(R)>` to floating-point precision.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        radial_fn,
        dx_nm: float,
        *,
        max_radius_nm: float | None = None,
        pixel_integrate: bool = True,
    ) -> None:
        from ebl_sim.core.psf import DoubleGaussian, pixel_integrated_kernel

        ny, nx = shape
        self.shape = (ny, nx)
        self.dx_nm = float(dx_nm)
        if max_radius_nm is not None:
            ry = min(ny - 1, max(1, int(np.ceil(max_radius_nm / dx_nm))))
            rx = min(nx - 1, max(1, int(np.ceil(max_radius_nm / dx_nm))))
        else:
            ry, rx = ny - 1, nx - 1
        self._ry, self._rx = ry, rx
        fy = sp_fft.next_fast_len(ny + ry)
        fx = sp_fft.next_fast_len(nx + rx)
        self._fft_shape = (fy, fx)

        ky = np.arange(-ry, ry + 1, dtype=float) * dx_nm
        kx = np.arange(-rx, rx + 1, dtype=float) * dx_nm
        if pixel_integrate:
            bound_obj = getattr(radial_fn, "__self__", None)
            if isinstance(bound_obj, DoubleGaussian) and getattr(radial_fn, "__name__", "") == "radial":
                k_spatial = pixel_integrated_kernel(bound_obj, ky, kx, self.dx_nm)
            else:
                k_spatial = pixel_integrated_kernel(radial_fn, ky, kx, self.dx_nm)
        else:
            kxx, kyy = np.meshgrid(kx, ky)
            k_spatial = np.asarray(radial_fn(np.hypot(kxx, kyy)), dtype=float) * (dx_nm**2)

        buf = np.zeros(self._fft_shape, dtype=float)
        buf[: ry + 1, : rx + 1] = k_spatial[ry:, rx:]
        if ry > 0:
            buf[-ry:, : rx + 1] = k_spatial[:ry, rx:]
        if rx > 0:
            buf[: ry + 1, -rx:] = k_spatial[ry:, :rx]
        if ry > 0 and rx > 0:
            buf[-ry:, -rx:] = k_spatial[:ry, :rx]
        self._k_rfft = sp_fft.rfft2(buf)

    def forward(self, dose: np.ndarray) -> np.ndarray:
        d = np.asarray(dose, dtype=float)
        if d.shape != self.shape:
            raise ValueError(f"Expected shape {self.shape}, got {d.shape}")
        ny, nx = self.shape
        out = sp_fft.irfft2(sp_fft.rfft2(d, s=self._fft_shape) * self._k_rfft, s=self._fft_shape)
        return out[:ny, :nx]

    adjoint = forward


def open_absorbed_energy(dose: np.ndarray, psf, dx_nm: float) -> np.ndarray:
    """Exact non-periodic open-space absorbed energy for `dose` on a single grid."""
    d = np.asarray(dose, dtype=float)
    return OpenConvolutionOperator(d.shape, psf.radial, dx_nm).forward(d)


def _build_1d_interp_matrix(n_fine: int, dx_fine: float, n_coarse: int, dx_coarse: float) -> np.ndarray:
    """1D linear interpolation matrix P (n_fine, n_coarse) aligned about field centres."""
    xf = (np.arange(n_fine, dtype=float) - (n_fine - 1) / 2.0) * dx_fine
    xc0 = -(n_coarse - 1) / 2.0 * dx_coarse
    pos = (xf - xc0) / dx_coarse
    idx0 = np.clip(np.floor(pos).astype(int), 0, max(0, n_coarse - 2))
    idx1 = np.minimum(idx0 + 1, max(0, n_coarse - 1))
    t = np.clip(pos - idx0, 0.0, 1.0) if n_coarse > 1 else np.zeros_like(pos)
    mat = np.zeros((n_fine, n_coarse), dtype=float)
    mat[np.arange(n_fine), idx0] += 1.0 - t
    mat[np.arange(n_fine), idx1] += t
    return mat


class MultiScaleOperator:
    """Two-scale exact-adjoint convolution operator for 100 kV long-range proximity effect.

    Combines:
      1. Compact near-field open-boundary FFT on the fine ROI grid (pitch `dx_nm`),
      2. Compact local coarse-grid open-boundary FFT for active ROI dose (`coarse_shape`),
      3. One-time precomputed macroscopic coarse-grid convolution for static external pads
         (`macro_coarse_shape`, e.g. 80x80 um field at 100 kV).

    Adjointness `<op.forward(D, include_macro=False), R> == <D, op.adjoint(R)>` holds to
    machine precision (~1e-14).
    """

    def __init__(
        self,
        fine_shape: tuple[int, int],
        dx_nm: float,
        psf,
        *,
        split_radius_nm: float | None = None,
        coarse_factor: int = 16,
        macro_coarse_shape: tuple[int, int] | None = None,
        macro_background_coarse: np.ndarray | None = None,
        external_energy_fine: np.ndarray | None = None,
    ) -> None:
        from ebl_sim.core.psf import MultiScalePSF

        self.fine_shape = tuple(fine_shape)
        self.dx_nm = float(dx_nm)
        self.coarse_factor = int(max(2, coarse_factor))
        self.dx_coarse_nm = self.dx_nm * self.coarse_factor

        if split_radius_nm is None:
            alpha = getattr(psf, "alpha_nm", 10.0)
            split_radius_nm = max(4.0 * float(alpha), 2.5 * self.dx_coarse_nm)
        self.ms_psf = psf if isinstance(psf, MultiScalePSF) else MultiScalePSF(psf, split_radius_nm)

        ny, nx = self.fine_shape
        local_cy = int(np.ceil(ny / self.coarse_factor)) + 4
        local_cx = int(np.ceil(nx / self.coarse_factor)) + 4
        if local_cy % 2 == 0:
            local_cy += 1
        if local_cx % 2 == 0:
            local_cx += 1
        self.coarse_shape = (local_cy, local_cx)

        self._py = _build_1d_interp_matrix(ny, self.dx_nm, local_cy, self.dx_coarse_nm)
        self._px = _build_1d_interp_matrix(nx, self.dx_nm, local_cx, self.dx_coarse_nm)
        self._area_ratio = (self.dx_nm / self.dx_coarse_nm) ** 2

        self._near_op = OpenConvolutionOperator(
            self.fine_shape,
            self.ms_psf.radial_short,
            self.dx_nm,
            max_radius_nm=self.ms_psf.short_cutoff_nm,
            pixel_integrate=True,
        )
        self._far_op = OpenConvolutionOperator(
            self.coarse_shape,
            self.ms_psf.radial_long,
            self.dx_coarse_nm,
            pixel_integrate=True,
        )

        if external_energy_fine is not None:
            ext = np.asarray(external_energy_fine, dtype=float)
            if ext.shape != self.fine_shape:
                raise ValueError(f"external_energy_fine shape {ext.shape} != {self.fine_shape}")
            self.macro_energy_fine = ext
        elif macro_background_coarse is not None:
            bg = np.asarray(macro_background_coarse, dtype=float)
            if macro_coarse_shape is not None and bg.shape != tuple(macro_coarse_shape):
                raise ValueError(f"macro_background_coarse shape {bg.shape} != {macro_coarse_shape}")
            mcy, mcx = bg.shape
            macro_op = OpenConvolutionOperator(bg.shape, self.ms_psf.radial_long, self.dx_coarse_nm)
            far_bg = macro_op.forward(bg)
            m_py = _build_1d_interp_matrix(ny, self.dx_nm, mcy, self.dx_coarse_nm)
            m_px = _build_1d_interp_matrix(nx, self.dx_nm, mcx, self.dx_coarse_nm)
            self.macro_energy_fine = m_py @ far_bg @ m_px.T
        else:
            self.macro_energy_fine = np.zeros(self.fine_shape, dtype=float)

    def with_external_energy(self, external_energy_fine: np.ndarray) -> MultiScaleOperator:
        """Return an O(1) thread-safe shallow clone sharing FFT kernels with a custom external energy map."""
        ext = np.asarray(external_energy_fine, dtype=float)
        if ext.shape != self.fine_shape:
            raise ValueError(f"external_energy_fine shape {ext.shape} != {self.fine_shape}")
        clone = object.__new__(MultiScaleOperator)
        clone.fine_shape = self.fine_shape
        clone.dx_nm = self.dx_nm
        clone.coarse_factor = self.coarse_factor
        clone.dx_coarse_nm = self.dx_coarse_nm
        clone.ms_psf = self.ms_psf
        clone.coarse_shape = self.coarse_shape
        clone._py = self._py
        clone._px = self._px
        clone._area_ratio = self._area_ratio
        clone._near_op = self._near_op
        clone._far_op = self._far_op
        clone.macro_energy_fine = ext
        return clone

    def restrict_to_coarse(self, fine_dose: np.ndarray) -> np.ndarray:
        """Mass-conserving restriction from fine ROI to local coarse grid."""
        return self._area_ratio * (self._py.T @ fine_dose @ self._px)

    def prolong_to_fine(self, coarse_field: np.ndarray) -> np.ndarray:
        """Bilinear prolongation from local coarse grid to fine ROI."""
        return self._py @ coarse_field @ self._px.T

    def forward(self, dose: np.ndarray, *, include_macro: bool = True) -> np.ndarray:
        d = np.asarray(dose, dtype=float)
        near = self._near_op.forward(d)
        coarse_d = self.restrict_to_coarse(d)
        far = self.prolong_to_fine(self._far_op.forward(coarse_d))
        if include_macro:
            return near + far + self.macro_energy_fine
        return near + far

    def adjoint(self, residual: np.ndarray) -> np.ndarray:
        """Exact transpose wrt fine `dose` (excludes constant macro offset)."""
        return self.forward(residual, include_macro=False)
