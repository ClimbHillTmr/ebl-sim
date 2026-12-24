"""Dose PEC: projected, edge-weighted iterative correction.

Unlike classic Richardson iteration toward "absorbed dose = 1 everywhere
inside the shape" (which creates unbounded edge dose spikes), the
desired absorbed energy is 1 inside, 0 outside and the resist threshold
on edge pixels, residuals are weighted toward the edge band, and dose
is projected onto [dose_min, dose_max] every iteration.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from ebl_sim.core.simulate import absorbed_energy

def dose_pec(target: np.ndarray, psf, dx_nm: float, *,
             threshold: float = 0.5, dose_min: float = 0.0, dose_max: float = 2.5,
             iterations: int = 60, gain: float = 1.0,
             edge_weight: float = 4.0, dose_levels: int | None = None) -> np.ndarray:
    target = (target > 0).astype(float)
    edge = target.astype(bool) & ~ndimage.binary_erosion(target.astype(bool))
    near_out = ndimage.binary_dilation(target.astype(bool)) & ~target.astype(bool)
    desired = target.copy()
    desired[edge] = threshold
    desired[near_out] = threshold
    weight = np.ones_like(target)
    weight[edge | near_out] = edge_weight
    dose = target.copy()
    for _ in range(iterations):
        err = (desired - absorbed_energy(dose, psf, dx_nm)) * weight
        # adjoint convolution (kernel is symmetric) restricted to the shape
        step = absorbed_energy(err, psf, dx_nm)
        dose = np.clip(dose + gain * step, dose_min, dose_max) * target
    if dose_levels:
        lo_lvl = dose_max / dose_levels if dose_min <= 0.0 else dose_min
        levels = np.linspace(lo_lvl, dose_max, dose_levels)
        idx = np.abs(dose[..., None] - levels).argmin(axis=-1)
        dose = levels[idx] * target
    return dose
