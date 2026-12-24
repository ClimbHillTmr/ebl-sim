"""Raster layout primitives on a regular nanometre grid.

Coordinates are field-centred: x increases with column, y with row.
Polygon/GDSII import and export live in `ebl_sim.gds_io` and rasterise
into the same binary target maps.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """Simulation field: shape in pixels, pitch in nm/pixel."""

    shape: tuple[int, int]
    dx_nm: float

    @property
    def x(self) -> np.ndarray:
        """1D column centre coordinates in nm (exact field centre for both odd and even N)."""
        _, nx = self.shape
        return (np.arange(nx, dtype=float) - 0.5 * (nx - 1)) * self.dx_nm

    @property
    def y(self) -> np.ndarray:
        """1D row centre coordinates in nm (exact field centre for both odd and even N)."""
        ny, _ = self.shape
        return (np.arange(ny, dtype=float) - 0.5 * (ny - 1)) * self.dx_nm

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x, self.y)

    def blank(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=float)


def rectangle(grid: Grid, width_nm: float, height_nm: float,
              centre_nm: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Axis-aligned rectangle using half-open pixel-centre bounds (exact even/odd width)."""
    xx, yy = grid.coordinates()
    cx, cy = centre_nm
    eps = 1e-12 * max(grid.dx_nm, 1.0)
    hw = 0.5 * width_nm
    hh = 0.5 * height_nm
    return (
        (xx >= cx - hw - eps)
        & (xx < cx + hw - eps)
        & (yy >= cy - hh - eps)
        & (yy < cy + hh - eps)
    ).astype(float)


def line_space(grid: Grid, linewidth_nm: float,
               pitch_nm: float | None = None) -> np.ndarray:
    """Vertical line(s) using half-open bounds; pitch=None gives one isolated line."""
    xx, _ = grid.coordinates()
    eps = 1e-12 * max(grid.dx_nm, 1.0)
    hw = 0.5 * linewidth_nm
    if pitch_nm is None:
        return ((xx >= -hw - eps) & (xx < hw - eps)).astype(float)
    phase = np.mod(xx + pitch_nm / 2, pitch_nm) - pitch_nm / 2
    return ((phase >= -hw - eps) & (phase < hw - eps)).astype(float)
