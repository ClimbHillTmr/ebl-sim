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
        """1D column centre coordinates in nm."""
        _, nx = self.shape
        return (np.arange(nx, dtype=float) - nx // 2) * self.dx_nm

    @property
    def y(self) -> np.ndarray:
        """1D row centre coordinates in nm."""
        ny, _ = self.shape
        return (np.arange(ny, dtype=float) - ny // 2) * self.dx_nm

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x, self.y)

    def blank(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=float)


def rectangle(grid: Grid, width_nm: float, height_nm: float,
              centre_nm: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    xx, yy = grid.coordinates()
    cx, cy = centre_nm
    return ((np.abs(xx - cx) < width_nm / 2)
            & (np.abs(yy - cy) < height_nm / 2)).astype(float)


def line_space(grid: Grid, linewidth_nm: float,
               pitch_nm: float | None = None) -> np.ndarray:
    """Vertical line(s); pitch=None gives one isolated line."""
    xx, _ = grid.coordinates()
    if pitch_nm is None:
        return (np.abs(xx) < linewidth_nm / 2).astype(float)
    phase = np.mod(xx + pitch_nm / 2, pitch_nm) - pitch_nm / 2
    return (np.abs(phase) < linewidth_nm / 2).astype(float)
