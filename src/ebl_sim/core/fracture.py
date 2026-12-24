"""Adaptive rectangular fracturing and DAC dose-level quantisation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FracturedRect:
    """Axis-aligned sub-rectangle [y0:y1, x0:x1] with uniform quantized dose."""

    y0: int
    y1: int
    x0: int
    x1: int
    dose: float


def quantize_dose_array(
    dose: np.ndarray,
    mask: np.ndarray,
    *,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
) -> np.ndarray:
    """Clip and optionally quantize dose on active `mask` pixels to discrete DAC levels."""
    active = np.asarray(mask) > 0.5
    d = np.clip(np.asarray(dose, dtype=float), dose_min, dose_max)
    if dose_levels is not None and dose_levels >= 2:
        # Positive DAC levels spanning (0, dose_max] when dose_min == 0 so exposed shapes stay > 0
        lo = dose_max / dose_levels if dose_min <= 0.0 else dose_min
        levels = np.linspace(lo, dose_max, int(dose_levels))
        out = np.zeros_like(d)
        if np.any(active):
            vals = d[active]
            idx = np.abs(vals[:, None] - levels[None, :]).argmin(axis=-1)
            out[active] = levels[idx]
        return out
    return np.where(active, d, 0.0)


def _extract_exact_manhattan_rects(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Decompose binary `mask` into exact non-overlapping maximal Manhattan rectangles."""
    bmask = np.asarray(mask, dtype=bool)
    ny, nx = bmask.shape
    rects: list[tuple[int, int, int, int]] = []
    active_runs: dict[tuple[int, int], int] = {}
    padded = np.zeros(nx + 2, dtype=bool)

    for y in range(ny):
        row = bmask[y]
        if row.any():
            padded[1:-1] = row
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            runs = list(zip(edges[0::2].tolist(), edges[1::2].tolist()))
        else:
            runs = []
        current_set = set(runs)
        # Close runs that ended
        for run, y0 in list(active_runs.items()):
            if run not in current_set:
                rects.append((y0, y, run[0], run[1]))
                del active_runs[run]
        # Start new runs
        for run in runs:
            if run not in active_runs:
                active_runs[run] = y

    for run, y0 in active_runs.items():
        rects.append((y0, ny, run[0], run[1]))

    return rects


def fracture_dose_map(
    dose: np.ndarray,
    mask: np.ndarray,
    *,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
    tol_range: float | None = None,
    min_size_px: int = 2,
) -> tuple[np.ndarray, list[FracturedRect]]:
    """Fracture binary `mask` recursively by local dose range and assign uniform quantized doses.

    First extracts exact maximal Manhattan rectangles of `mask` (zero geometry error on polygon
    boundaries), then recursively bisects any rectangle whose internal dose range exceeds
    `tol_range` down to `min_size_px`.
    """
    active = np.asarray(mask) > 0.5
    d = np.clip(np.asarray(dose, dtype=float), dose_min, dose_max)
    min_px = max(1, int(min_size_px))

    if tol_range is None:
        if dose_levels is not None and dose_levels >= 2:
            tol_range = (dose_max - dose_min) / max(dose_levels - 1, 1)
        else:
            tol_range = 0.05 * max(dose_max, 1.0)

    lo_lvl = (dose_max / dose_levels) if (dose_levels and dose_levels >= 2 and dose_min <= 0.0) else dose_min
    levels = (
        np.linspace(lo_lvl, dose_max, int(dose_levels))
        if (dose_levels is not None and dose_levels >= 2)
        else None
    )

    base_rects = _extract_exact_manhattan_rects(active)
    patches: list[FracturedRect] = []
    stack = list(base_rects)

    while stack:
        y0, y1, x0, x1 = stack.pop()
        h, w = y1 - y0, x1 - x0
        sub = d[y0:y1, x0:x1]
        d_range = float(sub.max() - sub.min())

        can_split_y = h >= 2 * min_px
        can_split_x = w >= 2 * min_px
        axis_split_ok_y = False
        axis_split_ok_x = False
        if d_range > tol_range:
            if can_split_y:
                row_means = sub.mean(axis=1)
                axis_split_ok_y = float(row_means.max() - row_means.min()) > 0.25 * tol_range
            if can_split_x:
                col_means = sub.mean(axis=0)
                axis_split_ok_x = float(col_means.max() - col_means.min()) > 0.25 * tol_range

        if d_range > tol_range and (axis_split_ok_y or axis_split_ok_x):
            # Choose axis with larger dose variation across halves (preferring longer axis on tie)
            split_y = False
            if axis_split_ok_y and axis_split_ok_x:
                my = y0 + h // 2
                mx = x0 + w // 2
                diff_y = abs(float(d[y0:my, x0:x1].mean() - d[my:y1, x0:x1].mean()))
                diff_x = abs(float(d[y0:y1, x0:mx].mean() - d[y0:y1, mx:x1].mean()))
                split_y = (diff_y * h) >= (diff_x * w)
            elif axis_split_ok_y:
                split_y = True

            if split_y:
                my = y0 + h // 2
                stack.append((my, y1, x0, x1))
                stack.append((y0, my, x0, x1))
            else:
                mx = x0 + w // 2
                stack.append((y0, y1, mx, x1))
                stack.append((y0, y1, x0, mx))
        else:
            mean_val = float(sub.mean())
            if levels is not None:
                q_val = float(levels[int(np.abs(levels - mean_val).argmin())])
            else:
                q_val = mean_val
            patches.append(FracturedRect(y0=y0, y1=y1, x0=x0, x1=x1, dose=q_val))

    out = np.zeros_like(d)
    for p in patches:
        out[p.y0 : p.y1, p.x0 : p.x1] = p.dose
    return out, patches
