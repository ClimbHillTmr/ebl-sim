"""GDSII / OASIS layout import, fast scanline rasterization, and dose-datatype export.

This module bridges external CAD layouts (via ``gdstk``) and ``ebl_sim``'s centred
pixel grid contracts (:class:`ebl_sim.layout.Grid`,
:class:`ebl_sim.fracture.FracturedRect`, and
:class:`ebl_sim.baselines.PECResult`).

Key practitioner safeguards:
- Explicit unit conversion using ``scale_to_nm = library.unit * 1e9`` (never assumes
  micrometres silently).
- Non-destructive hierarchy flattening via ``cell.get_polygons()`` without mutating
  caller-supplied ``gdstk.Library`` instances.
- Python-side filtering when ``datatype is None`` (works around ``gdstk`` requiring
  both ``layer`` and ``datatype`` for C-level filtering).
- Exact half-open scanline intersection (``(y0 <= y < y1) or (y1 <= y < y0)``) and
  pixel-edge alignment so pixel-aligned rectangles round-trip with zero area error.
- Lossless iterative horizontal + vertical rectangle coalescing
  (:func:`merge_quantized_rects`) per discrete dose datatype.
- Enforcement of GDSII record limits (max 8191 vertices per polygon; datatype range)
  and database-unit (DBU) snapping checks.
"""

from __future__ import annotations

import json
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import gdstk
import numpy as np

from ebl_sim.solvers.baselines import PECResult
from ebl_sim.core.fracture import FracturedRect
from ebl_sim.core.layout import Grid

MAX_GDS_VERTICES: int = 8190  # open polygon vertices -> 8191 closed XY points per GDSII spec
MAX_GDS_DATATYPE_LEGACY: int = 63
MAX_GDS_DATATYPE: int = 32767

FillRule = Literal["evenodd", "union", "nonzero"]


@dataclass(frozen=True)
class GdsRasterLayout:
    """Rasterized GDSII/OASIS target mask paired with its centred ``Grid``.

    Coordinate mapping:
        ``x_grid_nm = x_gds_nm - origin_nm[0]``
        ``y_grid_nm = y_gds_nm - origin_nm[1]``
    """

    grid: Grid
    target: np.ndarray
    origin_nm: tuple[float, float]
    bbox_nm: tuple[float, float, float, float]


@dataclass(frozen=True)
class GdsExportResult:
    """Summary metadata returned by :func:`export_pec_gds`."""

    gds_path: Path
    dose_table_path: Path
    layer: int
    cell_name: str
    dose_table: dict[int, float]
    raw_patch_count: int
    merged_patch_count: int
    reduction_pct: float
    unit: float
    precision: float
    dbu_nm: float


def _load_library(source: str | Path | gdstk.Library) -> gdstk.Library:
    """Load a GDSII/OASIS file or pass through an existing ``gdstk.Library``."""
    if isinstance(source, gdstk.Library):
        return source
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Layout file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".oas":
        return gdstk.read_oas(str(path))
    if suffix in {".gds", ".gdsii", ".gds2"}:
        return gdstk.read_gds(str(path))
    # Fallback to GDSII reader for non-standard extensions.
    return gdstk.read_gds(str(path))


def _resolve_cell(lib: gdstk.Library, cell_name: str | None) -> gdstk.Cell:
    """Select the target cell from a library."""
    if cell_name is not None:
        cells_by_name = {c.name: c for c in lib.cells}
        if cell_name not in cells_by_name:
            available = sorted(cells_by_name.keys())
            raise KeyError(
                f"Cell {cell_name!r} not found in library. Available cells: {available}"
            )
        return cells_by_name[cell_name]

    tops = lib.top_level()
    if not tops:
        raise ValueError("Library contains no top-level cells.")
    if len(tops) > 1:
        names = [c.name for c in tops]
        raise ValueError(
            f"Library has multiple top-level cells {names}; pass cell_name explicitly."
        )
    return tops[0]


def _extract_scaled_polygons(
    cell: gdstk.Cell,
    scale_to_nm: float,
    layer: int,
    datatype: int | None,
) -> list[np.ndarray]:
    """Flatten references non-destructively and return polygon vertices in nm."""
    # gdstk requires both layer and datatype to be set when using C-level filtering.
    if datatype is not None:
        raw_polys = cell.get_polygons(
            apply_repetitions=True,
            include_paths=True,
            depth=None,
            layer=layer,
            datatype=datatype,
        )
    else:
        all_polys = cell.get_polygons(
            apply_repetitions=True,
            include_paths=True,
            depth=None,
        )
        raw_polys = [p for p in all_polys if p.layer == layer]

    scaled: list[np.ndarray] = []
    for poly in raw_polys:
        pts = np.asarray(poly.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            continue
        # Drop explicit closing vertex if duplicated.
        if np.allclose(pts[0], pts[-1], rtol=0.0, atol=1e-12):
            pts = pts[:-1]
        if pts.shape[0] < 3:
            continue
        # Snap to 1e-9 nm (1 fm) to eliminate IEEE-754 decimal*scale rounding jitter across .gds vs .oas
        scaled.append(np.round(pts * scale_to_nm, decimals=9))
    return scaled


def _compute_bbox_nm(polygons: Sequence[np.ndarray]) -> tuple[float, float, float, float]:
    """Compute ``(xmin, ymin, xmax, ymax)`` in nm across polygons."""
    xmin = min(float(p[:, 0].min()) for p in polygons)
    ymin = min(float(p[:, 1].min()) for p in polygons)
    xmax = max(float(p[:, 0].max()) for p in polygons)
    ymax = max(float(p[:, 1].max()) for p in polygons)
    return (xmin, ymin, xmax, ymax)


def _rasterize_polygon_evenodd(
    pts: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    out_parity: np.ndarray,
) -> None:
    """XOR a single polygon's even-odd interior onto ``out_parity`` (in-place)."""
    ny, nx = out_parity.shape
    y_pts = pts[:, 1]
    y_min = float(y_pts.min())
    y_max = float(y_pts.max())

    # Half-open y rule: scanlines strictly in [y_min, y_max) can intersect edges.
    j_lo = int(np.searchsorted(y_grid, y_min, side="left"))
    j_hi = int(np.searchsorted(y_grid, y_max, side="left"))
    if j_lo >= j_hi or j_lo >= ny or j_hi <= 0:
        return
    j_lo = max(0, j_lo)
    j_hi = min(ny, j_hi)

    y_sub = y_grid[j_lo:j_hi]
    n_rows = y_sub.shape[0]
    diff = np.zeros((n_rows, nx + 1), dtype=np.uint8)

    x0 = pts[:, 0]
    y0 = pts[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)

    for k in range(pts.shape[0]):
        yk0 = y0[k]
        yk1 = y1[k]
        if yk0 == yk1:
            continue
        xk0 = x0[k]
        xk1 = x1[k]

        if yk0 < yk1:
            r_lo = int(np.searchsorted(y_sub, yk0, side="left"))
            r_hi = int(np.searchsorted(y_sub, yk1, side="left"))
        else:
            r_lo = int(np.searchsorted(y_sub, yk1, side="left"))
            r_hi = int(np.searchsorted(y_sub, yk0, side="left"))

        if r_lo >= r_hi:
            continue

        ys = y_sub[r_lo:r_hi]
        x_int = xk0 + (ys - yk0) * ((xk1 - xk0) / (yk1 - yk0))
        i_cross = np.searchsorted(x_grid, x_int, side="left")
        rows = np.arange(r_lo, r_hi, dtype=np.intp)
        # Toggle parity for all pixels with x_grid[i] >= x_int (including sentinel nx).
        np.bitwise_xor.at(diff, (rows, i_cross), 1)

    poly_mask = np.bitwise_xor.accumulate(diff[:, :nx], axis=1)
    out_parity[j_lo:j_hi, :] ^= poly_mask


def _rasterize_polygon_nonzero(
    pts: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    out_winding: np.ndarray,
) -> None:
    """Accumulate a single polygon's signed winding numbers onto ``out_winding``."""
    ny, nx = out_winding.shape
    y_pts = pts[:, 1]
    y_min = float(y_pts.min())
    y_max = float(y_pts.max())

    j_lo = int(np.searchsorted(y_grid, y_min, side="left"))
    j_hi = int(np.searchsorted(y_grid, y_max, side="left"))
    if j_lo >= j_hi or j_lo >= ny or j_hi <= 0:
        return
    j_lo = max(0, j_lo)
    j_hi = min(ny, j_hi)

    y_sub = y_grid[j_lo:j_hi]
    n_rows = y_sub.shape[0]
    diff = np.zeros((n_rows, nx + 1), dtype=np.int32)

    x0 = pts[:, 0]
    y0 = pts[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)

    for k in range(pts.shape[0]):
        yk0 = y0[k]
        yk1 = y1[k]
        if yk0 == yk1:
            continue
        xk0 = x0[k]
        xk1 = x1[k]

        if yk0 < yk1:
            r_lo = int(np.searchsorted(y_sub, yk0, side="left"))
            r_hi = int(np.searchsorted(y_sub, yk1, side="left"))
            delta = 1
        else:
            r_lo = int(np.searchsorted(y_sub, yk1, side="left"))
            r_hi = int(np.searchsorted(y_sub, yk0, side="left"))
            delta = -1

        if r_lo >= r_hi:
            continue

        ys = y_sub[r_lo:r_hi]
        x_int = xk0 + (ys - yk0) * ((xk1 - xk0) / (yk1 - yk0))
        i_cross = np.searchsorted(x_grid, x_int, side="left")
        rows = np.arange(r_lo, r_hi, dtype=np.intp)
        np.add.at(diff, (rows, i_cross), delta)

    out_winding[j_lo:j_hi, :] += np.cumsum(diff[:, :nx], axis=1)


def rasterize_polygons(
    polygons_nm: Sequence[np.ndarray],
    grid: Grid,
    origin_nm: tuple[float, float] = (0.0, 0.0),
    fill_rule: FillRule = "union",
) -> np.ndarray:
    """Rasterize polygon vertex arrays (in nm) onto a centred :class:`Grid`.

    Parameters
    ----------
    polygons_nm:
        Sequence of ``(N, 2)`` arrays of polygon vertices in GDS nanometres.
    grid:
        Target simulation grid.
    origin_nm:
        ``(cx_nm, cy_nm)`` subtracted from polygon coordinates before rasterizing.
    fill_rule:
        - ``"union"`` (default, GDSII standard): boolean OR across polygons (each
          polygon uses even-odd fill) so overlapping Manhattan rectangles never punch
          XOR holes at intersections.
        - ``"evenodd"``: global XOR parity across all polygons so inner hole polygons
          cancel outer polygons regardless of winding direction.
        - ``"nonzero"``: signed winding-number rule across all polygons.

    Returns
    -------
    np.ndarray
        2D boolean mask of shape ``grid.shape``.
    """
    if fill_rule not in {"evenodd", "union", "nonzero"}:
        raise ValueError(
            f"Unsupported fill_rule {fill_rule!r}; expected 'evenodd', 'union', or 'nonzero'."
        )

    ny, nx = grid.shape
    cx, cy = float(origin_nm[0]), float(origin_nm[1])
    x_grid = grid.x
    y_grid = grid.y

    if not polygons_nm:
        return np.zeros((ny, nx), dtype=bool)

    if fill_rule == "nonzero":
        winding = np.zeros((ny, nx), dtype=np.int32)
        for poly in polygons_nm:
            shifted = poly - np.array([cx, cy], dtype=np.float64)
            _rasterize_polygon_nonzero(shifted, x_grid, y_grid, winding)
        return winding != 0

    if fill_rule == "union":
        combined = np.zeros((ny, nx), dtype=np.uint8)
        for poly in polygons_nm:
            local = np.zeros((ny, nx), dtype=np.uint8)
            shifted = poly - np.array([cx, cy], dtype=np.float64)
            _rasterize_polygon_evenodd(shifted, x_grid, y_grid, local)
            combined |= local
        return combined.astype(bool)

    # Default: global even-odd (XOR)
    parity = np.zeros((ny, nx), dtype=np.uint8)
    for poly in polygons_nm:
        shifted = poly - np.array([cx, cy], dtype=np.float64)
        _rasterize_polygon_evenodd(shifted, x_grid, y_grid, parity)
    return parity.astype(bool)


def read_gds_target(
    source: str | Path | gdstk.Library,
    cell_name: str | None = None,
    layer: int = 0,
    datatype: int | None = None,
    dx_nm: float = 5.0,
    margin_nm: float = 100.0,
    grid: Grid | None = None,
    origin_nm: tuple[float, float] | None = None,
    fill_rule: FillRule = "union",
) -> GdsRasterLayout:
    """Read a GDSII/OASIS layout (or ``gdstk.Library``) and rasterize to a ``Grid``.

    Unit conversion always uses ``scale_to_nm = library.unit * 1e9`` so both
    ``unit=1e-6`` (micrometres) and ``unit=1e-9`` (nanometres) produce identical
    physical coordinates in nm.
    """
    lib = _load_library(source)
    unit = float(lib.unit)
    if not math.isfinite(unit) or unit <= 0.0:
        raise ValueError(f"Invalid library unit: {lib.unit!r}")
    scale_to_nm = unit * 1e9

    if grid is not None:
        if grid.dx_nm <= 0.0:
            raise ValueError(f"grid.dx_nm must be positive, got {grid.dx_nm}")
        effective_dx = float(grid.dx_nm)
    else:
        if dx_nm <= 0.0:
            raise ValueError(f"dx_nm must be positive, got {dx_nm}")
        effective_dx = float(dx_nm)

    cell = _resolve_cell(lib, cell_name)
    polygons_nm = _extract_scaled_polygons(cell, scale_to_nm, layer=layer, datatype=datatype)
    if not polygons_nm:
        raise ValueError(
            f"No polygons found on layer={layer}, datatype={datatype!r} "
            f"in cell {cell.name!r}."
        )

    bbox_nm = _compute_bbox_nm(polygons_nm)
    xmin, ymin, xmax, ymax = bbox_nm

    if grid is None:
        if origin_nm is None:
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)
            resolved_origin = (cx, cy)
        else:
            cx, cy = float(origin_nm[0]), float(origin_nm[1])
            resolved_origin = (cx, cy)

        half_w = max(abs(xmax - cx), abs(xmin - cx)) + float(margin_nm)
        half_h = max(abs(ymax - cy), abs(ymin - cy)) + float(margin_nm)
        # Match grid parity to feature bbox span when aligned to effective_dx so pixel outer
        # edges (i - 0.5*N)*dx + c land EXACTLY on xmin/xmax/ymin/ymax (zero 0.5*dx shift).
        span_x_px = (xmax - xmin) / effective_dx
        span_y_px = (ymax - ymin) / effective_dx
        want_even_x = (
            abs(span_x_px - round(span_x_px)) < 1e-6
            and (int(round(span_x_px)) % 2 == 0)
            and origin_nm is None
        )
        want_even_y = (
            abs(span_y_px - round(span_y_px)) < 1e-6
            and (int(round(span_y_px)) % 2 == 0)
            and origin_nm is None
        )
        nx = max(2 if want_even_x else 1, int(2 * math.ceil(half_w / effective_dx) + (0 if want_even_x else 1)))
        ny = max(2 if want_even_y else 1, int(2 * math.ceil(half_h / effective_dx) + (0 if want_even_y else 1)))
        resolved_grid = Grid(shape=(ny, nx), dx_nm=effective_dx)
    else:
        resolved_grid = grid
        resolved_origin = (
            (0.0, 0.0)
            if origin_nm is None
            else (float(origin_nm[0]), float(origin_nm[1]))
        )

    target = rasterize_polygons(
        polygons_nm,
        grid=resolved_grid,
        origin_nm=resolved_origin,
        fill_rule=fill_rule,
    )
    return GdsRasterLayout(
        grid=resolved_grid,
        target=target,
        origin_nm=resolved_origin,
        bbox_nm=bbox_nm,
    )


def validate_polygon_vertices(
    points: np.ndarray,
    max_vertices: int = MAX_GDS_VERTICES,
) -> None:
    """Validate that a polygon satisfies the GDSII record vertex count limit."""
    n_verts = int(points.shape[0])
    if n_verts < 3:
        raise ValueError(f"Polygon must have at least 3 vertices, got {n_verts}.")
    if n_verts > max_vertices:
        raise ValueError(
            f"Polygon has {n_verts} vertices, exceeding GDSII limit of {max_vertices}."
        )


def build_dose_table(
    patches: Sequence[FracturedRect],
    dose_levels: Sequence[float] | np.ndarray | None = None,
    atol: float = 1e-9,
) -> tuple[dict[int, float], dict[float, int]]:
    """Map unique positive patch doses onto discrete GDSII datatype indices.

    Returns
    -------
    tuple[dict[int, float], dict[float, int]]
        ``(datatype_to_dose, dose_to_datatype)``.
    """
    if dose_levels is not None:
        levels = sorted(float(d) for d in dose_levels if float(d) > 0.0)
        if not levels:
            raise ValueError("dose_levels must contain at least one positive value.")
    else:
        unique_sorted: list[float] = []
        for r in patches:
            d = float(r.dose)
            if d <= 0.0:
                raise ValueError(f"FracturedRect dose must be > 0, got {d}")
            if not any(math.isclose(d, u, rel_tol=0.0, abs_tol=atol) for u in unique_sorted):
                unique_sorted.append(d)
        unique_sorted.sort()
        levels = unique_sorted

    if len(levels) - 1 > MAX_GDS_DATATYPE:
        raise ValueError(
            f"Number of dose levels ({len(levels)}) exceeds GDSII datatype max "
            f"({MAX_GDS_DATATYPE + 1})."
        )
    if len(levels) - 1 > MAX_GDS_DATATYPE_LEGACY:
        warnings.warn(
            f"Using {len(levels)} datatypes (> 64); legacy GDSII viewers only support "
            f"datatypes 0..{MAX_GDS_DATATYPE_LEGACY}.",
            UserWarning,
            stacklevel=2,
        )

    dt_to_dose: dict[int, float] = {i: d for i, d in enumerate(levels)}
    dose_to_dt: dict[float, int] = {d: i for i, d in enumerate(levels)}

    # Bind exact float values found in patches so float jitter < atol never triggers KeyError.
    for r in patches:
        d = float(r.dose)
        if d <= 0.0:
            raise ValueError(f"FracturedRect dose must be > 0, got {d}")
        if d not in dose_to_dt:
            best_i = min(range(len(levels)), key=lambda idx: abs(levels[idx] - d))
            dose_to_dt[d] = best_i

    return dt_to_dose, dose_to_dt


def _merge_horizontal(rects: list[FracturedRect]) -> list[FracturedRect]:
    """Merge adjacent rectangles sharing exact ``(y0, y1)`` and ``dose``."""
    if len(rects) <= 1:
        return list(rects)
    ordered = sorted(rects, key=lambda r: (r.y0, r.y1, r.x0, r.x1))
    out: list[FracturedRect] = [ordered[0]]
    for cur in ordered[1:]:
        prev = out[-1]
        if prev.y0 == cur.y0 and prev.y1 == cur.y1 and prev.x1 == cur.x0:
            out[-1] = FracturedRect(prev.y0, prev.y1, prev.x0, cur.x1, prev.dose)
        else:
            out.append(cur)
    return out


def _merge_vertical(rects: list[FracturedRect]) -> list[FracturedRect]:
    """Merge adjacent rectangles sharing exact ``(x0, x1)`` and ``dose``."""
    if len(rects) <= 1:
        return list(rects)
    ordered = sorted(rects, key=lambda r: (r.x0, r.x1, r.y0, r.y1))
    out: list[FracturedRect] = [ordered[0]]
    for cur in ordered[1:]:
        prev = out[-1]
        if prev.x0 == cur.x0 and prev.x1 == cur.x1 and prev.y1 == cur.y0:
            out[-1] = FracturedRect(prev.y0, cur.y1, prev.x0, prev.x1, prev.dose)
        else:
            out.append(cur)
    return out


def merge_quantized_rects(
    patches: Sequence[FracturedRect],
    dose_to_datatype: dict[float, int] | None = None,
) -> list[FracturedRect]:
    """Losslessly coalesce adjacent ``FracturedRect`` patches with the same dose/datatype.

    Alternates horizontal merges (matching ``[y0, y1]``) and vertical merges
    (matching ``[x0, x1]``) until a fixed point is reached.
    """
    if not patches:
        return []

    buckets: dict[int | float, list[FracturedRect]] = defaultdict(list)
    for r in patches:
        if r.y1 <= r.y0 or r.x1 <= r.x0:
            raise ValueError(f"Degenerate FracturedRect bounds: {r}")
        if r.dose <= 0.0:
            raise ValueError(f"FracturedRect dose must be > 0, got {r.dose}")
        key: int | float = (
            dose_to_datatype[float(r.dose)] if dose_to_datatype is not None else float(r.dose)
        )
        buckets[key].append(r)

    merged_all: list[FracturedRect] = []
    for key in sorted(buckets.keys()):
        group = buckets[key]
        while True:
            before = len(group)
            group = _merge_horizontal(group)
            group = _merge_vertical(group)
            if len(group) == before:
                break
        merged_all.extend(group)

    return merged_all


def rect_to_gds_bounds_nm(
    rect: FracturedRect,
    grid: Grid,
    origin_nm: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float, float, float]:
    """Convert a ``FracturedRect`` pixel slice to physical GDS ``(x0, y0, x1, y1)`` in nm.

    Matches centred ``Grid`` pixel centres ``(i - 0.5*(N - 1)) * dx + origin`` so each
    pixel ``i`` covers ``[(i - 0.5*N)*dx + origin, (i + 1 - 0.5*N)*dx + origin]``.
    """
    ny, nx = grid.shape
    dx = float(grid.dx_nm)
    cx, cy = float(origin_nm[0]), float(origin_nm[1])
    x0_nm = (rect.x0 - 0.5 * nx) * dx + cx
    x1_nm = (rect.x1 - 0.5 * nx) * dx + cx
    y0_nm = (rect.y0 - 0.5 * ny) * dx + cy
    y1_nm = (rect.y1 - 0.5 * ny) * dx + cy
    return (x0_nm, y0_nm, x1_nm, y1_nm)


def export_pec_gds(
    pec_or_patches: PECResult | Sequence[FracturedRect],
    grid: Grid,
    out_path: str | Path,
    origin_nm: tuple[float, float] = (0.0, 0.0),
    layer: int = 1,
    cell_name: str = "PEC_TOP",
    dose_levels: Sequence[float] | np.ndarray | None = None,
    merge: bool = True,
    dose_table_path: str | Path | None = None,
    unit: float = 1e-6,
    precision: float = 1e-10,
) -> GdsExportResult:
    """Export quantized PEC fractured rectangles to GDSII with dose mapped to datatype.

    Writes both the ``.gds`` file and a companion JSON dose table mapping each
    GDSII ``datatype`` index to its physical ``dose_multiplier``.
    """
    if isinstance(pec_or_patches, PECResult):
        raw_patches = list(pec_or_patches.patches)
    else:
        raw_patches = list(pec_or_patches)

    if unit <= 0.0 or precision <= 0.0:
        raise ValueError(f"unit and precision must be positive (got {unit}, {precision}).")
    if precision >= unit:
        raise ValueError(
            f"precision ({precision}) must be strictly smaller than unit ({unit})."
        )

    dbu_nm = precision * 1e9
    scale_from_nm = 1.0 / (unit * 1e9)

    # Warn if grid spacing OR half-pixel edge offset is not an integer multiple of GDSII DBU.
    dx_dbu = grid.dx_nm / dbu_nm
    off_x_dbu = (0.5 * grid.shape[1] * grid.dx_nm - float(origin_nm[0])) / dbu_nm
    off_y_dbu = (0.5 * grid.shape[0] * grid.dx_nm - float(origin_nm[1])) / dbu_nm
    if not (
        math.isclose(dx_dbu, round(dx_dbu), rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(off_x_dbu, round(off_x_dbu), rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(off_y_dbu, round(off_y_dbu), rel_tol=0.0, abs_tol=1e-6)
    ):
        warnings.warn(
            f"grid pitch ({grid.dx_nm} nm) or half-pixel edge offset is not an integer multiple of "
            f"GDSII DBU ({dbu_nm} nm); coordinates will snap to DBU on export.",
            UserWarning,
            stacklevel=2,
        )

    dt_to_dose, dose_to_dt = build_dose_table(raw_patches, dose_levels=dose_levels)
    export_patches = (
        merge_quantized_rects(raw_patches, dose_to_datatype=dose_to_dt)
        if merge
        else raw_patches
    )

    lib = gdstk.Library(unit=unit, precision=precision)
    cell = lib.new_cell(cell_name)

    for rect in export_patches:
        dt = dose_to_dt[float(rect.dose)]
        x0_nm, y0_nm, x1_nm, y1_nm = rect_to_gds_bounds_nm(rect, grid, origin_nm=origin_nm)
        p1 = (x0_nm * scale_from_nm, y0_nm * scale_from_nm)
        p2 = (x1_nm * scale_from_nm, y1_nm * scale_from_nm)
        poly = gdstk.rectangle(p1, p2, layer=layer, datatype=dt)
        validate_polygon_vertices(poly.points)
        cell.add(poly)

    gds_out = Path(out_path)
    gds_out.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(gds_out))

    raw_count = len(raw_patches)
    merged_count = len(export_patches)
    reduction_pct = (
        100.0 * (raw_count - merged_count) / raw_count if raw_count > 0 else 0.0
    )

    table_out = (
        Path(dose_table_path)
        if dose_table_path is not None
        else gds_out.with_suffix(".dose_table.json")
    )
    table_payload: dict[str, Any] = {
        "gds_file": gds_out.name,
        "layer": int(layer),
        "cell_name": cell_name,
        "unit": unit,
        "precision": precision,
        "dbu_nm": dbu_nm,
        "origin_nm": [float(origin_nm[0]), float(origin_nm[1])],
        "grid_shape": [int(grid.shape[0]), int(grid.shape[1])],
        "dx_nm": float(grid.dx_nm),
        "raw_patch_count": raw_count,
        "merged_patch_count": merged_count,
        "reduction_pct": reduction_pct,
        "dose_table": {str(dt): float(dose) for dt, dose in sorted(dt_to_dose.items())},
    }
    table_out.write_text(json.dumps(table_payload, indent=2) + "\n", encoding="utf-8")

    return GdsExportResult(
        gds_path=gds_out,
        dose_table_path=table_out,
        layer=layer,
        cell_name=cell_name,
        dose_table=dt_to_dose,
        raw_patch_count=raw_count,
        merged_patch_count=merged_count,
        reduction_pct=reduction_pct,
        unit=unit,
        precision=precision,
        dbu_nm=dbu_nm,
    )


def load_dose_table(path: str | Path) -> dict[int, float]:
    """Load a companion JSON dose table into ``{datatype_int: dose_float}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_map = data["dose_table"] if "dose_table" in data else data
    return {int(k): float(v) for k, v in raw_map.items()}


def reconstruct_dose_map(
    gds_path: str | Path,
    dose_table: dict[int, float] | str | Path,
    grid: Grid,
    origin_nm: tuple[float, float] = (0.0, 0.0),
    layer: int = 1,
    cell_name: str | None = None,
    accumulate_overlaps: bool = True,
) -> np.ndarray:
    """Re-read an exported dose-datatype GDSII file and reconstruct its 2D dose map.

    When ``accumulate_overlaps=True`` (default, matching physical multi-pass / sleeve+core
    exposures), overlapping polygons on distinct datatypes add linearly (``+=``).
    """
    dt_map = (
        dose_table
        if isinstance(dose_table, dict)
        else load_dose_table(dose_table)
    )
    dose_map = np.zeros(grid.shape, dtype=np.float64)
    for dt, dose in sorted(dt_map.items()):
        try:
            raster = read_gds_target(
                gds_path,
                cell_name=cell_name,
                layer=layer,
                datatype=dt,
                grid=grid,
                origin_nm=origin_nm,
                fill_rule="union",
            )
        except ValueError:
            # Datatype may have zero polygons if not used in the layout.
            continue
        if accumulate_overlaps:
            dose_map[raster.target] += float(dose)
        else:
            dose_map[raster.target] = float(dose)
    return dose_map
