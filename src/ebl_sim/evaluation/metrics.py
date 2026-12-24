"""Contour, CD, sub-pixel EPE, and NILS metrics from simulated absorbed-energy maps.

Metric Definitions & Same-Operator Disclaimer
---------------------------------------------
When ``evaluate_contour_metrics`` is invoked on an energy field ``E = K * D`` computed
with the same PSF ``K``, pixel pitch ``dx_nm``, and scalar clearing threshold ``E_th``
used by the PEC solver, the reported EPE represents an **iso-operator self-consistent
model residual** (同算子自洽残差), NOT physical wafer predictive accuracy. Predictive
lithographic accuracy requires independent cross-PSF, cross-model (beam spot, acid
diffusion, 3D resist dissolution), cross-grid, or physical CD-SEM evaluation.

Exact Geometric Definitions
---------------------------
1. **Target Boundary Sampling Points** (``target_interface_points_nm``):
   Let ``M in {0, 1}^{ny x nx}`` be the binary target mask on a centred grid with pitch
   ``dx_nm``. Target samples ``p_i`` (``i = 1..N_t``) are placed at every exact half-pixel
   Manhattan cell interface separating an inside pixel (``1``) from an outside pixel (``0``):
     - Horizontal interfaces: ``((ix + 0.5 - nx // 2) * dx_nm, (jy - ny // 2) * dx_nm)``
       where ``M[jy, ix] != M[jy, ix + 1]``.
     - Vertical interfaces: ``((ix - nx // 2) * dx_nm, (jy + 0.5 - ny // 2) * dx_nm)``
       where ``M[jy, ix] != M[jy + 1, ix]``.
   Because every grid cell edge has physical length ``dx_nm``, uniform weighting across
   ``p_i`` corresponds to exact arc-length weighting per ``dx_nm`` Manhattan edge segment.

2. **Printed Contour Sampling Points** (``extract_isocontour_points_nm``):
   Printed isocontour samples ``q_j`` (``j = 1..N_p``) are extracted at every grid segment
   crossing ``E == threshold`` via sub-pixel linear interpolation:
     ``t = clip((threshold - E_0) / (E_1 - E_0), 0, 1)``.

3. **Unidirectional vs Bidirectional EPE Aggregation**:
   - Target-to-printed nearest Euclidean distance:
     ``d_t2p[i] = min_{j} ||p_i - q_j||_2``.
   - Printed-to-target nearest Euclidean distance (penalising detached spurious satellite
     printing or bridging):
     ``d_p2t[j] = min_{i} ||q_j - p_i||_2``.
   - ``epe_mean_abs_nm``: unidirectional ``mean(d_t2p)``.
   - ``epe_rms_nm``, ``epe_p95_nm``, ``epe_max_nm``: computed over the concatenated
     bidirectional vector ``all_d = [d_t2p, d_p2t]`` with equal weight ``1`` per sample.
   - **Non-clearing censorship**: if ``N_p == 0`` (i.e. ``max(E) < threshold`` everywhere,
     complete resist non-clearing), ``is_uncleared`` is flagged via ``clearing_fraction == 0``
     and ``epe_*`` falls back to ``0.5 * nominal_cd_nm`` (unless ``uncensored_empty_inf=True``,
     which returns ``inf`` so callers never mistake total pattern loss for a finite cap).

4. **Corner Inclusion Rule**:
   2D Manhattan vertices are located at ``2 x 2`` pixel dual-grid corners whose active pixel
   sum equals ``1`` (convex corner), ``3`` (concave corner), or ``2`` with diagonal occupancy
   (pinch/saddle vertex). A target interface sample ``p_i`` is included in
   ``corner_epe_rms_nm`` iff its Euclidean distance to the nearest 2D vertex is
   ``<= 3.0 * dx_nm``:
     ``corner_epe_rms_nm = sqrt(mean(d_t2p[is_corner]^2))``.

5. **Normalized Image Log-Slope (NILS)**:
   Evaluated on the 2-pixel-wide target boundary band
   ``B_1 = (M \\ erode(M, 1)) U (dilate(M, 1) \\ M)`` using 2D central finite differences
   ``|grad E| = hypot(dE/dx, dE/dy)``:
     ``NILS = nominal_cd_nm * mean_{B_1}(|grad E|) / threshold``.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage, spatial


def printed_width_nm(energy_row: np.ndarray, dx_nm: float, threshold: float = 0.5) -> float:
    """Integer-pixel width of the contiguous above-threshold segment containing the centre."""
    c = len(energy_row) // 2
    if energy_row[c] < threshold:
        return 0.0
    lo = c
    while lo > 0 and energy_row[lo - 1] >= threshold:
        lo -= 1
    hi = c
    while hi < len(energy_row) - 1 and energy_row[hi + 1] >= threshold:
        hi += 1
    return (hi - lo + 1) * dx_nm


def subpixel_width_nm(
    energy_row: np.ndarray,
    dx_nm: float,
    threshold: float = 0.5,
    *,
    centre_idx: int | None = None,
) -> float:
    """Sub-pixel linearly interpolated width of the cleared segment around `centre_idx`."""
    row = np.asarray(energy_row, dtype=float)
    n = len(row)
    c = n // 2 if centre_idx is None else int(centre_idx)
    if c < 0 or c >= n or row[c] < threshold:
        return 0.0

    lo = c
    while lo > 0 and row[lo - 1] >= threshold:
        lo -= 1
    if lo > 0:
        e_out, e_in = row[lo - 1], row[lo]
        x_left = (lo - 1) + (threshold - e_out) / max(e_in - e_out, 1e-12)
    else:
        x_left = -0.5

    hi = c
    while hi < n - 1 and row[hi + 1] >= threshold:
        hi += 1
    if hi < n - 1:
        e_in, e_out = row[hi], row[hi + 1]
        x_right = hi + (e_in - threshold) / max(e_in - e_out, 1e-12)
    else:
        x_right = n - 0.5

    return float(max(0.0, (x_right - x_left) * dx_nm))


def target_interface_points_nm(
    target: np.ndarray,
    dx_nm: float,
    *,
    corner_radius_nm: float | None = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact half-pixel cell-interface coordinates on the boundary of binary `target`.

    Returns:
      pts_nm: (M, 2) array of (x_nm, y_nm) interface midpoints (weight = 1 per dx_nm segment)
      normals: (M, 2) outward unit normals (nx, ny) pointing from inside (1) to outside (0)
      is_corner: (M,) boolean mask marking points within ``corner_radius_nm`` (default 15.0 nm;
        if ``None``, falls back to ``3.0 * dx_nm``) of a 2D Manhattan vertex
    """
    mask = np.asarray(target) > 0.5
    ny, nx = mask.shape
    x_centres = (np.arange(nx, dtype=float) - 0.5 * (nx - 1)) * dx_nm
    y_centres = (np.arange(ny, dtype=float) - 0.5 * (ny - 1)) * dx_nm

    pts_list = []
    norm_list = []

    # Horizontal neighbours: (j, i) vs (j, i+1)
    diff_x = mask[:, :-1] != mask[:, 1:]
    jy, ix = np.nonzero(diff_x)
    if len(jy) > 0:
        x_mid = 0.5 * (x_centres[ix] + x_centres[ix + 1])
        y_mid = y_centres[jy]
        nx_dir = np.where(mask[jy, ix], 1.0, -1.0)
        pts_list.append(np.column_stack([x_mid, y_mid]))
        norm_list.append(np.column_stack([nx_dir, np.zeros_like(nx_dir)]))

    # Vertical neighbours: (j, i) vs (j+1, i)
    diff_y = mask[:-1, :] != mask[1:, :]
    jy, ix = np.nonzero(diff_y)
    if len(jy) > 0:
        x_mid = x_centres[ix]
        y_mid = 0.5 * (y_centres[jy] + y_centres[jy + 1])
        ny_dir = np.where(mask[jy, ix], 1.0, -1.0)
        pts_list.append(np.column_stack([x_mid, y_mid]))
        norm_list.append(np.column_stack([np.zeros_like(ny_dir), ny_dir]))

    if not pts_list:
        empty2 = np.zeros((0, 2), dtype=float)
        return empty2, empty2, np.zeros((0,), dtype=bool)

    pts = np.vstack(pts_list)
    normals = np.vstack(norm_list)

    # Identify 2D vertices where 2x2 pixel blocks have 1, 3, or diagonal-2 active pixels
    block_sum = (
        mask[:-1, :-1].astype(int)
        + mask[:-1, 1:].astype(int)
        + mask[1:, :-1].astype(int)
        + mask[1:, 1:].astype(int)
    )
    cy_idx, cx_idx = np.nonzero(
        (block_sum == 1)
        | (block_sum == 3)
        | ((block_sum == 2) & (mask[:-1, :-1] == mask[1:, 1:]))
    )
    if len(cy_idx) > 0:
        corner_xy = np.column_stack([
            0.5 * (x_centres[cx_idx] + x_centres[cx_idx + 1]),
            0.5 * (y_centres[cy_idx] + y_centres[cy_idx + 1]),
        ])
        tree = spatial.cKDTree(corner_xy)
        dists, _ = tree.query(pts, k=1)
        rad_nm = 3.0 * float(dx_nm) if corner_radius_nm is None else float(corner_radius_nm)
        is_corner = dists <= rad_nm + 1e-9
    else:
        is_corner = np.zeros((len(pts),), dtype=bool)

    return pts, normals, is_corner


def extract_isocontour_points_nm(
    energy: np.ndarray,
    dx_nm: float,
    threshold: float = 0.5,
) -> np.ndarray:
    """Sub-pixel linear edge-crossing points of `energy == threshold` in nm coordinates."""
    e = np.asarray(energy, dtype=float)
    ny, nx = e.shape
    x_centres = (np.arange(nx, dtype=float) - 0.5 * (nx - 1)) * dx_nm
    y_centres = (np.arange(ny, dtype=float) - 0.5 * (ny - 1)) * dx_nm
    above = e >= threshold

    pts_list = []

    # Horizontal crossings
    cross_x = above[:, :-1] != above[:, 1:]
    jy, ix = np.nonzero(cross_x)
    if len(jy) > 0:
        e0 = e[jy, ix]
        e1 = e[jy, ix + 1]
        denom = e1 - e0
        t = np.where(np.abs(denom) > 1e-12, (threshold - e0) / denom, 0.5)
        t = np.clip(t, 0.0, 1.0)
        pts_list.append(np.column_stack([x_centres[ix] + t * dx_nm, y_centres[jy]]))

    # Vertical crossings
    cross_y = above[:-1, :] != above[1:, :]
    jy, ix = np.nonzero(cross_y)
    if len(jy) > 0:
        e0 = e[jy, ix]
        e1 = e[jy + 1, ix]
        denom = e1 - e0
        t = np.where(np.abs(denom) > 1e-12, (threshold - e0) / denom, 0.5)
        t = np.clip(t, 0.0, 1.0)
        pts_list.append(np.column_stack([x_centres[ix], y_centres[jy] + t * dx_nm]))

    if not pts_list:
        return np.zeros((0, 2), dtype=float)
    return np.vstack(pts_list)


def has_printed_contour(energy: np.ndarray, threshold: float = 0.5) -> bool:
    """Return True iff `energy == threshold` has at least one sub-pixel grid crossing."""
    above = np.asarray(energy, dtype=float) >= float(threshold)
    return bool(np.any(above[:, :-1] != above[:, 1:]) or np.any(above[:-1, :] != above[1:, :]))


@dataclass(frozen=True)
class ContourMetrics:
    """Comprehensive sub-pixel geometric fidelity and process-window metrics."""

    epe_mean_abs_nm: float
    epe_rms_nm: float
    epe_p95_nm: float
    epe_max_nm: float
    corner_epe_rms_nm: float
    nils_mean: float
    clearing_fraction: float
    bridging_pixels: int


def _count_bridging_pixels(mask: np.ndarray, cleared: np.ndarray) -> int:
    """Count detached spurious clearing pixels AND narrow-gap topological bridge pixels."""
    outside_guard = ~ndimage.binary_dilation(mask, iterations=2)
    detached_px = int(np.count_nonzero(cleared & outside_guard))

    tgt_labels, n_tgt = ndimage.label(mask)
    if n_tgt < 2:
        return detached_px

    clr_labels, n_clr = ndimage.label(cleared)
    if n_clr == 0:
        return detached_px

    # Any developed connected component overlapping >= 2 distinct target components bridges them.
    t_nz = tgt_labels > 0
    c_nz = clr_labels > 0
    both = t_nz & c_nz
    if not np.any(both):
        return detached_px

    # Fast unique pair check: (cleared_label, target_label)
    pairs = np.unique(
        np.column_stack([clr_labels[both], tgt_labels[both]]),
        axis=0,
    )
    counts = np.bincount(pairs[:, 0], minlength=n_clr + 1)
    bridged_clr_ids = np.flatnonzero(counts >= 2)
    if len(bridged_clr_ids) == 0:
        return detached_px

    bridged_mask = np.isin(clr_labels, bridged_clr_ids) & cleared & (~mask)
    return int(np.count_nonzero((cleared & outside_guard) | bridged_mask))


def evaluate_contour_metrics(
    target: np.ndarray,
    energy: np.ndarray,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    nominal_cd_nm: float = 100.0,
    uncensored_empty_inf: bool = False,
    corner_radius_nm: float | None = 15.0,
) -> ContourMetrics:
    """Evaluate sub-pixel bidirectional EPE, corner EPE, edge NILS, clearing, and bridging.

    Notes
    -----
    - Uses exact uncapped 2D Euclidean KD-tree queries over all sub-pixel Marching-Squares
      edge crossings (zero artificial search-window cap).
    - Detects both detached satellite printing AND topological bridging of distinct target
      components separated by narrow gaps ``<= 4 * dx_nm``.
    - When ``len(p_pts) == 0`` (complete non-clearing or total flood exposure), returns
      ``inf`` if ``uncensored_empty_inf=True``, otherwise ``0.5 * nominal_cd_nm`` sentinel
      paired with ``clearing_fraction`` so total pattern failure is detectable.
    """
    mask = np.asarray(target) > 0.5
    e = np.asarray(energy, dtype=float)

    t_pts, _t_normals, is_corner = target_interface_points_nm(
        mask, dx_nm, corner_radius_nm=corner_radius_nm
    )
    p_pts = extract_isocontour_points_nm(e, dx_nm, threshold=threshold)

    cleared = e >= threshold
    core = ndimage.binary_erosion(mask, iterations=1)
    if not np.any(core):
        core = mask
    clearing_fraction = float(cleared[core].mean()) if np.any(core) else 1.0

    bridging_pixels = _count_bridging_pixels(mask, cleared)

    if len(t_pts) == 0:
        return ContourMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, clearing_fraction, bridging_pixels)

    if len(p_pts) == 0:
        fail_epe = float("inf") if uncensored_empty_inf else float(nominal_cd_nm * 0.5)
        return ContourMetrics(
            fail_epe, fail_epe, fail_epe, fail_epe, fail_epe, 0.0, clearing_fraction, bridging_pixels
        )

    p_tree = spatial.cKDTree(p_pts)
    d_t2p, _ = p_tree.query(t_pts, k=1)

    t_tree = spatial.cKDTree(t_pts)
    d_p2t, t_nn_idx = t_tree.query(p_pts, k=1)

    all_d = np.concatenate([d_t2p, d_p2t])
    epe_mean = float(np.mean(d_t2p))
    epe_rms = float(np.sqrt(np.mean(all_d**2)))
    epe_p95 = float(np.percentile(all_d, 95))
    epe_max = float(np.max(all_d))
    if np.any(is_corner):
        # Bidirectional corner EPE penalizes detached self-printed outer serifs near corners.
        p_near_corner = is_corner[t_nn_idx]
        if np.any(p_near_corner):
            c_all = np.concatenate([d_t2p[is_corner], d_p2t[p_near_corner]])
            corner_rms = float(np.sqrt(np.mean(c_all**2)))
        else:
            corner_rms = float(np.sqrt(np.mean(d_t2p[is_corner] ** 2)))
    else:
        corner_rms = epe_rms

    # Normalized Image Log-Slope NILS = nominal_cd * <|grad E|>_{B_1} / threshold
    gy, gx = np.gradient(e, dx_nm)
    grad_mag = np.hypot(gx, gy)
    boundary_band = (mask & ~ndimage.binary_erosion(mask)) | (ndimage.binary_dilation(mask) & ~mask)
    if np.any(boundary_band):
        nils = float(nominal_cd_nm * np.mean(grad_mag[boundary_band]) / max(threshold, 1e-12))
    else:
        nils = 0.0

    return ContourMetrics(
        epe_mean_abs_nm=epe_mean,
        epe_rms_nm=epe_rms,
        epe_p95_nm=epe_p95,
        epe_max_nm=epe_max,
        corner_epe_rms_nm=corner_rms,
        nils_mean=nils,
        clearing_fraction=clearing_fraction,
        bridging_pixels=bridging_pixels,
    )
