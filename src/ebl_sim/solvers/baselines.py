"""Clean-room reference implementations of published & open-source EBL PEC algorithms.

Provenance & Licensing Note:
  All solvers in this module are clean-room mathematical implementations derived
  solely from published equations and public algorithmic specifications:
    - Chang (1975), J. Vac. Sci. Technol. 12(6), 1271 (DOI: 10.1116/1.568515)
    - Mihir Parikh (1978, 1979), J. Vac. Sci. Technol. 15(3), 931 & J. Appl. Phys. 50(6), 4371
      (DOIs: 10.1116/1.569678, 10.1063/1.326423)
    - Kratschmer (1981), J. Vac. Sci. Technol. 19(4), 1264 (DOI: 10.1116/1.571257)
    - Chow et al. (1983), J. Vac. Sci. Technol. B 1(4), 1383 (DOI: 10.1116/1.582705)
    - Owen & Rissman (1983) GHOST, J. Appl. Phys. 54(6), 3573 (DOI: 10.1063/1.332426)
    - Eisenmann et al. (1993) PROXECCO, J. Vac. Sci. Technol. B 11(6), 2741 (DOI: 10.1116/1.586594)
    - Ripin, Connors & Nichol (2018-2026), github.com/nicholgroup/urpec (urpec_v4.m + fracturePoly.m)
    - Nguyen (2021), github.com/looninho/pecebl (GPL-3.0-or-later; zero code copied)
    - Dickreuter & Vollmer (2018), github.com/sdickreuter/EvoDose (GPL-3.0; zero code copied)
    - Yao et al. (2023) PESA, Microelectron. J. 133, 105718 (DOI: 10.1016/j.mejo.2023.105718;
      github.com/LiuGroupHNU/PEC3.0)
  Zero source code was copied from GPL-3.0 or unlicensed repositories.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage

from ebl_sim.solvers.correct import dose_pec as ebl_sim_v0_dose_pec
from ebl_sim.core.fracture import FracturedRect, _extract_exact_manhattan_rects, fracture_dose_map
from ebl_sim.core.simulate import OpenConvolutionOperator


@dataclass(frozen=True)
class PECResult:
    """Standardised output across all baseline and proposed PEC solvers."""

    method: str
    dose: np.ndarray
    exposed_mask: np.ndarray
    continuous_dose: np.ndarray
    patches: list[FracturedRect]
    iterations: int
    meta: dict[str, float | int | str]


def _writability_stats(
    raw_field: np.ndarray,
    active_bool: np.ndarray,
    written_dose: np.ndarray,
    dose_min: float,
    dose_max: float,
) -> dict[str, float]:
    """Compute pre-clipping negative/overshoot fractions and post-quantization dynamic range."""
    if not np.any(active_bool):
        return {
            "raw_min_unclipped": 0.0,
            "raw_max_unclipped": 0.0,
            "neg_dose_fraction": 0.0,
            "sat_dose_fraction": 0.0,
            "dynamic_range": 1.0,
        }
    vals = np.asarray(raw_field, dtype=float)[active_bool]
    neg_frac = float(np.mean(vals < max(0.0, float(dose_min)) - 1e-12))
    sat_frac = float(np.mean(vals > float(dose_max) + 1e-12))
    w_pos = np.asarray(written_dose, dtype=float)[np.asarray(written_dose, dtype=float) > 1e-12]
    dyn = float(w_pos.max() / w_pos.min()) if w_pos.size > 0 else 1.0
    return {
        "raw_min_unclipped": round(float(vals.min()), 5),
        "raw_max_unclipped": round(float(vals.max()), 5),
        "neg_dose_fraction": round(neg_frac, 6),
        "sat_dose_fraction": round(sat_frac, 6),
        "dynamic_range": round(dyn, 4),
    }


def solve_uncorrected(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    base_dose: float = 1.0,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
) -> PECResult:
    """B0: Uncorrected uniform base-dose exposure (Chang 1975 reference)."""
    _ = (psf, dx_nm)
    mask_bool = np.asarray(target) > 0.5
    mask = mask_bool.astype(float)
    raw = mask * float(base_dose)
    q_dose, patches = fracture_dose_map(
        raw, mask, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels
    )
    wstats = _writability_stats(raw, mask_bool, q_dose, dose_min, dose_max)
    return PECResult(
        method="uncorrected",
        dose=q_dose,
        exposed_mask=mask,
        continuous_dose=raw,
        patches=patches,
        iterations=0,
        meta={"family": "none", **wstats},
    )


def solve_pecebl_wiener(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    reg_eps: float = 2.5e-2,
    target_scale: float = 1.0,
    open_boundary: bool = False,
    external_energy: np.ndarray | None = None,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
) -> PECResult:
    """B1 (`looninho/pecebl` + Chow 1983 / Eisenmann 1993 `PROXECCO` paradigm): FFT Wiener PEC.

    - `open_boundary=False, external_energy=None`: periodic FFT grid (`looninho/pecebl`)
      stabilised with Chow et al. (1983) Wiener regularization `reg_eps`.
    - `open_boundary=True, external_energy=...`: `PROXECCO` (Eisenmann et al. 1993) 2x
      zero-padded open-boundary Wiener deconvolution with analytical 2D `erf` macro pedestal
      pre-compensation.
    """
    mask_bool = np.asarray(target) > 0.5
    mask = mask_bool.astype(float)
    if external_energy is not None:
        ext_arr = np.asarray(external_energy, dtype=float)
        e_target = np.maximum(0.0, 2.0 * (float(threshold) * float(target_scale) - ext_arr)) * mask
    else:
        e_target = mask * (2.0 * float(threshold) * float(target_scale))

    if open_boundary:
        ny, nx = mask.shape
        py, px = 2 * ny, 2 * nx
        pad_target = np.zeros((py, px), dtype=float)
        pad_target[:ny, :nx] = e_target
        yy = (np.fft.fftfreq(py) * py) * float(dx_nm)
        xx = (np.fft.fftfreq(px) * px) * float(dx_nm)
        rr = np.hypot(xx[None, :], yy[:, None])
        k_pad = np.asarray(psf.radial(rr), dtype=float) * (float(dx_nm) ** 2)
        k_sum = float(k_pad.sum())
        if k_sum > 1.0:
            k_pad /= k_sum
        k_hat = np.fft.rfft2(k_pad)
        e_hat = np.fft.rfft2(pad_target)
        d_hat = np.conj(k_hat) / (np.abs(k_hat) ** 2 + float(reg_eps)) * e_hat
        raw = np.fft.irfft2(d_hat, s=(py, px))[:ny, :nx]
    else:
        k = psf.kernel(mask.shape, dx_nm)
        k_hat = np.fft.fft2(k)
        e_hat = np.fft.fft2(e_target)
        d_hat = np.conj(k_hat) / (np.abs(k_hat) ** 2 + float(reg_eps)) * e_hat
        raw = np.real(np.fft.ifft2(d_hat))

    raw_clipped = np.clip(raw, dose_min, dose_max) * mask
    q_dose, patches = fracture_dose_map(
        raw_clipped, mask, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels
    )
    wstats = _writability_stats(raw, mask_bool, q_dose, dose_min, dose_max)
    return PECResult(
        method="pecebl_wiener",
        dose=q_dose,
        exposed_mask=mask,
        continuous_dose=raw_clipped,
        patches=patches,
        iterations=1,
        meta={
            "family": "spectral_deconv",
            "reg_eps": float(reg_eps),
            "target_scale": float(target_scale),
            "open_boundary": int(bool(open_boundary)),
            "macro_compensated": int(external_energy is not None),
            **wstats,
        },
    )


def _fracture_urpec_dividexy(
    dose: np.ndarray,
    mask_bool: np.ndarray,
    *,
    d_clear: float,
    dose_min: float = 0.0,
    dose_max: float,
    n_urpec_levels: int = 15,
    frac_num: int = 4,
    min_size_px: int = 2,
    max_depth: int = 10,
) -> tuple[np.ndarray, list[FracturedRect]]:
    """Faithful clean-room `urpec` (`fracturePoly.m` / `DIVIDEXY`) 4x4 directional fracturing."""
    d_min_u = min(float(dose_max), max(float(dose_min), float(d_clear)))
    d_max_u = max(d_min_u, min(float(dose_max), 2.0 * float(d_clear)))
    levels = np.linspace(d_min_u, d_max_u, max(2, int(n_urpec_levels)))
    d_step = float(levels[1] - levels[0]) if len(levels) > 1 else 0.08

    base_rects = _extract_exact_manhattan_rects(mask_bool)
    stack = [(y0, y1, x0, x1, 0) for (y0, y1, x0, x1) in reversed(base_rects)]
    leaves: list[tuple[int, int, int, int]] = []

    while stack:
        y0, y1, x0, x1, depth = stack.pop()
        h_px = y1 - y0
        w_px = x1 - x0
        sub = dose[y0:y1, x0:x1]
        pos_mask = sub > 0.0
        if not np.any(pos_mask):
            leaves.append((y0, y1, x0, x1))
            continue

        # Row-wise X spread and column-wise Y spread over positive interior pixels
        sub_min = np.where(pos_mask, sub, np.inf)
        sub_max = np.where(pos_mask, sub, -np.inf)
        row_sp = sub_max.max(axis=1) - sub_min.min(axis=1)
        xdiff = float(np.max(np.where(np.isfinite(row_sp), row_sp, 0.0)))
        col_sp = sub_max.max(axis=0) - sub_min.min(axis=0)
        ydiff = float(np.max(np.where(np.isfinite(col_sp), col_sp, 0.0)))

        split_x = (depth < max_depth) and (xdiff > d_step) and (w_px / frac_num > min_size_px)
        split_y = (depth < max_depth) and (ydiff > d_step) and (h_px / frac_num > min_size_px)

        if not split_x and not split_y:
            leaves.append((y0, y1, x0, x1))
        else:
            nx_div = frac_num if split_x else 1
            ny_div = frac_num if split_y else 1
            children: list[tuple[int, int, int, int, int]] = []
            for iy in range(ny_div):
                sy0 = y0 + int(np.floor((iy * h_px) / ny_div + 0.5))
                sy1 = y0 + int(np.floor(((iy + 1) * h_px) / ny_div + 0.5))
                if sy1 <= sy0:
                    continue
                for ix in range(nx_div):
                    sx0 = x0 + int(np.floor((ix * w_px) / nx_div + 0.5))
                    sx1 = x0 + int(np.floor(((ix + 1) * w_px) / nx_div + 0.5))
                    if sx1 <= sx0:
                        continue
                    children.append((sy0, sy1, sx0, sx1, depth + 1))
            for ch in reversed(children):
                stack.append(ch)

    q_out = np.zeros_like(dose, dtype=float)
    patches: list[FracturedRect] = []
    for y0, y1, x0, x1 in leaves:
        sub = dose[y0:y1, x0:x1]
        pos = sub[sub > 0.0]
        mean_d = float(pos.mean()) if pos.size > 0 else d_min_u
        best_idx = int(np.argmin(np.abs(levels - mean_d)))
        q_val = float(levels[best_idx])
        q_out[y0:y1, x0:x1] = np.where(mask_bool[y0:y1, x0:x1], q_val, 0.0)
        patches.append(FracturedRect(y0=y0, y1=y1, x0=x0, x1=x1, dose=q_val))

    return q_out, patches


def solve_urpec_richardson(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    iterations: int = 6,
    gain: float = 1.2,
    target_scale: float = 1.0,
    external_energy: np.ndarray | None = None,
    operator: OpenConvolutionOperator | None = None,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
    min_size_px: int = 2,
    faithful_v4: bool = False,
) -> PECResult:
    """B2 (`nicholgroup/urpec` paradigm): interior fixed-point Richardson + recursive fracturing.

    When `faithful_v4=True`, executes exact `urpec_v4.m` + `fracturePoly.m` (`DIVIDEXY`)
    semantics: 6 unclipped gain-1.2 iterations without external macro subtraction, recursive
    4x4/4x1/1x4 directional spread slicing, and 15-level NPGS quantization in `[1.0, 2.0]*D_c`.
    """
    mask_bool = np.asarray(target) > 0.5
    mask = mask_bool.astype(float)
    interior_goal = 2.0 * float(threshold) * float(target_scale)
    ext = None if faithful_v4 else (
        np.asarray(external_energy, dtype=float) if external_energy is not None else None
    )
    op = operator if operator is not None else OpenConvolutionOperator(mask.shape, psf.radial, dx_nm)

    goal_field = (
        np.maximum(ext, interior_goal - ext) * mask
        if ext is not None
        else mask * interior_goal
    )
    dose = (
        np.maximum(0.0, interior_goal - 2.0 * ext) * mask
        if ext is not None
        else mask * interior_goal
    )
    for _ in range(int(iterations)):
        absorbed = op.forward(dose)
        if ext is not None:
            absorbed = absorbed + ext
        dose = (dose + float(gain) * (goal_field - absorbed * mask)) * mask

    unclipped_peak = float(dose.max()) if np.any(mask_bool) else 0.0
    if faithful_v4:
        min_px_v4 = max(1, int(round(10.0 / max(float(dx_nm), 0.5))))
        q_dose, patches = _fracture_urpec_dividexy(
            dose,
            mask_bool,
            d_clear=interior_goal,
            dose_min=dose_min,
            dose_max=dose_max,
            n_urpec_levels=15,
            frac_num=4,
            min_size_px=min_px_v4,
        )
        method_id = "urpec_v4_faithful"
    else:
        q_dose, patches = fracture_dose_map(
            dose,
            mask,
            dose_min=dose_min,
            dose_max=dose_max,
            dose_levels=dose_levels,
            min_size_px=min_size_px,
        )
        method_id = "urpec_richardson"

    wstats = _writability_stats(dose, mask_bool, q_dose, dose_min, dose_max)
    return PECResult(
        method=method_id,
        dose=q_dose,
        exposed_mask=mask,
        continuous_dose=np.clip(dose, dose_min, dose_max) * mask,
        patches=patches,
        iterations=int(iterations),
        meta={
            "family": "interior_fixed_point",
            "unclipped_peak": round(unclipped_peak, 4),
            "target_scale": float(target_scale),
            "macro_compensated": int(ext is not None),
            "faithful_v4": int(bool(faithful_v4)),
            **wstats,
        },
    )


def _partition_subshapes(
    mask: np.ndarray,
    max_block_px: int = 12,
    edge_strip_px: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Partition Manhattan shapes into edge strips and bounded interior sub-rectangles."""
    base = _extract_exact_manhattan_rects(mask > 0.5)
    subrects: list[tuple[int, int, int, int]] = []
    es = max(1, int(edge_strip_px))
    mb = max(2 * es, int(max_block_px))

    def _tile_rect(y0: int, y1: int, x0: int, x1: int) -> None:
        for ys in range(y0, y1, mb):
            ye = min(y1, ys + mb)
            for xs in range(x0, x1, mb):
                xe = min(x1, xs + mb)
                subrects.append((ys, ye, xs, xe))

    for y0, y1, x0, x1 in base:
        h, w = y1 - y0, x1 - x0
        if h > 2 * es and w > 2 * es:
            _tile_rect(y0, y0 + es, x0, x1)
            _tile_rect(y1 - es, y1, x0, x1)
            _tile_rect(y0 + es, y1 - es, x0, x0 + es)
            _tile_rect(y0 + es, y1 - es, x1 - es, x1)
            _tile_rect(y0 + es, y1 - es, x0 + es, x1 - es)
        else:
            _tile_rect(y0, y1, x0, x1)

    return subrects


def solve_parikh_spectre(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    iterations: int = 35,
    target_scale: float = 1.0,
    external_energy: np.ndarray | None = None,
    operator: OpenConvolutionOperator | None = None,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
    analytic_edge_target: bool = False,
    edge_strip_nm: float | None = None,
    max_block_nm: float | None = None,
) -> PECResult:
    """B3 (Mihir Parikh 1978/1979 `SPECTRE` + Kratschmer 1981): sub-shape mean energy solver.

    - `analytic_edge_target=False` (default): classic flat `2 * E_th` sub-shape mean target
      matching Parikh (1978) Eq. (5) dense linear-system benchmark.
    - `analytic_edge_target=True`: Kratschmer (1981) short-range forward-Gaussian analytical
      reference integral `E_ref(Omega_i) = <2*E_th*(G_alpha * T)>_{Omega_i}`, eliminating
      narrow edge-strip overdosing and maintaining resolution invariance across `5 nm -> 2.5 nm`.
    """
    mask_bool = np.asarray(target) > 0.5
    mask = mask_bool.astype(float)
    es_px = (
        max(1, int(round(float(edge_strip_nm) / float(dx_nm))))
        if edge_strip_nm is not None
        else (max(1, int(round(10.0 / float(dx_nm)))) if analytic_edge_target else 2)
    )
    mb_px = (
        max(2 * es_px, int(round(float(max_block_nm) / float(dx_nm))))
        if max_block_nm is not None
        else (max(2 * es_px, int(round(60.0 / float(dx_nm)))) if analytic_edge_target else 12)
    )
    subrects = _partition_subshapes(mask, max_block_px=mb_px, edge_strip_px=es_px)
    if not subrects:
        return solve_uncorrected(target, psf, dx_nm, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels)

    op = operator if operator is not None else OpenConvolutionOperator(mask.shape, psf.radial, dx_nm)
    ext = np.asarray(external_energy, dtype=float) if external_energy is not None else None
    m = len(subrects)
    areas = np.array([(y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in subrects], dtype=float)
    e_goal = 2.0 * float(threshold) * float(target_scale)
    lo_bound = max(dose_min, (dose_max / dose_levels) if (dose_levels and dose_min <= 0.0) else 0.05)

    def _render(vec: np.ndarray) -> np.ndarray:
        canvas = np.zeros_like(mask)
        for val, (y0, y1, x0, x1) in zip(vec, subrects):
            canvas[y0:y1, x0:x1] = val
        return canvas

    def _block_means(field: np.ndarray) -> np.ndarray:
        return np.array(
            [float(field[y0:y1, x0:x1].sum()) / a for (y0, y1, x0, x1), a in zip(subrects, areas)],
            dtype=float,
        )

    if analytic_edge_target:
        alpha_nm = float(getattr(psf, "alpha_nm", 10.0))
        sig_px = max(alpha_nm / (np.sqrt(2.0) * float(dx_nm)), 0.25)
        fwd_shape = ndimage.gaussian_filter(mask, sigma=sig_px, mode="constant", cval=0.0)
        ref_means = _block_means(e_goal * fwd_shape)
        if ext is not None:
            ext_means = _block_means(ext)
            scale_ratio = ref_means / max(e_goal, 1e-9)
            local_goal = np.maximum(0.0, 2.0 * (float(threshold) * float(target_scale) - ext_means) * scale_ratio)
            goal_vec: float | np.ndarray = ext_means + local_goal
            d_vec = np.clip(local_goal * (1.0 + 0.35 * float(getattr(psf, "eta", 0.7))), lo_bound, dose_max)
        else:
            goal_vec = ref_means
            d_vec = np.clip(ref_means * (1.0 + 0.35 * float(getattr(psf, "eta", 0.7))), lo_bound, dose_max)
    else:
        if ext is not None:
            ext_means = _block_means(ext)
            goal_vec = np.maximum(ext_means, e_goal - ext_means)
            d_vec = np.clip(e_goal - 2.0 * ext_means, lo_bound, dose_max)
        else:
            goal_vec = e_goal
            d_vec = np.ones(m, dtype=float) * e_goal

    prev_d = None
    prev_g = None
    for _ in range(int(iterations)):
        dose_img = _render(d_vec)
        e_img = op.forward(dose_img)
        if ext is not None:
            e_img = e_img + ext
        res_vec = _block_means(e_img) - goal_vec
        if float(np.max(np.abs(res_vec))) < 1e-4:
            break
        adj_src = _render(res_vec / areas)
        grad_img = op.adjoint(adj_src)
        g_vec = np.array([float(grad_img[y0:y1, x0:x1].sum()) for y0, y1, x0, x1 in subrects], dtype=float)

        if prev_d is not None and prev_g is not None:
            s = d_vec - prev_d
            y = g_vec - prev_g
            sy = float(np.dot(s, y))
            step = float(np.dot(s, s) / sy) if sy > 1e-12 else 1.5
            step = float(np.clip(step, 0.2, 8.0))
        else:
            step = 1.5

        prev_d = d_vec.copy()
        prev_g = g_vec.copy()
        d_vec = np.clip(d_vec - step * g_vec, lo_bound, dose_max)

    cont_dose = _render(d_vec)
    q_dose, patches = fracture_dose_map(
        cont_dose, mask, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels
    )
    wstats = _writability_stats(cont_dose, mask_bool, q_dose, dose_min, dose_max)
    return PECResult(
        method="parikh_analytic" if analytic_edge_target else "parikh_spectre",
        dose=q_dose,
        exposed_mask=mask,
        continuous_dose=cont_dose,
        patches=patches,
        iterations=int(iterations),
        meta={
            "family": "self_consistent_subshape",
            "subshapes": m,
            "target_scale": float(target_scale),
            "macro_compensated": int(ext is not None),
            "analytic_edge_target": int(bool(analytic_edge_target)),
            **wstats,
        },
    )


def solve_yao_pesa_binary(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    max_iters: int = 16,
    max_shift_px: int = 10,
    external_energy: np.ndarray | None = None,
    operator: OpenConvolutionOperator | None = None,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
) -> PECResult:
    """B5-Pure (Yao et al. 2023 `PESA`, DOI: 10.1016/j.mejo.2023.105718, Algorithm 1 Eqs. 5-13):
    pure binary constant-dose (`D in {0, 1.0}`) 4-directional normal integer edge shift.
    """
    target_bool = np.asarray(target) > 0.5
    ny, nx = target_bool.shape
    if not np.any(target_bool):
        return solve_uncorrected(target, psf, dx_nm, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels)

    op = operator if operator is not None else OpenConvolutionOperator((ny, nx), psf.radial, dx_nm)
    ext = np.asarray(external_energy, dtype=float) if external_energy is not None else None

    # Extract 4 directional boundary pixel lists (y, x, ny_dir, nx_dir)
    edges_y: list[int] = []
    edges_x: list[int] = []
    edges_dy: list[int] = []
    edges_dx: list[int] = []
    for y in range(1, ny - 1):
        for x in range(1, nx - 1):
            if not target_bool[y, x]:
                continue
            if not target_bool[y + 1, x]:
                edges_y.append(y); edges_x.append(x); edges_dy.append(1); edges_dx.append(0)
            if not target_bool[y - 1, x]:
                edges_y.append(y); edges_x.append(x); edges_dy.append(-1); edges_dx.append(0)
            if not target_bool[y, x + 1]:
                edges_y.append(y); edges_x.append(x); edges_dy.append(0); edges_dx.append(1)
            if not target_bool[y, x - 1]:
                edges_y.append(y); edges_x.append(x); edges_dy.append(0); edges_dx.append(-1)

    ey = np.asarray(edges_y, dtype=int)
    ex = np.asarray(edges_x, dtype=int)
    edy = np.asarray(edges_dy, dtype=int)
    edx = np.asarray(edges_dx, dtype=int)
    deltas = np.zeros(len(ey), dtype=int)

    work_mask = target_bool.copy()
    best_mask = target_bool.copy()
    best_xor = ny * nx + 1
    iters_done = 0

    for it in range(int(max_iters)):
        iters_done = it + 1
        e_cur = op.forward(work_mask.astype(float))
        if ext is not None:
            e_cur = e_cur + ext
        dev_bool = e_cur >= float(threshold)
        xor_err = int(np.count_nonzero(dev_bool != target_bool))

        if xor_err < best_xor:
            best_xor = xor_err
            best_mask = work_mask.copy()
        elif it > 1 and xor_err > best_xor:
            break
        if xor_err == 0 or len(ey) == 0:
            break

        out_y = ey + edy
        out_x = ex + edx
        over_mask = (e_cur[out_y, out_x] >= float(threshold)) & (deltas < int(max_shift_px))
        under_mask = (~over_mask) & (e_cur[ey, ex] < float(threshold)) & (deltas > -int(max_shift_px))
        if not np.any(over_mask) and not np.any(under_mask):
            break
        deltas[over_mask] += 1
        deltas[under_mask] -= 1

        next_mask = target_bool.copy()
        # Outward grow (deltas < 0) with anti-collision 1-px guard
        grow_idx = np.flatnonzero(deltas < 0)
        for k in grow_idx:
            g_steps = int(-deltas[k])
            yk, xk, dyk, dxk = int(ey[k]), int(ex[k]), int(edy[k]), int(edx[k])
            for s in range(1, g_steps + 1):
                gy, gx = yk + s * dyk, xk + s * dxk
                if gy <= 0 or gy >= ny - 1 or gx <= 0 or gx >= nx - 1:
                    break
                ly, lx = gy + dyk, gx + dxk
                if 0 <= ly < ny and 0 <= lx < nx and target_bool[ly, lx]:
                    break
                next_mask[gy, gx] = True

        # Inward shrink (deltas > 0) preserving 1-px core spine
        shrink_idx = np.flatnonzero(deltas > 0)
        for k in shrink_idx:
            s_steps = int(deltas[k])
            yk, xk, dyk, dxk = int(ey[k]), int(ex[k]), int(edy[k]), int(edx[k])
            for s in range(s_steps):
                sy, sx = yk - s * dyk, xk - s * dxk
                if sy < 0 or sy >= ny or sx < 0 or sx >= nx:
                    break
                by, bx = sy - dyk, sx - dxk
                if by < 0 or by >= ny or bx < 0 or bx >= nx or not target_bool[by, bx]:
                    break
                next_mask[sy, sx] = False

        if np.array_equal(next_mask, work_mask):
            break
        work_mask = next_mask

    bin_dose = float(np.clip(1.0, max(float(dose_min), 1e-6), float(dose_max)))
    best_flt = best_mask.astype(float) * bin_dose
    q_dose, patches = fracture_dose_map(
        best_flt, best_mask.astype(float), dose_min=dose_min, dose_max=max(bin_dose, float(dose_max)), dose_levels=None
    )
    wstats = _writability_stats(best_flt, best_mask, q_dose, dose_min, dose_max)
    return PECResult(
        method="yao_pesa_binary",
        dose=q_dose,
        exposed_mask=best_flt,
        continuous_dose=best_flt,
        patches=patches,
        iterations=iters_done,
        meta={
            "family": "pure_binary_edge_shift_pesa",
            "best_xor_px": best_xor,
            "macro_compensated": int(ext is not None),
            **wstats,
        },
    )


def solve_evodose_ea(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    generations: int = 30,
    pop_mu: int = 10,
    pop_lambda: int = 24,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
    seed: int = 42,
) -> PECResult:
    """B4 (`sdickreuter/EvoDose` paradigm): outline checkpoint evolutionary dose search."""
    mask_bool = np.asarray(target) > 0.5
    mask = mask_bool.astype(float)
    subrects = _partition_subshapes(mask, max_block_px=16, edge_strip_px=3)
    if not subrects:
        return solve_uncorrected(target, psf, dx_nm, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels)

    op = OpenConvolutionOperator(mask.shape, psf.radial, dx_nm)
    rng = np.random.default_rng(seed)

    hx_y, hx_x = np.nonzero(mask_bool[:, :-1] != mask_bool[:, 1:])
    vy_y, vy_x = np.nonzero(mask_bool[:-1, :] != mask_bool[1:, :])

    lo_bound = max(dose_min, (dose_max / dose_levels) if (dose_levels and dose_min <= 0.0) else 0.05)
    m = len(subrects)

    def _render(vec: np.ndarray) -> np.ndarray:
        canvas = np.zeros_like(mask)
        for val, (y0, y1, x0, x1) in zip(vec, subrects):
            canvas[y0:y1, x0:x1] = val
        return canvas

    def _fitness(vec: np.ndarray) -> float:
        e = op.forward(_render(vec))
        errs = []
        if len(hx_y) > 0:
            errs.append(0.5 * (e[hx_y, hx_x] + e[hx_y, hx_x + 1]) - threshold)
        if len(vy_y) > 0:
            errs.append(0.5 * (e[vy_y, vy_x] + e[vy_y + 1, vy_x]) - threshold)
        if not errs:
            return 0.0
        all_err = np.concatenate(errs)
        under_core = np.maximum(0.0, threshold - e[mask_bool])
        return float(np.mean(all_err**2) + 0.5 * np.mean(under_core**2) + 0.005 * np.var(vec))

    parents = np.clip(
        rng.normal(loc=1.25, scale=0.25, size=(pop_mu, m)),
        lo_bound,
        dose_max,
    )
    parents[0] = np.clip(1.0, lo_bound, dose_max)
    parent_scores = np.array([_fitness(ind) for ind in parents])

    sigma = 0.22 * (dose_max - lo_bound)
    for gen in range(int(generations)):
        cur_sigma = sigma * (0.94**gen)
        children = np.empty((pop_lambda, m), dtype=float)
        for k in range(pop_lambda):
            p1, p2 = rng.choice(pop_mu, size=2, replace=True)
            alpha = rng.random(m) < 0.5
            child = np.where(alpha, parents[p1], parents[p2])
            mut_mask = rng.random(m) < max(0.25, 2.0 / max(m, 1))
            child = child + mut_mask * rng.normal(0.0, cur_sigma, size=m)
            children[k] = np.clip(child, lo_bound, dose_max)

        child_scores = np.array([_fitness(ind) for ind in children])
        pool = np.vstack([parents, children])
        pool_scores = np.concatenate([parent_scores, child_scores])
        best_idx = np.argsort(pool_scores)[:pop_mu]
        parents = pool[best_idx]
        parent_scores = pool_scores[best_idx]

    best_dose = _render(parents[0])
    q_dose, patches = fracture_dose_map(
        best_dose, mask, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels
    )
    wstats = _writability_stats(best_dose, mask_bool, q_dose, dose_min, dose_max)
    return PECResult(
        method="evodose_ea",
        dose=q_dose,
        exposed_mask=mask,
        continuous_dose=best_dose,
        patches=patches,
        iterations=int(generations),
        meta={"family": "evolutionary_checkpoint", "evals": int(pop_mu + generations * pop_lambda), **wstats},
    )


def solve_hnu_pesa(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    outer_rounds: int = 4,
    dose_iters: int = 12,
    external_energy: np.ndarray | None = None,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
) -> PECResult:
    """B5 (`LiuGroupHNU/PEC3.0` hybrid extension): Manhattan dose + edge shift."""
    target_bool = np.asarray(target) > 0.5
    op = OpenConvolutionOperator(target_bool.shape, psf.radial, dx_nm)
    ext = np.asarray(external_energy, dtype=float) if external_energy is not None else None
    work_mask = target_bool.copy()

    best_mask = work_mask.copy()
    best_dose = work_mask.astype(float)
    best_hn = float("inf")

    labeled, n_comp = ndimage.label(target_bool)

    def _compute_dose_on_mask(m_bool: np.ndarray) -> np.ndarray:
        m_flt = m_bool.astype(float)
        d = m_flt.copy()
        edge_band = m_bool & ~ndimage.binary_erosion(m_bool)
        for _ in range(int(dose_iters)):
            e = op.forward(d)
            if ext is not None:
                e = e + ext
            goal_edge = threshold + 0.05
            err = np.zeros_like(d)
            err[edge_band] = goal_edge - e[edge_band]
            core = m_bool & ~edge_band
            err[core] = np.maximum(0.0, (threshold + 0.15) - e[core])
            d = np.clip(d + 0.9 * op.adjoint(err), dose_min, dose_max) * m_flt
        return d

    rounds_done = 0
    for r in range(int(outer_rounds)):
        rounds_done = r + 1
        d_cur = _compute_dose_on_mask(work_mask)
        e_cur = op.forward(d_cur)
        if ext is not None:
            e_cur = e_cur + ext

        hx_y, hx_x = np.nonzero(target_bool[:, :-1] != target_bool[:, 1:])
        vy_y, vy_x = np.nonzero(target_bool[:-1, :] != target_bool[1:, :])
        errs = []
        if len(hx_y) > 0:
            errs.append(np.abs(0.5 * (e_cur[hx_y, hx_x] + e_cur[hx_y, hx_x + 1]) - threshold))
        if len(vy_y) > 0:
            errs.append(np.abs(0.5 * (e_cur[vy_y, vy_x] + e_cur[vy_y + 1, vy_x]) - threshold))
        hn = float(np.mean(np.concatenate(errs))) if errs else 0.0

        if hn < best_hn - 1e-5:
            best_hn = hn
            best_mask = work_mask.copy()
            best_dose = d_cur.copy()
        else:
            break

        under_thresh = threshold - 0.035
        over_thresh = threshold + 0.045

        cand_outer = ndimage.binary_dilation(work_mask) & ~work_mask
        grow = cand_outer & (e_cur < under_thresh) & ndimage.binary_dilation(target_bool, iterations=2)
        if n_comp > 1:
            comp_dil = np.zeros_like(labeled)
            safe = np.ones_like(work_mask)
            for cid in range(1, n_comp + 1):
                d_c = ndimage.binary_dilation(labeled == cid, iterations=2)
                safe &= ~((comp_dil > 0) & d_c)
                comp_dil = np.where(d_c, cid, comp_dil)
            grow &= safe

        inner_edge = work_mask & ~ndimage.binary_erosion(work_mask)
        core_keep = ndimage.binary_erosion(work_mask, iterations=1)
        has_core = ndimage.binary_dilation(core_keep, iterations=1)
        shrink = inner_edge & has_core & (e_cur > over_thresh)

        next_mask = (work_mask | grow) & ~shrink
        if np.array_equal(next_mask, work_mask):
            break
        work_mask = next_mask

    q_dose, patches = fracture_dose_map(
        best_dose, best_mask, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels
    )
    wstats = _writability_stats(best_dose, best_mask, q_dose, dose_min, dose_max)
    return PECResult(
        method="hnu_pesa",
        dose=q_dose,
        exposed_mask=best_mask.astype(float),
        continuous_dose=best_dose,
        patches=patches,
        iterations=rounds_done * int(dose_iters),
        meta={
            "family": "manhattan_dose_shape_pesa",
            "pesa_rounds": rounds_done,
            "best_hn": round(best_hn, 5),
            "macro_compensated": int(ext is not None),
            **wstats,
        },
    )


def solve_ebl_sim_v0(
    target: np.ndarray,
    psf,
    dx_nm: float,
    *,
    threshold: float = 0.5,
    iterations: int = 60,
    dose_min: float = 0.0,
    dose_max: float = 2.5,
    dose_levels: int | None = 64,
) -> PECResult:
    """Internal repository v0 baseline (`ebl_sim.correct.dose_pec` prototype)."""
    mask_bool = np.asarray(target) > 0.5
    mask = mask_bool.astype(float)
    cont = ebl_sim_v0_dose_pec(
        mask,
        psf,
        dx_nm,
        threshold=threshold,
        dose_min=dose_min,
        dose_max=dose_max,
        iterations=iterations,
        dose_levels=None,
    )
    q_dose, patches = fracture_dose_map(
        cont, mask, dose_min=dose_min, dose_max=dose_max, dose_levels=dose_levels
    )
    wstats = _writability_stats(cont, mask_bool, q_dose, dose_min, dose_max)
    return PECResult(
        method="ebl_sim_v0",
        dose=q_dose,
        exposed_mask=mask,
        continuous_dose=cont,
        patches=patches,
        iterations=int(iterations),
        meta={"family": "double_ring_periodic_pgd", **wstats},
    )
