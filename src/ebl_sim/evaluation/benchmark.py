"""Standardised EBL PEC benchmark suite across published literature PEC baselines.

Strictly separates solver execution from the independent forward evaluation oracle:
  - Every solver receives identical hardware limits (`dose_max`, `dose_levels`, `threshold`).
  - Ground-truth absorbed energy is evaluated independently via exact non-periodic open-space
    fine-grid convolution plus exact closed-form 2D `erf` integrals for macroscopic 100 kV pads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable

import numpy as np

from ebl_sim.solvers.baselines import (
    PECResult,
    solve_ebl_sim_v0,
    solve_evodose_ea,
    solve_hnu_pesa,
    solve_parikh_spectre,
    solve_pecebl_wiener,
    solve_uncorrected,
    solve_urpec_richardson,
)
from ebl_sim.core.layout import Grid
from ebl_sim.evaluation.metrics import ContourMetrics, evaluate_contour_metrics, subpixel_width_nm
from ebl_sim.core.psf import DoubleGaussian
from ebl_sim.core.simulate import OpenConvolutionOperator


def _fill_box_px(canvas: np.ndarray, cy: int, cx: int, hy0: int, hy1: int, hx0: int, hx1: int) -> None:
    """Fill exact pixel box [cy+hy0 : cy+hy1, cx+hx0 : cx+hx1] cleanly within bounds."""
    ny, nx = canvas.shape
    y0, y1 = max(0, cy + hy0), min(ny, cy + hy1)
    x0, x1 = max(0, cx + hx0), min(nx, cx + hx1)
    if y1 > y0 and x1 > x0:
        canvas[y0:y1, x0:x1] = 1.0


@dataclass(frozen=True)
class BenchmarkCase:
    """One reproducible geometry + voltage/PSF test scenario."""

    case_id: str
    regime: str
    description: str
    grid: Grid
    psf: DoubleGaussian
    target: np.ndarray
    nominal_cd_nm: float
    threshold: float = 0.5
    macro_rects_nm: tuple[tuple[float, float, float, float, float], ...] = ()
    macro_field_size_nm: float = 80000.0
    probe_fn: Callable[[np.ndarray, Grid, float], dict[str, float]] | None = field(
        default=None, repr=False, compare=False
    )

    def macro_coarse_grid(self, coarse_factor: int = 16) -> tuple[tuple[int, int], np.ndarray] | tuple[None, None]:
        """Rasterise external macro pads onto the coarse multi-scale grid (for multiscale solvers)."""
        if not self.macro_rects_nm:
            return None, None
        dx_c = self.grid.dx_nm * coarse_factor
        nc = int(np.ceil(self.macro_field_size_nm / dx_c))
        if nc % 2 == 0:
            nc += 1
        xc = (np.arange(nc, dtype=float) - (nc - 1) / 2.0) * dx_c
        yc = (np.arange(nc, dtype=float) - (nc - 1) / 2.0) * dx_c
        xxc, yyc = np.meshgrid(xc, yc)
        bg = np.zeros((nc, nc), dtype=float)
        for x0, x1, y0, y1, d_val in self.macro_rects_nm:
            in_rect = (xxc >= x0) & (xxc <= x1) & (yyc >= y0) & (yyc <= y1)
            bg = np.where(in_rect, d_val, bg)
        return (nc, nc), bg

    def reference_energy(self, fine_dose: np.ndarray) -> np.ndarray:
        """Independent exact open-space forward oracle (fine zero-padded FFT + exact analytic macro erf)."""
        e_local = OpenConvolutionOperator(self.grid.shape, self.psf.radial, self.grid.dx_nm).forward(
            fine_dose
        )
        if not self.macro_rects_nm:
            return e_local
        xx, yy = self.grid.coordinates()
        e_macro = np.zeros_like(e_local)
        for x0, x1, y0, y1, d_val in self.macro_rects_nm:
            e_macro += self.psf.analytic_rect_energy(xx, yy, (x0, x1, y0, y1), dose=d_val)
        return e_local + e_macro


@dataclass(frozen=True)
class BenchmarkRecord:
    """Quantitative benchmark metrics for one (case, solver) pair."""

    case_id: str
    regime: str
    method: str
    epe_mean_nm: float
    epe_rms_nm: float
    epe_p95_nm: float
    epe_max_nm: float
    corner_epe_rms_nm: float
    nils_mean: float
    clearing_fraction: float
    bridging_pixels: int
    write_time_factor: float
    dose_peak: float
    num_shapes: int
    runtime_ms: float
    probes: dict[str, float]


def build_standard_cases() -> list[BenchmarkCase]:
    """Construct the canonical 2-regime (30 kV & 100 kV) x multi-geometry benchmark suite."""
    dx = 5.0
    psf_30kv = DoubleGaussian(alpha_nm=10.0, beta_nm=2850.0, eta=0.67)  # Classic Si / PMMA 30 kV
    psf_100kv = DoubleGaussian(alpha_nm=10.0, beta_nm=30000.0, eta=0.85)  # 100 kV long-range backscatter

    cases: list[BenchmarkCase] = []

    g_std = Grid(shape=(241, 241), dx_nm=dx)
    cy, cx = 120, 120

    # G1: 50 nm isolated narrow line (10 px wide x 170 px tall)
    t_iso50 = g_std.blank()
    _fill_box_px(t_iso50, cy, cx, -85, 85, -5, 5)

    def _probe_iso50(e: np.ndarray, g: Grid, th: float) -> dict[str, float]:
        cd = subpixel_width_nm(e[cy], g.dx_nm, threshold=th, centre_idx=cx)
        return {"cd_nm": round(cd, 3), "cd_err_nm": round(abs(cd - 50.0), 3)}

    # G2: 80 nm 1:1 dense line-space array (7 lines, 16 px width, 32 px = 160 nm pitch)
    t_dense80 = g_std.blank()
    for k in range(-3, 4):
        _fill_box_px(t_dense80, cy, cx + k * 32, -85, 85, -8, 8)

    def _probe_dense80(e: np.ndarray, g: Grid, th: float) -> dict[str, float]:
        cd_mid = subpixel_width_nm(e[cy], g.dx_nm, threshold=th, centre_idx=cx)
        cd_edge = subpixel_width_nm(e[cy], g.dx_nm, threshold=th, centre_idx=cx + 3 * 32)
        return {"cd_center_nm": round(cd_mid, 3), "array_edge_bias_nm": round(abs(cd_mid - cd_edge), 3)}

    # G3: True backscatter-scale within-field Iso-Dense transition (2.05 um x 5.20 um @ 10 nm grid:
    #     2.2 x 1.7 um large pad on left + adjacent 80 nm line @ 100 nm gap + isolated 80 nm line 2.4 um away)
    g_isodense = Grid(shape=(205, 521), dx_nm=10.0)
    cyi, cxi = 102, 260
    t_isodense = g_isodense.blank()
    _fill_box_px(t_isodense, cyi, cxi, -85, 85, -245, -25)
    prox_idx = cxi - 11
    _fill_box_px(t_isodense, cyi, cxi, -85, 85, -15, -7)
    iso_idx = cxi + 230
    _fill_box_px(t_isodense, cyi, cxi, -85, 85, 226, 234)

    def _probe_isodense(e: np.ndarray, g: Grid, th: float) -> dict[str, float]:
        cd_prox = subpixel_width_nm(e[cyi], g.dx_nm, threshold=th, centre_idx=prox_idx)
        cd_iso = subpixel_width_nm(e[cyi], g.dx_nm, threshold=th, centre_idx=iso_idx)
        return {
            "cd_prox_nm": round(cd_prox, 3),
            "cd_iso_nm": round(cd_iso, 3),
            "iso_dense_bias_nm": round(abs(cd_prox - cd_iso), 3),
        }

    # G4: Head-to-head 100 nm line-end gap (60 nm = 12 px vertical gap at centre)
    t_line_end = g_std.blank()
    _fill_box_px(t_line_end, cy, cx, -95, -6, -10, 10)
    _fill_box_px(t_line_end, cy, cx, 6, 95, -10, 10)

    def _probe_line_end(e: np.ndarray, g: Grid, th: float) -> dict[str, float]:
        col = e[:, cx]
        if col[cy] >= th:
            return {"gap_nm": 0.0, "les_err_nm": 60.0}
        up = cy
        while up > 0 and col[up] < th:
            up -= 1
        dn = cy
        while dn < len(col) - 1 and col[dn] < th:
            dn += 1
        if up == 0 or dn == len(col) - 1:
            return {"gap_nm": 999.0, "les_err_nm": 999.0}
        y_top = up + (col[up] - th) / max(col[up] - col[up + 1], 1e-12)
        y_bot = (dn - 1) + (th - col[dn - 1]) / max(col[dn] - col[dn - 1], 1e-12)
        gap_nm = float((y_bot - y_top) * g.dx_nm)
        return {"gap_nm": round(gap_nm, 3), "les_err_nm": round(abs(gap_nm - 60.0), 3)}

    # G5: 90-degree L-corner interconnect (100 nm = 20 px arm width)
    t_lcorner = g_std.blank()
    _fill_box_px(t_lcorner, cy, cx, -80, 20, -60, -40)
    _fill_box_px(t_lcorner, cy, cx, 0, 20, -60, 70)

    # G6: 80 nm 2D Contact-Hole array (3x3 dense @ 160 nm pitch + 1 isolated hole)
    g_wide = Grid(shape=(241, 321), dx_nm=dx)
    cyw, cxw = 120, 160
    t_contacts = g_wide.blank()
    for iy in (-1, 0, 1):
        for ix in (-1, 0, 1):
            _fill_box_px(t_contacts, cyw + iy * 32, cxw - 55 + ix * 32, -8, 8, -8, 8)
    _fill_box_px(t_contacts, cyw, cxw + 105, -8, 8, -8, 8)

    # --- 30 kV Suite (G1..G6) ---
    cases.extend([
        BenchmarkCase("G1_iso_line_50nm", "30kV_Si", "50 nm isolated line", g_std, psf_30kv, t_iso50, 50.0, probe_fn=_probe_iso50),
        BenchmarkCase("G2_dense_1to1_80nm", "30kV_Si", "80 nm 1:1 dense lines (7x)", g_std, psf_30kv, t_dense80, 80.0, probe_fn=_probe_dense80),
        BenchmarkCase("G3_iso_dense_pad_80nm", "30kV_Si", "80 nm line near 2.2 um pad vs far iso line", g_isodense, psf_30kv, t_isodense, 80.0, probe_fn=_probe_isodense),
        BenchmarkCase("G4_line_end_gap_60nm", "30kV_Si", "100 nm head-to-head line-end (60 nm gap)", g_std, psf_30kv, t_line_end, 100.0, probe_fn=_probe_line_end),
        BenchmarkCase("G5_l_corner_100nm", "30kV_Si", "100 nm 90-deg L-corner", g_std, psf_30kv, t_lcorner, 100.0),
        BenchmarkCase("G6_contacts_80nm", "30kV_Si", "80 nm 3x3 dense + 1 iso contact holes", g_wide, psf_30kv, t_contacts, 80.0),
    ])

    # --- 100 kV Suite (G7..G10): external macro pads strictly outside fine ROI (|x| >= 3200 nm) ---
    macro_heavy_surround = (
        (-36000.0, -3200.0, -32000.0, 32000.0, 0.95),   # Left external 32.8x64 um macro pad
        (3200.0, 36000.0, -32000.0, 32000.0, 0.95),     # Right external 32.8x64 um macro pad
    )
    macro_one_sided_edge = (
        (-38000.0, -3200.0, -34000.0, 34000.0, 1.00),   # Single-sided external 34.8x68 um macro pad on left
    )

    cases.extend([
        BenchmarkCase(
            "G7_100kv_open_lcorner",
            "100kV_Si",
            "100 nm L-corner in 100 kV open field (0% macro fill: severe backscatter loss)",
            g_std,
            psf_100kv,
            t_lcorner,
            100.0,
            macro_rects_nm=(),
        ),
        BenchmarkCase(
            "G8_100kv_open_line_end",
            "100kV_Si",
            "100 nm line-end 60 nm gap in 100 kV open field (0% macro fill)",
            g_std,
            psf_100kv,
            t_line_end,
            100.0,
            macro_rects_nm=(),
            probe_fn=_probe_line_end,
        ),
        BenchmarkCase(
            "G9_100kv_heavy_macro_dense80",
            "100kV_Si",
            "80 nm dense lines flanked by external 64 um 100 kV macro pads (E_macro ~ 0.28)",
            g_std,
            psf_100kv,
            t_dense80,
            80.0,
            macro_rects_nm=macro_heavy_surround,
            probe_fn=_probe_dense80,
        ),
        BenchmarkCase(
            "G10_100kv_macro_edge_isodense",
            "100kV_Si",
            "Iso-dense lines next to external 68 um 100 kV macro ground plane",
            g_isodense,
            psf_100kv,
            t_isodense,
            80.0,
            macro_rects_nm=macro_one_sided_edge,
            probe_fn=_probe_isodense,
        ),
    ])
    return cases


def default_solver_registry(
    *,
    dose_max: float = 2.5,
    dose_levels: int = 64,
    include_evodose: bool = True,
) -> dict[str, Callable[[BenchmarkCase], PECResult]]:
    """Return uniform callable wrappers for all clean-room literature PEC baselines."""
    solvers: dict[str, Callable[[BenchmarkCase], PECResult]] = {
        "uncorrected": lambda c: solve_uncorrected(
            c.target, c.psf, c.grid.dx_nm, dose_max=dose_max, dose_levels=dose_levels
        ),
        "pecebl_wiener": lambda c: solve_pecebl_wiener(
            c.target, c.psf, c.grid.dx_nm, threshold=c.threshold, dose_max=dose_max, dose_levels=dose_levels
        ),
        "urpec_richardson": lambda c: solve_urpec_richardson(
            c.target, c.psf, c.grid.dx_nm, threshold=c.threshold, dose_max=dose_max, dose_levels=dose_levels
        ),
        "parikh_spectre": lambda c: solve_parikh_spectre(
            c.target, c.psf, c.grid.dx_nm, threshold=c.threshold, dose_max=dose_max, dose_levels=dose_levels
        ),
    }
    if include_evodose:
        solvers["evodose_ea"] = lambda c: solve_evodose_ea(
            c.target, c.psf, c.grid.dx_nm, threshold=c.threshold, dose_max=dose_max, dose_levels=dose_levels
        )
    solvers["hnu_pesa"] = lambda c: solve_hnu_pesa(
        c.target, c.psf, c.grid.dx_nm, threshold=c.threshold, dose_max=dose_max, dose_levels=dose_levels
    )
    solvers["ebl_sim_v0"] = lambda c: solve_ebl_sim_v0(
        c.target, c.psf, c.grid.dx_nm, threshold=c.threshold, dose_max=dose_max, dose_levels=dose_levels
    )

    return solvers


def run_benchmark(
    cases: list[BenchmarkCase] | None = None,
    solvers: dict[str, Callable[[BenchmarkCase], PECResult]] | None = None,
) -> list[BenchmarkRecord]:
    """Execute benchmark matrix and evaluate every output with the independent reference oracle."""
    if cases is None:
        cases = build_standard_cases()
    if solvers is None:
        solvers = default_solver_registry()

    records: list[BenchmarkRecord] = []
    for case in cases:
        target_area = max(float(np.count_nonzero(case.target > 0.5)), 1.0)
        for name, solver_fn in solvers.items():
            t0 = time.perf_counter()
            res = solver_fn(case)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            ref_e = case.reference_energy(res.dose)
            cm: ContourMetrics = evaluate_contour_metrics(
                case.target,
                ref_e,
                case.grid.dx_nm,
                threshold=case.threshold,
                nominal_cd_nm=case.nominal_cd_nm,
            )
            probes = case.probe_fn(ref_e, case.grid, case.threshold) if case.probe_fn else {}
            wtf = float(res.dose.sum() / target_area)
            peak = float(res.dose.max()) if res.dose.size > 0 else 0.0

            records.append(
                BenchmarkRecord(
                    case_id=case.case_id,
                    regime=case.regime,
                    method=name,
                    epe_mean_nm=round(cm.epe_mean_abs_nm, 3),
                    epe_rms_nm=round(cm.epe_rms_nm, 3),
                    epe_p95_nm=round(cm.epe_p95_nm, 3),
                    epe_max_nm=round(cm.epe_max_nm, 3),
                    corner_epe_rms_nm=round(cm.corner_epe_rms_nm, 3),
                    nils_mean=round(cm.nils_mean, 3),
                    clearing_fraction=round(cm.clearing_fraction, 4),
                    bridging_pixels=cm.bridging_pixels,
                    write_time_factor=round(wtf, 3),
                    dose_peak=round(peak, 3),
                    num_shapes=len(res.patches),
                    runtime_ms=round(dt_ms, 2),
                    probes=probes,
                )
            )
    return records


def summarize_by_regime(records: list[BenchmarkRecord]) -> dict[str, list[dict[str, float | int | str]]]:
    """Aggregate mean metrics per solver grouped by voltage regime (`30kV_Si`, `100kV_Si`)."""
    regimes: list[str] = []
    methods: list[str] = []
    for r in records:
        if r.regime not in regimes:
            regimes.append(r.regime)
        if r.method not in methods:
            methods.append(r.method)

    out: dict[str, list[dict[str, float | int | str]]] = {}
    for reg in regimes:
        rows = []
        for m in methods:
            sub = [r for r in records if r.regime == reg and r.method == m]
            if not sub:
                continue
            rows.append({
                "method": m,
                "cases": len(sub),
                "epe_rms_nm": round(float(np.mean([r.epe_rms_nm for r in sub])), 2),
                "epe_max_nm": round(float(np.mean([r.epe_max_nm for r in sub])), 2),
                "corner_epe_nm": round(float(np.mean([r.corner_epe_rms_nm for r in sub])), 2),
                "nils": round(float(np.mean([r.nils_mean for r in sub])), 2),
                "bridging_px": int(sum(r.bridging_pixels for r in sub)),
                "write_time_x": round(float(np.mean([r.write_time_factor for r in sub])), 2),
                "avg_shapes": round(float(np.mean([r.num_shapes for r in sub])), 1),
                "avg_ms": round(float(np.mean([r.runtime_ms for r in sub])), 1),
            })
        out[reg] = rows
    return out


def run_grid_convergence_check(
    *,
    case_ids: tuple[str, ...] = (
        "G1_iso_line_50nm",
        "G2_dense_1to1_80nm",
        "G4_line_end_gap_60nm",
        "G5_l_corner_100nm",
        "G7_100kv_open_lcorner",
        "G9_100kv_heavy_macro_dense80",
    ),
    dose_max: float = 2.5,
    dose_levels: int = 64,
) -> dict[str, object]:
    """Compare same-case EPE at coarse pitch (5.0 nm) vs 2x fine pitch (2.5 nm).

    Quantifies spatial discretization uncertainty so sub-nanometer iso-operator residuals
    are reported with explicit grid-discretization error bounds.
    """
    from ebl_sim.solvers.baselines import solve_yao_pesa_binary

    selected = [c for c in build_standard_cases() if c.case_id in set(case_ids)]
    rows: list[dict[str, float | str]] = []
    multilevel_diffs: list[float] = []

    for c in selected:
        dx_c = float(c.grid.dx_nm)
        dx_f = 0.5 * dx_c
        ny_c, nx_c = c.grid.shape
        tgt_c = c.target
        tgt_f = np.repeat(np.repeat(tgt_c, 2, axis=0), 2, axis=1)

        op_c = OpenConvolutionOperator(tgt_c.shape, c.psf.radial, dx_c)
        op_f = OpenConvolutionOperator(tgt_f.shape, c.psf.radial, dx_f)

        ext_c: np.ndarray | None = None
        ext_f: np.ndarray | None = None
        if c.macro_rects_nm:
            xxc, yyc = c.grid.coordinates()
            ext_c = np.zeros_like(xxc)
            for x0, x1, y0, y1, dv in c.macro_rects_nm:
                ext_c += c.psf.analytic_rect_energy(xxc, yyc, (x0, x1, y0, y1), dose=dv)

            xf = np.empty(2 * nx_c, dtype=float)
            yf = np.empty(2 * ny_c, dtype=float)
            xf[0::2] = c.grid.x - 0.25 * dx_c
            xf[1::2] = c.grid.x + 0.25 * dx_c
            yf[0::2] = c.grid.y - 0.25 * dx_c
            yf[1::2] = c.grid.y + 0.25 * dx_c
            xxf, yyf = np.meshgrid(xf, yf)
            ext_f = np.zeros_like(xxf)
            for x0, x1, y0, y1, dv in c.macro_rects_nm:
                ext_f += c.psf.analytic_rect_energy(xxf, yyf, (x0, x1, y0, y1), dose=dv)

        solver_specs = [
            (
                "uncorrected",
                True,
                lambda t, dx, op, ext: solve_uncorrected(
                    t, c.psf, dx, dose_max=dose_max, dose_levels=dose_levels
                ),
            ),
            (
                "pecebl_periodic",
                True,
                lambda t, dx, op, ext: solve_pecebl_wiener(
                    t, c.psf, dx, threshold=c.threshold, dose_max=dose_max, dose_levels=dose_levels
                ),
            ),
            (
                "proxecco_open_macro",
                True,
                lambda t, dx, op, ext: solve_pecebl_wiener(
                    t, c.psf, dx, threshold=c.threshold,
                    open_boundary=True, external_energy=ext,
                    dose_max=dose_max, dose_levels=dose_levels,
                ),
            ),
            (
                "urpec_v4_faithful",
                True,
                lambda t, dx, op, ext: solve_urpec_richardson(
                    t, c.psf, dx, threshold=c.threshold, operator=op,
                    dose_max=dose_max, dose_levels=dose_levels, faithful_v4=True,
                ),
            ),
            (
                "parikh_analytic",
                True,
                lambda t, dx, op, ext: solve_parikh_spectre(
                    t, c.psf, dx, threshold=c.threshold, external_energy=ext, operator=op,
                    dose_max=dose_max, dose_levels=dose_levels,
                    analytic_edge_target=True, edge_strip_nm=10.0, max_block_nm=60.0,
                ),
            ),
            (
                "yao_pesa_binary",
                False,
                lambda t, dx, op, ext: solve_yao_pesa_binary(
                    t, c.psf, dx, threshold=c.threshold, external_energy=ext, operator=op,
                    max_shift_px=max(10, int(round(50.0 / dx))),
                ),
            ),
        ]

        for s_name, is_multilevel, fn in solver_specs:
            rc = fn(tgt_c, dx_c, op_c, ext_c)
            rf = fn(tgt_f, dx_f, op_f, ext_f)
            ec = op_c.forward(rc.dose) + (ext_c if ext_c is not None else 0.0)
            ef = op_f.forward(rf.dose) + (ext_f if ext_f is not None else 0.0)
            mc = evaluate_contour_metrics(tgt_c, ec, dx_c, threshold=c.threshold, nominal_cd_nm=c.nominal_cd_nm)
            mf = evaluate_contour_metrics(tgt_f, ef, dx_f, threshold=c.threshold, nominal_cd_nm=c.nominal_cd_nm)
            abs_diff = abs(float(mc.epe_rms_nm - mf.epe_rms_nm))
            if is_multilevel:
                multilevel_diffs.append(abs_diff)
            rows.append(
                {
                    "case_id": c.case_id,
                    "solver": s_name,
                    "dx_coarse_nm": dx_c,
                    "dx_fine_nm": dx_f,
                    "epe_rms_5nm": round(float(mc.epe_rms_nm), 4),
                    "epe_rms_2p5nm": round(float(mf.epe_rms_nm), 4),
                    "abs_diff_nm": round(abs_diff, 4),
                }
            )

    arr_ml = np.asarray(multilevel_diffs, dtype=float)
    return {
        "rows": rows,
        "multilevel_median_abs_diff_nm": round(float(np.median(arr_ml)), 4),
        "multilevel_mean_abs_diff_nm": round(float(np.mean(arr_ml)), 4),
        "multilevel_p90_abs_diff_nm": round(float(np.percentile(arr_ml, 90)), 4),
        "multilevel_max_abs_diff_nm": round(float(np.max(arr_ml)), 4),
    }
