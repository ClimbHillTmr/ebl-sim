# EBL-Sim (`v0.5.3` · Clean-Room MIT Open Source)

Clean-room open-source `30 kV` / `100 kV` Electron-Beam Lithography (EBL) physical exposure engine, 5-slice 3D thick-resist Dill-Mack dissolution model, `G1–G10` canonical test geometries, verified open-source & literature Proximity Effect Correction (PEC) baselines, and **100% client-side single-screen browser workbench** ([Live Workbench](https://climbhilltmr.github.io/ebl-sim/)).

> **Same-Operator Evaluation Disclaimer**  
> **Iso-model residual, not predictive wafer accuracy.** When 3D Dill-Mack dissolution is disabled, forward energy evaluation shares the same double-Gaussian PSF $K(r)$, grid pitch $\Delta x$, and scalar clearing threshold $E_{\mathrm{th}}$ as the PEC solver. Reported EPE values and relative reductions therefore measure **same-operator self-consistent mathematical residuals** rather than physical wafer predictive accuracy. Sub-nanometer multi-level figures on the `5.0 nm` grid carry a measured spatial discretization uncertainty of **$\pm 0.083\text{ nm}$ (median) / $\pm 0.223\text{ nm}$ (P90)** relative to a `2.5 nm` grid.

## Architecture Overview

```mermaid
flowchart LR
    A["Layout Input<br/>(G1-G10 / GDSII:<br/>BOUNDARY, PATH, SREF, AREF)"] --> B["PSF & Forward Physics<br/>(Double/Triple-Gaussian,<br/>Pixel-Integrated Open-FFT,<br/>Analytic erf Macro-Pad)"]
    B --> C["PEC Solver Suite<br/>(Wiener, Parikh SPECTRE,<br/>urpec v4, Yao PESA Binary)"]
    C --> D["3D Resist Oracle<br/>(5-Slice Exponential Dill-Mack,<br/>z^1.5 Thickness Scaling)"]
    C --> E["Sub-Pixel Evaluation<br/>(Bidirectional EPE, 15 nm Corner,<br/>BFS Bridging, Boundary NILS)"]
    D --> E
    C --> F["Fracturing & Delivery<br/>(Deterministic Coalescing,<br/>0.1 nm DBU GDSII + Dose Tables)"]
```

## What's New in `v0.5.3`

- **Browser-Native Hierarchical GDSII Parser (`web/gds_codec.js`)**: Zero-dependency `DataView` binary `.gds` reader now supports multi-vertex `BOUNDARY` polygons, `PATH` centerlines (with mitered corners and end-cap extensions), and recursive `SREF` / `AREF` cell hierarchy with `STRANS` reflection, magnification, and rotation transforms.
- **Thickness-Responsive Exponential Dill-Mack 3D Kinetics (`core/resist.py`, `web/physics_pec_engine.js`)**: Replaced linearized conversion with strictly bounded $[0, 1]$ first-order Dill kinetics $M(E) = \exp(-C E)$ ($C = -\ln(m_{\mathrm{th}})/E_{\mathrm{th}}$) coupled to the Mack (1987) 4-parameter dissolution rate curve, paired with Greeneich $z^{3/2}$ resist-thickness forward-scatter broadening $\sigma_z(H) = \sigma_{z,\mathrm{ref}}\,(H / H_{\mathrm{ref}})^{3/2}$ across 5 depth slices.
- **Sub-Nanometer `0.1 nm` DBU GDSII Round-Trip & Additive Overlap Reconstruction (`io/gds_io.py`, `web/gds_codec.js`)**: Default precision upgraded to `0.1 nm` DBU (`userUnitsPerDbu = 1e-4`, `metersPerDbu = 1e-10`), `int16` `DATATYPE 0..32767`, union fill rule preserving overlapping shapes without XOR holes, centered origin preservation (`origin_nm` / `originNm`), and additive overlap dose reconstruction (`accumulate_overlaps=True`).
- **Pixel-Integrated PSF Normalization (`core/psf.py`, `core/simulate.py`)**: Exact `TripleGaussian` 2D normalization, inner-disk integration for `TabulatedRadialPSF`, and mass-conserving pixel-integrated `DoubleGaussian` kernels (`pixel_integrate=True`) eliminating coarse-grid aliasing when $\Delta x \gtrsim \alpha$.
- **Physical `15.0 nm` Corner Inclusion & BFS Narrow-Gap Bridging (`evaluation/metrics.py`, `web/physics_pec_engine.js`)**: Bidirectional corner EPE now uses a resolution-independent `15.0 nm` physical radius (`corner_radius_nm=15.0`) around 2D Manhattan vertices, while topological bridging detection identifies developed connected components that merge two or more distinct target components via BFS/connected-component labeling.

## Single-Screen Browser Workbench (`web/`)

- **Zero-Server Float64 2D Open-FFT & Analytic `erf` Macro-Pad Physics**: Arbitrary-dimension 2D Radix-2 + Bluestein complex FFT, closed-form 2D `erf` long-range `64–68 µm` macro-pad backscattering integration, physical PSF validation ($\eta \ge 0$, $\beta \gg \alpha$), and 5-slice exponential Dill-Mack 3D resist dissolution kinetics (reporting both absolute $\Delta\mathrm{EPE}$ in `nm` and relative `%`).
- **Exposed Solver, Dose & Resist Hyperparameters**: Adjustable/visible Wiener $\varepsilon$, `urpec` iterations/gain/levels, Parikh edge-strip/block/iterations, `PESA` max iterations, dose bounds $[D_{\min}, D_{\max}]$ with 64-level DAC quantization, Dill-Mack $(\gamma, R_{\max}, R_{\min}, H_{\mathrm{resist}})$, per-map written `[min, max]` dose readouts, and colorbar overshoot/negative-clip saturation alerts.
- **Bit-Deterministic Coalescing & Zero-Upload Binary GDSII Delivery**: Fixed-point horizontal/vertical Manhattan rectangle coalescing (`same input -> bit-identical output`), built-in `DataView` IBM System/370 `REAL8` binary `.gds` reader (`BOUNDARY`, `PATH`, `SREF`, `AREF`), and dynamic `<geometry>__<solver>.gds` + `.dose_table.{json,csv}` exporter.

## 30-Second Python SDK Quick Start

```python
from pathlib import Path
from ebl_sim import (
    DoubleGaussian,
    Grid,
    OpenConvolutionOperator,
    evaluate_contour_metrics,
    export_pec_gds,
    fracture_dose_map,
    rectangle,
    solve_pecebl_wiener,
    solve_uncorrected,
)

# 1. Define grid, target geometry, and 30 kV double-Gaussian PSF
grid = Grid(shape=(128, 128), dx_nm=5.0)
target = rectangle(grid, width_nm=100.0, height_nm=200.0)
psf = DoubleGaussian(alpha_nm=10.0, beta_nm=300.0, eta=0.7)
op = OpenConvolutionOperator(grid.shape, psf.radial, grid.dx_nm, pixel_integrate=True)

# 2. Solve uncorrected baseline vs. Wiener-regularized open-boundary PEC
raw = solve_uncorrected(target, psf, grid.dx_nm)
res = solve_pecebl_wiener(target, psf, grid.dx_nm, threshold=0.5, reg_eps=0.025, open_boundary=True)

# 3. Evaluate sub-pixel bidirectional EPE (physical 15.0 nm corner radius)
m_raw = evaluate_contour_metrics(target, op.forward(raw.dose), grid.dx_nm, threshold=0.5, nominal_cd_nm=100.0)
m_pec = evaluate_contour_metrics(target, op.forward(res.dose), grid.dx_nm, threshold=0.5, nominal_cd_nm=100.0)
print(f"Uncorrected EPE RMS: {m_raw.epe_rms_nm:.3f} nm")
print(f"Wiener PEC  EPE RMS: {m_pec.epe_rms_nm:.3f} nm (corner: {m_pec.corner_epe_rms_nm:.3f} nm, NILS: {m_pec.nils_mean:.2f})")

# 4. Fracture dose map and export 0.1 nm DBU GDSII + companion dose tables
_, patches = fracture_dose_map(res.dose, target, dose_levels=64)
exp = export_pec_gds(patches, grid, Path("rect_100nm__wiener.gds"), layer=1)
print(f"Exported {exp.gds_path.name} ({exp.merged_patch_count} merged rects, {exp.dbu_nm} nm DBU)")
```

Observed output on `v0.5.3`: `Uncorrected EPE RMS: 6.507 nm`, `Wiener PEC EPE RMS: 1.070 nm (corner: 1.625 nm, NILS: 9.66)`, `Exported rect_100nm__wiener.gds (20 merged rects, 0.1 nm DBU)`.

## Metric Definitions & Spatial Grid Convergence (`evaluation/metrics.py`)

Both the Python SDK (`src/ebl_sim/evaluation/metrics.py`) and browser engine (`web/physics_pec_engine.js`) implement identical uncapped 2D sub-pixel geometry rules:

1. **Boundary Sampling Points**:
   - **Target samples** $P = \{p_i\}_{i=1}^{N_t}$: exact half-pixel Manhattan cell interfaces separating inside ($M=1$) and outside ($M=0$) pixels.
   - **Printed samples** $Q = \{q_j\}_{j=1}^{N_p}$: sub-pixel linear-interpolated grid crossings of $E(x,y) = E_{\mathrm{th}}$, queried via **uncapped 2D Euclidean spatial-hash / KD-tree nearest neighbors** (zero `60 / 100 / 120 nm` scanline search-window truncation; complete non-clearing $N_p = 0$ is explicitly flagged as `UNCLEARED`).
2. **Edge-Segment Weights & Bidirectional Aggregation**: Every grid interface has physical length $\Delta x$, so uniform weight $w = 1$ per sample corresponds to exact arc-length weighting over concatenated bidirectional distances $d = [d_{P\to Q},\, d_{Q\to P}]$, yielding $\mathrm{EPE}_{\mathrm{RMS}} = \sqrt{\frac{1}{N_t + N_p}(\sum_i d_{P\to Q,i}^2 + \sum_j d_{Q\to P,j}^2)}$ and $\mathrm{EPE}_{\max} = \max(d)$.
3. **Physical Corner Inclusion Rule (`15.0 nm` Bidirectional)**: 2D Manhattan vertices $V$ are located at $2\times 2$ pixel dual-grid corners with active pixel sum `1` (convex), `3` (concave), or diagonal `2` (saddle). Target boundary samples satisfying $\min_{v \in V}\|p_i - v\|_2 \le 15.0\text{ nm}$ (`corner_radius_nm=15.0`, resolution-independent across `5.0 nm` and `2.5 nm` grids; `None` falls back to `3.0 * dx_nm`) and their matched printed samples form the bidirectional $\mathrm{Corner\ EPE}_{\mathrm{RMS}}$.
4. **BFS Topological Narrow-Gap Bridging Detection**: In addition to detached spurious pixels outside a 2-pixel target dilation guard, connected-component labeling (BFS in JS, `scipy.ndimage.label` in Python) flags any developed region that simultaneously overlaps two or more distinct target components, counting all intervening cleared non-target pixels as `bridging_pixels`.
5. **Normalized Image Log-Slope (NILS)**: Evaluated on the 2-pixel-wide target boundary band $B_1 = (M \setminus \mathrm{erode}(M,1)) \cup (\mathrm{dilate}(M,1) \setminus M)$ via 2D central finite differences:
   $$\mathrm{NILS} = \frac{\mathrm{CD}_{\mathrm{nominal}}}{E_{\mathrm{th}}} \cdot \frac{1}{|B_1|}\sum_{(y,x)\in B_1}\sqrt{\left(\frac{\partial E}{\partial x}\right)^2 + \left(\frac{\partial E}{\partial y}\right)^2}$$

### Grid-Convergence Verification (`5.0 nm` vs `2.5 nm`, `run_grid_convergence_check`)

Across canonical `30 kV` and `100 kV` benchmarks (`G1, G2, G4, G5, G7, G9`, 30 multi-level pairs) with pixel-integrated PSF kernels and the `15.0 nm` physical corner rule, multi-level solvers exhibit **median $|\Delta\mathrm{EPE}_{\mathrm{RMS}}| = 0.0834\text{ nm}$**, **mean $0.1219\text{ nm}$**, **P90 $0.2230\text{ nm}$**, **macro-aware $|\Delta\mathrm{EPE}| < 0.25\text{ nm}$** (max `0.1911 nm` for `proxecco_open_macro` on `G2`, `0.1758 nm` on `G9`, `0.0171 nm` for `parikh_analytic` on `G4`), and overall max `0.7287 nm` (uncompensated periodic `pecebl_periodic` on `G9`). Pure binary `yao_pesa_binary` improves on `G5` from `1.9669 nm` to `0.7129 nm` as the integer-pixel step halves from `5.0 nm` to `2.5 nm`.

| Benchmark Case | Solver | EPE RMS @ `5.0 nm` | EPE RMS @ `2.5 nm` | $|\Delta\mathrm{EPE}|$ |
| :--- | :--- | :---: | :---: | :---: |
| `G1` (50 nm iso line, 30 kV) | PROXECCO Open Wiener | `0.5908 nm` | `0.5113 nm` | `0.0795 nm` |
| `G1` (50 nm iso line, 30 kV) | Parikh '79 Sub-Shape | `0.5844 nm` | `0.5716 nm` | `0.0128 nm` |
| `G5` (100 nm L-corner, 30 kV) | Uncorrected (`D=1.0`) | `6.7974 nm` | `6.6265 nm` | `0.1710 nm` |
| `G5` (100 nm L-corner, 30 kV) | PROXECCO Open Wiener | `0.6576 nm` | `0.5449 nm` | `0.1128 nm` |
| `G5` (100 nm L-corner, 30 kV) | `urpec` v4 (`4×4` slice) | `1.3249 nm` | `1.2896 nm` | `0.0353 nm` |
| `G5` (100 nm L-corner, 30 kV) | Parikh '79 Sub-Shape | `0.6375 nm` | `0.6237 nm` | `0.0138 nm` |
| `G9` (100 kV + `64 µm` macro pads) | PROXECCO Open + `erf` | `0.5469 nm` | `0.7227 nm` | `0.1758 nm` |
| `G9` (100 kV + `64 µm` macro pads) | Parikh '79 Sub-Shape | `0.5790 nm` | `0.5670 nm` | `0.0120 nm` |

## GDSII & Companion Dose-Table Delivery Format

- **Dynamic Naming**: `<geometry_slug>__<solver_slug>.gds` (e.g., `g5_l_corner_100nm__proxecco_wiener_open.gds`, zero hardcoded solver stems).
- **Stream Units, Origin, Layer & Dose-Datatype**: `CELL = PEC_TOP`, `LAYER = 1`, `UNITS = (userUnitsPerDbu = 1e-4, metersPerDbu = 1e-10)` (`1 User Unit = 1 µm`, `1 DBU = 0.1 nm`); centered layout coordinates preserve `origin_nm` / `originNm` across import/export round trips (warning if pitch or half-pixel offset is non-integer in DBU); linear DAC dose multipliers map to signed `int16` `GDSII DATATYPE 0..32767` (default 64-level DAC `0..63`).
- **Companion Dose Tables**:
  1. `<geometry_slug>__<solver_slug>.dose_table.json` (`ebl_sim.dose_table.v1`: `gds_file`, `layer`, `cell_name`, `unit`, `precision`, `dbu_nm`, `origin_nm`, `dac_levels`, `dose_bounds_multiplier`, `grid_shape`, `dx_nm`, `raw_patch_count`, `merged_patch_count`, `dose_table`).
  2. `<geometry_slug>__<solver_slug>.dose_table.csv` (2-column writer-ready table: `datatype,relative_dose_multiplier`).

## Audited Open-Source Repositories & Clean-Room Fidelity Matrix

Every upstream open-source EBL PEC repository was audited at the source-file level to verify license boundaries (`GPL-3.0` / unlicensed) and algorithmic fidelity (`0` lines of GPL or unlicensed code copied):

| Solver / Upstream Repo | Upstream License | Upstream Core Implementation | Clean-Room Alignment in `EBL-Sim` |
| :--- | :--- | :--- | :--- |
| **[`nicholgroup/urpec`](https://github.com/nicholgroup/urpec)** (Univ. of Rochester, Ripin / Connors / Nichol) | No License *(All Rights Reserved)* | `urpec_v4.m` + `fracturePoly.m` (`DIVIDEXY`): 6 unclipped fixed-point iterations (`gain = 1.2`), recursive `4×4 / 4×1 / 1×4` directional spread slicing (`minSize = 2·dx`, `maxIter = 10`), 15 NPGS dose levels in `[1.0, 2.0]·D_c`, `.dc2`/`.dxf` output. | **100% Core Math & `4×4` Fracturing Aligned** from mathematical specification + deterministic coalescing & binary GDSII export. |
| **[`looninho/pecebl`](https://github.com/looninho/pecebl)** (L. Nguyen, ICGM / CNRS Code/Azur) | `GPL-3.0-or-later` | `pecebl/fft_ops/fft_ops.py`: CASINO3 1D radial PSF + raw unregularized periodic inverse filter `1 / fft2(ppsf)` returning raw complex array (no regularization, padding, clamping, fracturing, or GDSII). | **Periodic FFT Grid Kept + Stabilized**: adds [Chow et al. (1983)](https://doi.org/10.1116/1.582705) Wiener regularization (`ε = 0.025`), support clipping diagnostics, and 64-DAC Manhattan coalescing so `|K| → 0` does not diverge. |
| **[`LiuGroupHNU/PEC3.0`](https://github.com/LiuGroupHNU/PEC3.0)** & **[Yao et al. (2023) `PESA`](https://doi.org/10.1016/j.mejo.2023.105718)** | Binary-Only *(No C++ Source)* | `PEC3.0` distributes a compiled Linux ELF binary; Yao et al. (*Microelectron. J.* **133**, 105718, 2023) publishes pure binary shape-adjustment `PESA` (Algorithm 1, Eqs. 5–13): `D ∈ {0, 1}`, 4 directional edge lists, signed integer normal shifts, monotonic XOR-MSE stop. | **100% Paper Eq. (5–13) Binary `PESA`** implemented cleanly in both browser JS and Python (`solve_yao_pesa_binary`). |
| **[`sdickreuter/EvoDose`](https://github.com/sdickreuter/EvoDose)** (S. Dickreuter & R. Vollmer) | `GPL-3.0` | `EvoDose/algorithm.py`: sparse exposure point-cloud vs. outline checkpoints for small plasmonic dimers/trimers using [Aya et al. (1996)](https://doi.org/10.1143/JJAP.35.1929) PSF, `pop = 50`, `100,000–1,000,000` generations (`RDOT`/`.asc` point export only, no GDSII). | **Documented Offline Reference**: `10^5–10^6`-generation point-cloud EA is unsuitable for millisecond 2D raster interactive solving; documented transparently in the workbench audit modal & Python offline module. |
| **Other Public GitHub EBL Repos** ([`GPU-EBL-Dwell-Time-Optimization`](https://github.com/gtrupiano/GPU-EBL-Dwell-Time-Optimization), [`pypec`](https://github.com/fbeutel/pypec), [`openTracer`](https://github.com/caoyuan96421/openTracer)) | Unlicensed / Mixed | `GPU-EBL-Dwell-Time-Optimization` runs CUDA pixel dwell-time iteration on `.ppm` images; `pypec` (PENELOPE wrapper) and `openTracer` are Monte Carlo PSF generators rather than PEC solvers. | `EBL-Sim` provides the missing permissive **MIT**, binary-GDSII-capable, open-boundary + macro-compensated EBL PEC stack. |

## Development, Tests & Externalized Compliance Audit

```bash
# Preview browser workbench locally
python3 -m http.server 8080 --directory web

# Run Python unit, determinism, v0.5.3 regression & grid-convergence tests
PYTHONPATH=src pytest -v

# Run fail-closed clean-room compliance audit (requires external ruleset file or JSON env var;
# exits with code 2 if no ruleset is injected so zero external token lists reside in-repo)
EBL_OSS_AUDIT_RULESET_FILE=/path/to/compliance_ruleset.json python3 scripts/audit_oss_compliance.py
```

## Verified Academic References

1. T. H. P. Chang, "Proximity effect in electron-beam lithography," *J. Vac. Sci. Technol.* **12**(6), 1271–1275 (1975). DOI: [`10.1116/1.568515`](https://doi.org/10.1116/1.568515)
2. Mihir Parikh, "Self-consistent proximity effect correction technique for resist exposure (SPECTRE)," *J. Vac. Sci. Technol.* **15**(3), 931–933 (1978), DOI: [`10.1116/1.569678`](https://doi.org/10.1116/1.569678); and "Corrections to proximity effects in electron beam lithography. I–III," *J. Appl. Phys.* **50**(6), 4371–4387 (1979), DOI: [`10.1063/1.326423`](https://doi.org/10.1063/1.326423).
3. E. Kratschmer, "Verification of a proximity effect correction program in electron-beam lithography," *J. Vac. Sci. Technol.* **19**(4), 1264–1268 (1981). DOI: [`10.1116/1.571257`](https://doi.org/10.1116/1.571257)
4. D. G. L. Chow et al., "An image processing approach to fast, efficient proximity correction for electron beam lithography," *J. Vac. Sci. Technol. B* **1**(4), 1383–1390 (1983). DOI: [`10.1116/1.582705`](https://doi.org/10.1116/1.582705)
5. G. Owen and P. Rissman, "Proximity effect correction for electron beam lithography by equalization of background dose," *J. Appl. Phys.* **54**(6), 3573–3581 (1983). DOI: [`10.1063/1.332426`](https://doi.org/10.1063/1.332426)
6. S. A. Rishton and D. P. Kern, "Point exposure distribution measurements for proximity correction in electron beam lithography on a sub-100 nm scale," *J. Vac. Sci. Technol. B* **5**(1), 135–141 (1987). DOI: [`10.1116/1.583847`](https://doi.org/10.1116/1.583847)
7. Chris A. Mack, "Development of Positive Photoresists," *J. Electrochem. Soc.* **134**(1), 148–152 (1987). DOI: [`10.1149/1.2100396`](https://doi.org/10.1149/1.2100396)
8. H. Eisenmann, T. Waas, and H. Hartmann, "PROXECCO—Proximity effect correction by convolution," *J. Vac. Sci. Technol. B* **11**(6), 2741–2745 (1993). DOI: [`10.1116/1.586594`](https://doi.org/10.1116/1.586594)
9. S. Aya, K. Kise, H. Yabe, and K. Marumoto, "Validity of Double and Triple Gaussian Functions for Proximity Effect Correction in Electron Beam Lithography," *Jpn. J. Appl. Phys.* **35**, 1929–1936 (1996). DOI: [`10.1143/JJAP.35.1929`](https://doi.org/10.1143/JJAP.35.1929)
10. Wenze Yao, Hongcheng Xu, Haojie Zhao, Ming Tao, and Jie Liu, "Fast and accurate proximity effect correction algorithm based on pattern edge shape adjustment for electron beam lithography," *Microelectronics Journal* **133**, 105718 (2023). DOI: [`10.1016/j.mejo.2023.105718`](https://doi.org/10.1016/j.mejo.2023.105718)
