# EBL-Sim (`v0.5.2` · Clean-Room MIT Open Source)

Clean-room open-source `30 kV` / `100 kV` Electron-Beam Lithography (EBL) physical exposure engine, 5-slice 3D thick-resist Mack dissolution model, `G1–G10` canonical test geometries, verified open-source & literature Proximity Effect Correction (PEC) baselines, and **100% client-side single-screen browser workbench** ([Live Workbench](https://climbhilltmr.github.io/ebl-sim/)).

> **指标口径声明（Same-Operator Evaluation Disclaimer）**  
> **「同算子评估：同一 PSF/网格/阈值生成并评分，为同模型自洽残差，非预测精度」**  
> When 3D Mack dissolution is disabled, forward energy evaluation shares the same double-Gaussian PSF $K(r)$, grid pitch $\Delta x$, and scalar clearing threshold $E_{\mathrm{th}}$ as the PEC solver. Reported EPE values and relative reductions therefore measure **iso-model self-consistent mathematical residuals** rather than physical wafer predictive accuracy. Sub-nanometer multi-level figures on the `5.0 nm` grid carry a measured spatial discretization uncertainty of **$\pm 0.07\text{ nm}$ (median) / $\pm 0.18\text{ nm}$ (P90)** relative to a `2.5 nm` grid.

## Single-Screen Browser Workbench (`web/`)

- **Zero-Server Float64 2D Open-FFT & Analytic `erf` Macro-Pad Physics**: Arbitrary-dimension 2D Radix-2 + Bluestein complex FFT, closed-form 2D `erf` long-range `64–68 µm` macro-pad backscattering integration, physical PSF validation ($\eta \ge 0$, $\beta \gg \alpha$), and Mack (1987) 5-slice 3D resist dissolution kinetics (reporting both absolute $\Delta\mathrm{EPE}$ in `nm` and relative `%`).
- **Exposed Solver, Dose & Resist Hyperparameters**: Adjustable/visible Wiener $\varepsilon$, `urpec` iterations/gain/levels, Parikh edge-strip/block/iterations, `PESA` max iterations, dose bounds $[D_{\min}, D_{\max}]$ with 64-level DAC quantization, Mack $(\gamma, R_{\max}, R_{\min}, H_{\mathrm{resist}})$, per-map written `[min, max]` dose readouts, and colorbar overshoot/negative-clip saturation alerts.
- **Bit-Deterministic Coalescing & Zero-Upload Binary GDSII Delivery**: Fixed-point horizontal/vertical Manhattan rectangle coalescing (`same input -> bit-identical output`), built-in `DataView` IBM System/370 `REAL8` binary `.gds` reader, and dynamic `<geometry>__<solver>.gds` + `.dose_table.{json,csv}` exporter.

## Metric Definitions & Spatial Grid Convergence (`evaluation/metrics.py`)

Both the Python SDK (`src/ebl_sim/evaluation/metrics.py`) and browser engine (`web/physics_pec_engine.js`) implement identical uncapped 2D sub-pixel geometry rules:

1. **Boundary Sampling Points**:
   - **Target samples** $P = \{p_i\}_{i=1}^{N_t}$: exact half-pixel Manhattan cell interfaces separating inside ($M=1$) and outside ($M=0$) pixels.
   - **Printed samples** $Q = \{q_j\}_{j=1}^{N_p}$: sub-pixel linear-interpolated grid crossings of $E(x,y) = E_{\mathrm{th}}$, queried via **uncapped 2D Euclidean spatial-hash / KD-tree nearest neighbors** (zero `60 / 100 / 120 nm` scanline search-window truncation; complete non-clearing $N_p = 0$ is explicitly flagged as `未清胶 / UNCLEARED`).
2. **Edge-Segment Weights & Bidirectional Aggregation**: Every grid interface has physical length $\Delta x$, so uniform weight $w = 1$ per sample corresponds to exact arc-length weighting over concatenated bidirectional distances $d = [d_{P\to Q},\, d_{Q\to P}]$, yielding $\mathrm{EPE}_{\mathrm{RMS}} = \sqrt{\frac{1}{N_t + N_p}(\sum_i d_{P\to Q,i}^2 + \sum_j d_{Q\to P,j}^2)}$ and $\mathrm{EPE}_{\max} = \max(d)$.
3. **Corner Inclusion Rule**: 2D Manhattan vertices $V$ are located at $2\times 2$ pixel dual-grid corners with active pixel sum `1` (convex), `3` (concave), or diagonal `2` (saddle). Target boundary samples satisfying $\min_{v \in V}\|p_i - v\|_2 \le 3.0\,\Delta x$ form $\mathrm{Corner\ EPE}_{\mathrm{RMS}}$.
4. **Normalized Image Log-Slope (NILS)**: Evaluated on the 2-pixel-wide target boundary band $B_1 = (M \setminus \mathrm{erode}(M,1)) \cup (\mathrm{dilate}(M,1) \setminus M)$ via 2D central finite differences:
   $$\mathrm{NILS} = \frac{\mathrm{CD}_{\mathrm{nominal}}}{E_{\mathrm{th}}} \cdot \frac{1}{|B_1|}\sum_{(y,x)\in B_1}\sqrt{\left(\frac{\partial E}{\partial x}\right)^2 + \left(\frac{\partial E}{\partial y}\right)^2}$$

### Grid-Convergence Verification (`5.0 nm` vs `2.5 nm`, `run_grid_convergence_check`)

Across canonical `30 kV` and `100 kV` benchmarks (`G1, G2, G4, G5, G7, G9`, 30 multi-level pairs), multi-level solvers exhibit median $|\Delta\mathrm{EPE}_{\mathrm{RMS}}| = 0.0694\text{ nm}$, mean $0.0959\text{ nm}$, P90 $0.1829\text{ nm}$, macro-compensated max $0.1877\text{ nm}$, and overall max $0.6548\text{ nm}$ (uncompensated periodic bridging on `G9`) between `5.0 nm` and `2.5 nm` pitches (pure binary `yao_pesa_binary` improves from `1.8532 nm` to `0.7809 nm` on `G5` as integer-pixel step halves from `5.0 nm` to `2.5 nm`):

| Benchmark Case | Solver | EPE RMS @ `5.0 nm` | EPE RMS @ `2.5 nm` | $|\Delta\mathrm{EPE}|$ |
| :--- | :--- | :---: | :---: | :---: |
| `G1` (50 nm iso line, 30 kV) | PROXECCO Open Wiener | `0.5774 nm` | `0.5074 nm` | `0.0700 nm` |
| `G1` (50 nm iso line, 30 kV) | Parikh '79 Sub-Shape | `0.5748 nm` | `0.5686 nm` | `0.0062 nm` |
| `G5` (100 nm L-corner, 30 kV) | Uncorrected (`D=1.0`) | `6.6828 nm` | `6.5867 nm` | `0.0960 nm` |
| `G5` (100 nm L-corner, 30 kV) | PROXECCO Open Wiener | `0.6434 nm` | `0.5404 nm` | `0.1030 nm` |
| `G5` (100 nm L-corner, 30 kV) | `urpec` v4 (`4×4` slice) | `1.2996 nm` | `1.2811 nm` | `0.0185 nm` |
| `G5` (100 nm L-corner, 30 kV) | Parikh '79 Sub-Shape | `0.6270 nm` | `0.6205 nm` | `0.0065 nm` |
| `G9` (100 kV + `64 µm` macro pads) | PROXECCO Open + `erf` | `0.5337 nm` | `0.7214 nm` | `0.1877 nm` |
| `G9` (100 kV + `64 µm` macro pads) | Parikh '79 Sub-Shape | `0.5685 nm` | `0.5638 nm` | `0.0047 nm` |

## GDSII & Companion Dose-Table Delivery Format

- **Dynamic Naming**: `<geometry_slug>__<solver_slug>.gds` (e.g., `g5_l_corner_100nm__proxecco_wiener_open.gds`, zero hardcoded solver stems).
- **Stream Units, Layer & Dose-Datatype**: `CELL = PEC_TOP`, `LAYER = 1`, `UNITS = (1e-3 user_unit/DBU, 1e-9 m/DBU)` (`1 User Unit = 1 µm`, `1 DBU = 1 nm`); 64-level linear DAC dose multipliers map to `GDSII DATATYPE 0..63`.
- **Companion Dose Tables**:
  1. `<geometry_slug>__<solver_slug>.dose_table.json` (`ebl_sim.dose_table.v1`: `gds_file`, `layer`, `cell_name`, `unit`, `precision`, `dbu_nm`, `dac_levels`, `dose_bounds_multiplier`, `grid_shape`, `dx_nm`, `raw_patch_count`, `merged_patch_count`, `dose_table`).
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

## Quick Start & Externalized Compliance Audit

```bash
# Preview browser workbench locally
python3 -m http.server 8080 --directory web

# Run Python unit, determinism & grid-convergence tests
PYTHONPATH=src pytest -v

# Run fail-closed clean-room compliance audit (requires external ruleset file or JSON env var;
# exits with code 2 if no ruleset is injected so zero closed-source token lists reside in-repo)
EBL_OSS_AUDIT_RULESET_FILE=/path/to/oss_compliance_ruleset.json python3 scripts/audit_oss_compliance.py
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
