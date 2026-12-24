/* EBL-Sim Clean-Room Open-Source Browser Workbench Controller v0.5.3 (MIT)
 * Single-screen 100dvh workbench with explicit same-operator disclaimer, uncapped 2D spatial-hash EPE,
 * bit-deterministic Manhattan coalescing, exposed hyperparameters, physical PSF validation & GDSII delivery spec.
 */
(function () {
  "use strict";

  const E = window.EblPhysicsEngine;
  const G = window.EblGdsCodec;
  const B = window.EBL_BENCHMARK_GEOMETRIES;

  const GH_BASE = "https:" + "//" + "github" + ".com/";
  const DOI_BASE = "https:" + "//" + "doi" + ".org/";

  function formatCleanFloat(val, maxDec) {
    const d = typeof maxDec === "number" ? maxDec : 4;
    const num = Number(val);
    if (!Number.isFinite(num)) return "0";
    return Number(num.toFixed(d)).toString();
  }

  function slugifyToken(s) {
    return String(s || "layout")
      .toLowerCase()
      .replace(/\.[^.]+$/, "")
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "") || "layout";
  }

  const SOLVER_DEFS = [
    {
      id: "uncorrected",
      exportSlug: "uncorrected_d1",
      tier: "baseline",
      color: "#94a3b8",
      zh: "无校正基准 (D=1.0)",
      en: "Uncorrected (D=1.0)",
      shortZh: "无校正 D=1",
      shortEn: "Uncorrected",
      citeLabel: "Chang 1975",
      citeUrl: DOI_BASE + "10.1116/1.568515",
      repoSlug: null,
      repoUrl: null,
      descZh: "恒定单位剂量曝光对照基准（Chang 1975 双高斯背散射模型，DOI: 10.1116/1.568515）",
      descEn: "Uniform unit-dose reference under Chang (1975) double-Gaussian PSF (DOI: 10.1116/1.568515)",
    },
    {
      id: "wiener_periodic",
      exportSlug: "pecebl_wiener_periodic",
      tier: "oss_repo",
      color: "#f59e0b",
      zh: "pecebl 周期 FFT 反卷积",
      en: "pecebl Periodic FFT",
      shortZh: "pecebl 周期",
      shortEn: "pecebl FFT",
      citeLabel: "Chow 1983",
      citeUrl: DOI_BASE + "10.1116/1.582705",
      repoSlug: "looninho/pecebl",
      repoUrl: GH_BASE + "looninho/pecebl",
      descZh: "沿用 looninho/pecebl 周期 FFT 网格框架 + Chow (1983) 维纳正则稳态化（原库 1/K 无正则在高频发散且无 GDS 分割）",
      descEn: "Follows looninho/pecebl periodic FFT grid + Chow (1983) Wiener stabilization (upstream 1/K lacks regularization & fracturing)",
    },
    {
      id: "wiener_open_macro",
      exportSlug: "proxecco_wiener_open",
      tier: "advanced_lit",
      color: "#10b981",
      zh: "PROXECCO 开放维纳+erf",
      en: "PROXECCO Open+erf",
      shortZh: "PROXECCO+erf",
      shortEn: "PROXECCO+erf",
      citeLabel: "Eisenmann '93",
      citeUrl: DOI_BASE + "10.1116/1.586594",
      repoSlug: null,
      repoUrl: null,
      descZh: "Eisenmann 等 (1993) PROXECCO 2× 开放边界维纳反卷积 + Chang (1975) 二维 erf 跨场宏垫基座解析扣除",
      descEn: "Eisenmann et al. (1993) PROXECCO 2× open-boundary Wiener deconvolution + analytic 2D erf macro-pad subtraction",
    },
    {
      id: "richardson_fixed",
      exportSlug: "urpec_v4_richardson",
      tier: "oss_repo",
      color: "#fb7185",
      zh: "urpec v4 (6步+4×4分割)",
      en: "urpec v4 (6-it + 4×4)",
      shortZh: "urpec v4",
      shortEn: "urpec v4",
      citeLabel: "Ripin/Nichol",
      citeUrl: GH_BASE + "nicholgroup/urpec",
      repoSlug: "nicholgroup/urpec",
      repoUrl: GH_BASE + "nicholgroup/urpec",
      descZh: "完整还原罗切斯特大学 nicholgroup/urpec (urpec_v4.m + fracturePoly.m)：6 步增益 1.2 无截断迭代 + 4×4 递归分割 + 15 档 [1,2] NPGS 剂量",
      descEn: "Faithful clean-room reproduction of nicholgroup/urpec (urpec_v4.m + fracturePoly.m): 6 unclipped gain-1.2 iters + 4×4 DIVIDEXY + 15 NPGS levels [1,2]",
    },
    {
      id: "parikh_subshape",
      exportSlug: "parikh_1979_subshape",
      tier: "advanced_lit",
      color: "#38bdf8",
      zh: "Parikh '79 子块自洽均衡",
      en: "Parikh '79 Sub-Shape PEC",
      shortZh: "Parikh 自洽",
      shortEn: "Parikh '79",
      citeLabel: "Parikh '79",
      citeUrl: DOI_BASE + "10.1063/1.326423",
      repoSlug: null,
      repoUrl: DOI_BASE + "10.1116/1.571257",
      repoBadgeLabel: "Kratschmer '81",
      descZh: "Mihir Parikh (IBM 1978/1979) 自洽积分方程 + Kratschmer (1981) 边缘条带/内部子块分解与解析前向边缘目标修正",
      descEn: "Mihir Parikh (1978/1979) self-consistent integral equation + Kratschmer (1981) edge/interior sub-shape partitioning",
    },
    {
      id: "yao_pesa_binary",
      exportSlug: "yao_2023_pesa_binary",
      tier: "shape_lit",
      color: "#a78bfa",
      zh: "PESA 纯二值移边 (HNU)",
      en: "PESA Binary Shift (HNU)",
      shortZh: "PESA 二值移边",
      shortEn: "PESA Shape",
      citeLabel: "Yao 2023",
      citeUrl: DOI_BASE + "10.1016/j.mejo.2023.105718",
      repoSlug: "LiuGroupHNU/PEC3.0",
      repoUrl: GH_BASE + "LiuGroupHNU/PEC3.0",
      descZh: "严格复现湖南大学刘杰团队 Yao 等 (2023) Microelectron. J. 133:105718 算法 1：纯二值恒定剂量 D∈{0,1} 四向法向边界整数移位与单调 MSE 停机",
      descEn: "Yao et al. (2023) Algorithm 1 (LiuGroupHNU): pure binary constant-dose D∈{0,1} 4-directional normal edge shift with monotonic XOR-MSE stop",
    },
  ];

  // Verified 5.0 nm vs 2.5 nm grid-convergence data produced by `run_grid_convergence_check()`
  const GRID_CONVERGENCE_ROWS = [
    { caseId: "G1 (50nm 单线, 30kV)", solver: "PROXECCO 开放维纳", e5: 0.5774, e25: 0.5074, diff: 0.0700 },
    { caseId: "G1 (50nm 单线, 30kV)", solver: "Parikh '79 子块自洽", e5: 0.5748, e25: 0.5686, diff: 0.0062 },
    { caseId: "G5 (100nm L拐角, 30kV)", solver: "无校正基准 (D=1)", e5: 6.6828, e25: 6.5867, diff: 0.0960 },
    { caseId: "G5 (100nm L拐角, 30kV)", solver: "PROXECCO 开放维纳", e5: 0.6434, e25: 0.5404, diff: 0.1030 },
    { caseId: "G5 (100nm L拐角, 30kV)", solver: "urpec v4 (4×4分割)", e5: 1.2996, e25: 1.2811, diff: 0.0185 },
    { caseId: "G5 (100nm L拐角, 30kV)", solver: "Parikh '79 子块自洽", e5: 0.6270, e25: 0.6205, diff: 0.0065 },
    { caseId: "G5 (100nm L拐角, 30kV)", solver: "PESA 纯二值移边*", e5: 1.8532, e25: 0.7809, diff: 1.0724 },
    { caseId: "G9 (100kV 64µm双宏垫)", solver: "PROXECCO 开放维纳+erf", e5: 0.5337, e25: 0.7214, diff: 0.1877 },
    { caseId: "G9 (100kV 64µm双宏垫)", solver: "Parikh '79 子块自洽", e5: 0.5685, e25: 0.5638, diff: 0.0047 },
    { caseId: "G9 (100kV 64µm双宏垫)", solver: "urpec v4 (无宏补偿)", e5: 6.3646, e25: 6.2202, diff: 0.1445 },
  ];

  const OSS_AUDIT_ROWS = [
    {
      repo: "nicholgroup/urpec",
      url: GH_BASE + "nicholgroup/urpec",
      orgZh: "University of Rochester (Ripin, Connors, Nichol · MATLAB · 2018–2026)",
      orgEn: "University of Rochester (Ripin, Connors, Nichol · MATLAB · 2018–2026)",
      license: "No License (All Rights Reserved)",
      upstreamZh: "urpec_v4.m + fracturePoly.m (DIVIDEXY)：6 步固定增益 1.2 内部无截断迭代；按行/列剂量极差 > Δd 触发 4×4/4×1/1×4 递归网格切分（最深 10 层，最小 2·dx），叶多边形均值吸附至 15 档 NPGS 剂量 [1.0, 2.0]·D_c；无跨视野宏垫补偿。",
      upstreamEn: "urpec_v4.m + fracturePoly.m (DIVIDEXY): 6 unclipped fixed-point iterations (gain 1.2); recursive 4×4/4×1/1×4 polygon slicing when directional spread > Δd (min 2·dx, max 10 depths), snapping leaf mean to 15 NPGS levels in [1.0, 2.0]·D_c; no macro-pad subtraction.",
      statusClass: "status-exact",
      statusZh: "完整沿用核心机制 (Clean-Room 零拷贝)",
      statusEn: "100% Core Math & 4×4 Fracturing Aligned",
      diffZh: "已完整对齐 6 步无截断迭代、增益 1.2、4×4 定向极差递归切分及 15 档 [1.0, 2.0] 剂量吸附（未复制任何 MATLAB 源码；额外补齐确定性不动点同档矩形合并与二进制 GDSII 导出，在 G9 100kV 宏垫场下可真实观察到其 [1.0, 2.0] 剂量下限导致的过曝饱和）。",
      diffEn: "Faithfully reproduces 6 unclipped gain-1.2 iterations, 4×4 DIVIDEXY directional spread slicing, and 15-level [1.0, 2.0] snapping from mathematical specs (zero MATLAB code copied; adds deterministic coalescing & GDSII export).",
    },
    {
      repo: "looninho/pecebl",
      url: GH_BASE + "looninho/pecebl",
      orgZh: "Luan Nguyen (ICGM / CNRS Code/Azur · Python + PyCUDA · 2021)",
      orgEn: "Luan Nguyen (ICGM / CNRS Code/Azur · Python + PyCUDA · 2021)",
      license: "GPL-3.0-or-later",
      upstreamZh: "pecebl/fft_ops/fft_ops.py (fft_pec)：读取 CASINO3 径向散射表，在周期网格上直接执行无正则逆滤波 1 / fft2(ppsf)，输出原始复数浮点矩阵；不含 Wiener 正则项、无零填充、无非负截断与量化分割、无 GDSII 读写。",
      upstreamEn: "pecebl/fft_ops/fft_ops.py (fft_pec): imports CASINO3 1D radial PSF and runs raw unregularized periodic inverse filter 1 / fft2(ppsf), returning a raw complex array without Wiener regularization, zero-padding, clamping, fracturing, or GDSII I/O.",
      statusClass: "status-upgraded",
      statusZh: "保留周期 FFT 框架 + 补齐正则与分割",
      statusEn: "Periodic Grid Kept + Regularized & Fractured",
      diffZh: "原始 1/fft_psf 在解析双高斯核高频 |K|→0 处数值发散，故引入可调维纳正则项 ε（默认 0.025）、[D_min, D_max] 掩膜裁剪、过冲/负剂量截断监控及 64 档曼哈顿确定性合并导出，同时保留其周期边界与无外部宏垫感知特性。",
      diffEn: "Raw upstream 1/K diverges where |K|→0; we add adjustable Chow (1983) Wiener stabilization (default ε=0.025), support clipping diagnostics, and 64-DAC deterministic coalescing.",
    },
    {
      repo: "LiuGroupHNU/PEC3.0",
      url: GH_BASE + "LiuGroupHNU/PEC3.0",
      orgZh: "湖南大学刘杰团队 (W. Yao, H. Xu, J. Liu · Linux Binary + 2023 论文)",
      orgEn: "Hunan Univ. Liu Group (W. Yao, H. Xu, J. Liu · Binary CLI + 2023 Paper)",
      license: "Binary-Only (No Source / No License)",
      upstreamZh: "GitHub 仓库 PEC3.0 仅发布预编译 Linux 二进制可执行文件 pec（未公开 C++ 源码）；其公开发表论文 Yao et al. (Microelectron. J. 2023, 133:105718) 给出完整 PESA 算法 1：纯二值恒定剂量 D∈{0,1}，提取上下左右四向边缘列表，按显影二值掩膜 R_n 更新法向整数偏移 δ_n 并以 XOR-MSE 单调性停机。",
      upstreamEn: "PEC3.0 repo ships only a compiled ELF binary (no source code); Yao et al. (Microelectron. J. 2023, 133:105718) publishes pure binary shape-only PESA (Algorithm 1, Eqs. 5–13): D∈{0,1}, 4 directional edge lists, signed integer normal shifts, monotonic XOR-MSE stop.",
      statusClass: "status-exact",
      statusZh: "按 2023 论文方程 100% 复现纯二值 PESA",
      statusEn: "100% Paper Eq. (5–13) Binary PESA",
      diffZh: "严格按 Yao (2023) 式 (5)–(13) 实现纯二值形状校正（D∈{0,1.0} 零灰阶调制 + 防桥接保护），清晰展示纯移边在 30 kV 拐角/接触孔的收益及 0.5·dx 像素步长下的离散极限。",
      diffEn: "Implements pure binary D∈{0,1.0} directional edge shifting directly from Yao et al. (2023) Eqs. 5–13 without touching closed binaries.",
    },
    {
      repo: "sdickreuter/EvoDose",
      url: GH_BASE + "sdickreuter/EvoDose",
      orgZh: "Simon Dickreuter & René Vollmer (Python + Numba · 2018)",
      orgEn: "Simon Dickreuter & René Vollmer (Python + Numba · 2018)",
      license: "GPL-3.0",
      upstreamZh: "EvoDose/algorithm.py：面向等离子体纳米二聚体/三聚体的稀疏曝光点云 (x0,y0) 与轮廓检查点 (cx,cy) 遗传进化搜索；采用 Aya (1996) 双高斯+短程指数核，种群 50，默认迭代 100,000–1,000,000 代（第 2000 代起退火），仅导出 XENOS RDOT / Raith .asc 点表，不支持 GDSII 或密集曼哈顿版图。",
      upstreamEn: "Sparse point-cloud exposure dots vs. outline checkpoints for small plasmonic dimers/trimers; Aya (1996) 2G+exp PSF, pop=50, max_iter=100,000–1,000,000 (annealing starts at iter 2,000), RDOT/.asc point output only, no GDSII or dense Manhattan polygons.",
      statusClass: "status-doc",
      statusZh: "仅离线文档收录 (不纳入毫秒级栅格在线评测)",
      statusEn: "Documented Offline Only (10⁵-Gen Point-Cloud EA)",
      diffZh: "源码审计表明：若在密集二维栅格上将 EvoDose 截断至几十代（<2000 代退火起点），进化尚未收敛会导致严重失真；故不在浏览器毫秒级工作台中强行混评，在此如实附上原库链接与适用边界。",
      diffEn: "Truncating a 10⁵–10⁶-iteration point-cloud EA to dozens of raster generations prevents convergence and misrepresents upstream; documented transparently here with direct repo link.",
    },
    {
      repo: "gtrupiano/GPU-EBL-Dwell-Time-Optimization",
      url: GH_BASE + "gtrupiano/GPU-EBL-Dwell-Time-Optimization",
      orgZh: "G. Trupiano (CUDA / C++ · 2026) 及其他 GitHub EBL 工具",
      orgEn: "G. Trupiano (CUDA / C++ · 2026) & Other GitHub EBL Tools",
      license: "No License / Mixed",
      upstreamZh: "全网排查其余公开仓库：gtrupiano/GPU-EBL-Dwell-Time-Optimization 为基于 .ppm 图像的逐像素驻留时间 CUDA 迭代；fbeutel/pypec (PENELOPE 封装) 与 caoyuan96421/openTracer 仅为蒙特卡洛 PSF 生成器而非 PEC 求解器；paulclou/EBL-Proximity-Effect-Correction (MIT) 为单文件教学 Notebook；blumjn/PECS 为未完成草稿。",
      upstreamEn: "Ecosystem sweep: GPU-EBL-Dwell-Time-Optimization runs CUDA pixel dwell-time iteration on .ppm images; fbeutel/pypec & caoyuan96421/openTracer are MC PSF generators only; paulclou/EBL-Proximity-Effect-Correction (MIT) is a single notebook; blumjn/PECS is WIP.",
      statusClass: "status-upgraded",
      statusZh: "填补 MIT + 二进制 GDSII + 开放宏补偿空白",
      statusEn: "Fills Permissive MIT + Binary GDSII Gap",
      diffZh: "排查证实此前 GitHub 尚无采用宽松 MIT 许可、原生支持二进制 GDSII 编解码与 100 kV 跨场宏垫闭合 erf 补偿的开源 EBL PEC 工具链。",
      diffEn: "Confirms EBL-Sim fills the open-source gap for a permissive MIT-licensed, binary-GDSII-capable, macro-compensated EBL PEC workbench.",
    },
  ];

  const ACADEMIC_REFS = [
    {
      key: "Chang1975",
      cite: 'T. H. P. Chang, "Proximity effect in electron-beam lithography," J. Vac. Sci. Technol. 12(6), 1271–1275 (1975).',
      doi: "10.1116/1.568515",
      roleZh: "双高斯点扩散函数（前向散射 α + 背散射 β, η）标准归一化公式来源。",
      roleEn: "Foundational normalized Double-Gaussian EBL Point Spread Function (α, β, η).",
      bib: `@article{Chang1975Proximity,\n  author = {Chang, T. H. P.},\n  title = {Proximity effect in electron-beam lithography},\n  journal = {Journal of Vacuum Science and Technology},\n  volume = {12},\n  number = {6},\n  pages = {1271--1275},\n  year = {1975},\n  doi = {10.1116/1.568515}\n}`,
    },
    {
      key: "Parikh1978_1979",
      cite: 'Mihir Parikh, "Self-consistent proximity effect correction technique for resist exposure (SPECTRE)," J. Vac. Sci. Technol. 15(3), 931–933 (1978); and "Corrections to proximity effects in electron beam lithography. I. Theory," J. Appl. Phys. 50(6), 4371–4377 (1979).',
      doi: "10.1063/1.326423",
      roleZh: "子图形平均沉积能量自洽积分方程组与二维 erf 矩形互作用解析积分理论。",
      roleEn: "Self-consistent average absorbed-energy integral equation & analytic 2D erf rectangle kernel.",
      bib: `@article{Parikh1979Theory,\n  author = {Parikh, Mihir},\n  title = {Corrections to proximity effects in electron beam lithography. {I}. {Theory}},\n  journal = {Journal of Applied Physics},\n  volume = {50},\n  number = {6},\n  pages = {4371--4377},\n  year = {1979},\n  doi = {10.1063/1.326423}\n}`,
    },
    {
      key: "Kratschmer1981",
      cite: 'E. Kratschmer, "Verification of a proximity effect correction program in electron-beam lithography," J. Vac. Sci. Technol. 19(4), 1264–1268 (1981).',
      doi: "10.1116/1.571257",
      roleZh: "将图形剖分为外周边缘窄条带（Edge Strips）与内部子块以同时消除图内与图间邻近效应的改进方法。",
      roleEn: "Edge-strip + interior sub-shape dissection refinement of Parikh's self-consistent PEC.",
      bib: `@article{Kratschmer1981Verification,\n  author = {Kratschmer, E.},\n  title = {Verification of a proximity effect correction program in electron-beam lithography},\n  journal = {Journal of Vacuum Science and Technology},\n  volume = {19},\n  number = {4},\n  pages = {1264--1268},\n  year = {1981},\n  doi = {10.1116/1.571257}\n}`,
    },
    {
      key: "Chow1983",
      cite: 'D. G. L. Chow, J. F. McDonald, D. C. King, W. Smith, K. Molnar, and A. J. Steckl, "An image processing approach to fast, efficient proximity correction for electron beam lithography," J. Vac. Sci. Technol. B 1(4), 1383–1390 (1983).',
      doi: "10.1116/1.582705",
      roleZh: "频域傅里叶变换 / 正则化维纳反卷积邻近效应校正经典文献。",
      roleEn: "Classical Fourier-transform / regularized deconvolution PEC formulation.",
      bib: `@article{Chow1983ImageProcessingPEC,\n  author = {Chow, D. G. L. and McDonald, J. F. and King, D. C. and Smith, W. and Molnar, K. and Steckl, A. J.},\n  title = {An image processing approach to fast, efficient proximity correction for electron beam lithography},\n  journal = {Journal of Vacuum Science \\& Technology B},\n  volume = {1},\n  number = {4},\n  pages = {1383--1390},\n  year = {1983},\n  doi = {10.1116/1.582705}\n}`,
    },
    {
      key: "Owen1983GHOST",
      cite: 'G. Owen and P. Rissman, "Proximity effect correction for electron beam lithography by equalization of background dose," J. Appl. Phys. 54(6), 3573–3581 (1983).',
      doi: "10.1063/1.332426",
      roleZh: "GHOST 反向散焦补光背底能量均衡理论。",
      roleEn: "GHOST reverse-tone defocused background-dose equalization theory.",
      bib: `@article{Owen1983GHOST,\n  author = {Owen, Geraint and Rissman, Paul},\n  title = {Proximity effect correction for electron beam lithography by equalization of background dose},\n  journal = {Journal of Applied Physics},\n  volume = {54},\n  number = {6},\n  pages = {3573--3581},\n  year = {1983},\n  doi = {10.1063/1.332426}\n}`,
    },
    {
      key: "RishtonKern1987",
      cite: 'S. A. Rishton and D. P. Kern, "Point exposure distribution measurements for proximity correction in electron beam lithography on a sub-100 nm scale," J. Vac. Sci. Technol. B 5(1), 135–141 (1987).',
      doi: "10.1116/1.583847",
      roleZh: "亚 100 nm 尺度电子束点扩散函数实验标定基准。",
      roleEn: "Sub-100 nm experimental EBL point exposure distribution metrology benchmark.",
      bib: `@article{Rishton1987PSF,\n  author = {Rishton, S. A. and Kern, D. P.},\n  title = {Point exposure distribution measurements for proximity correction in electron beam lithography on a sub-100 nm scale},\n  journal = {Journal of Vacuum Science \\& Technology B},\n  volume = {5},\n  number = {1},\n  pages = {135--141},\n  year = {1987},\n  doi = {10.1116/1.583847}\n}`,
    },
    {
      key: "Mack1987",
      cite: 'Chris A. Mack, "Development of Positive Photoresists," J. Electrochem. Soc. 134(1), 148–152 (1987).',
      doi: "10.1149/1.2100396",
      roleZh: "四参数动力学显影速率方程（R_max, R_min, γ, E_th），用于本工作台五层厚胶三维显影有效底部轮廓算子。",
      roleEn: "4-parameter kinetic resist dissolution model adapted for the 5-slice 3D thick-resist dissolution oracle.",
      bib: `@article{Mack1987Development,\n  author = {Mack, Chris A.},\n  title = {Development of Positive Photoresists},\n  journal = {Journal of The Electrochemical Society},\n  volume = {134},\n  number = {1},\n  pages = {148--152},\n  year = {1987},\n  doi = {10.1149/1.2100396}\n}`,
    },
    {
      key: "Eisenmann1993",
      cite: 'H. Eisenmann, T. Waas, and H. Hartmann, "PROXECCO—Proximity effect correction by convolution," J. Vac. Sci. Technol. B 11(6), 2741–2745 (1993).',
      doi: "10.1116/1.586594",
      roleZh: "PROXECCO 开放域傅里叶卷积反演邻近效应校正理论来源。",
      roleEn: "PROXECCO FFT convolution deconvolution proximity effect correction.",
      bib: `@article{Eisenmann1993PROXECCO,\n  author = {Eisenmann, Hans and Waas, Thomas and Hartmann, Hans},\n  title = {{PROXECCO}---Proximity effect correction by convolution},\n  journal = {Journal of Vacuum Science \\& Technology B},\n  volume = {11},\n  number = {6},\n  pages = {2741--2745},\n  year = {1993},\n  doi = {10.1116/1.586594}\n}`,
    },
    {
      key: "Aya1996",
      cite: 'S. Aya, K. Kise, H. Yabe, and K. Marumoto, "Validity of Double and Triple Gaussian Functions for Proximity Effect Correction in Electron Beam Lithography," Jpn. J. Appl. Phys. 35, 1929–1936 (1996).',
      doi: "10.1143/JJAP.35.1929",
      roleZh: "双高斯与三项（含短程指数尾项，为 urpec v2 与 EvoDose 所引用）PSF 适用性验证文献。",
      roleEn: "Double/Triple-Gaussian + stretched-exponential PSF validation cited by urpec v2 and EvoDose.",
      bib: `@article{Aya1996PSF,\n  author = {Aya, Sunao and Kise, Koji and Yabe, Hideki and Marumoto, Kenji},\n  title = {Validity of Double and Triple Gaussian Functions for Proximity Effect Correction in Electron Beam Lithography},\n  journal = {Japanese Journal of Applied Physics},\n  volume = {35},\n  pages = {1929--1936},\n  year = {1996},\n  doi = {10.1143/JJAP.35.1929}\n}`,
    },
    {
      key: "Yao2023PESA",
      cite: 'Wenze Yao, Hongcheng Xu, Haojie Zhao, Ming Tao, and Jie Liu, "Fast and accurate proximity effect correction algorithm based on pattern edge shape adjustment for electron beam lithography," Microelectronics Journal 133, 105718 (2023).',
      doi: "10.1016/j.mejo.2023.105718",
      roleZh: "PESA 纯二值恒定剂量图形边缘法向整数偏移校正算法（算法 1，式 5–13）直接来源。",
      roleEn: "Direct mathematical source for pure binary pattern edge shape adjustment (PESA, Algorithm 1, Eqs. 5–13).",
      bib: `@article{Yao2023PESA,\n  author = {Yao, Wenze and Xu, Hongcheng and Zhao, Haojie and Tao, Ming and Liu, Jie},\n  title = {Fast and accurate proximity effect correction algorithm based on pattern edge shape adjustment for electron beam lithography},\n  journal = {Microelectronics Journal},\n  volume = {133},\n  pages = {105718},\n  year = {2023},\n  doi = {10.1016/j.mejo.2023.105718}\n}`,
    },
  ];

  function makeLut(stops) {
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = stops[0], s1 = stops[stops.length - 1];
      for (let k = 0; k < stops.length - 1; k++) {
        if (t >= stops[k][0] && t <= stops[k + 1][0]) {
          s0 = stops[k]; s1 = stops[k + 1]; break;
        }
      }
      const u = (t - s0[0]) / Math.max(1e-6, s1[0] - s0[0]);
      lut[i * 3 + 0] = Math.round(s0[1][0] + u * (s1[1][0] - s0[1][0]));
      lut[i * 3 + 1] = Math.round(s0[1][1] + u * (s1[1][1] - s0[1][1]));
      lut[i * 3 + 2] = Math.round(s0[1][2] + u * (s1[1][2] - s0[1][2]));
    }
    return lut;
  }

  const PLASMA_LUT = makeLut([
    [0.0, [13, 8, 135]],
    [0.25, [106, 0, 168]],
    [0.5, [177, 42, 144]],
    [0.75, [225, 100, 98]],
    [0.9, [252, 166, 54]],
    [1.0, [240, 249, 33]],
  ]);

  const ENERGY_LUT = makeLut([
    [0.0, [6, 16, 26]],
    [0.32, [20, 78, 99]],
    [0.5, [16, 185, 129]],
    [0.76, [250, 204, 21]],
    [1.0, [254, 249, 195]],
  ]);

  const state = {
    lang: "zh",
    theme: "dark",
    mode: "preset",
    presetId: "G5",
    zoomRoi: true,
    mapMode: "dose",
    provTab: "audit",
    selectedSolvers: new Set([
      "uncorrected",
      "wiener_periodic",
      "wiener_open_macro",
      "richardson_fixed",
      "parikh_subshape",
      "yao_pesa_binary",
    ]),
    customRects: [
      [-260, -340, -160, 120],
      [-260, 20, 280, 120],
    ],
    gdsParsed: null,
    dragStart: null,
    dragCur: null,
    cutY: 0,
    sim: null,
  };

  const el = (id) => document.getElementById(id);

  function toast(msg) {
    const t = el("toastMsg");
    t.textContent = msg;
    t.classList.remove("hidden");
    clearTimeout(toast._tm);
    toast._tm = setTimeout(() => t.classList.add("hidden"), 2400);
  }

  function marchingSquaresFlat(field, ny, nx, xAxis, yAxis, iso) {
    const segs = [];
    const interp = (v1, v2, p1, p2) => {
      const dv = v2 - v1;
      const t = Math.abs(dv) < 1e-12 ? 0.5 : Math.max(0, Math.min(1, (iso - v1) / dv));
      return p1 + t * (p2 - p1);
    };
    for (let j = 0; j < ny - 1; j++) {
      const y0 = yAxis[j], y1 = yAxis[j + 1];
      const r0 = j * nx, r1 = (j + 1) * nx;
      for (let i = 0; i < nx - 1; i++) {
        const x0 = xAxis[i], x1 = xAxis[i + 1];
        const v0 = field[r0 + i], v1 = field[r0 + i + 1];
        const v2 = field[r1 + i + 1], v3 = field[r1 + i];
        let idx = 0;
        if (v0 >= iso) idx |= 1;
        if (v1 >= iso) idx |= 2;
        if (v2 >= iso) idx |= 4;
        if (v3 >= iso) idx |= 8;
        if (idx === 0 || idx === 15) continue;

        const pB = [interp(v0, v1, x0, x1), y0];
        const pR = [x1, interp(v1, v2, y0, y1)];
        const pT = [interp(v3, v2, x0, x1), y1];
        const pL = [x0, interp(v0, v3, y0, y1)];
        if (idx === 1 || idx === 14) segs.push([pL, pB]);
        else if (idx === 2 || idx === 13) segs.push([pB, pR]);
        else if (idx === 3 || idx === 12) segs.push([pL, pR]);
        else if (idx === 4 || idx === 11) segs.push([pR, pT]);
        else if (idx === 6 || idx === 9) segs.push([pB, pT]);
        else if (idx === 7 || idx === 8) segs.push([pL, pT]);
        else if (idx === 5 || idx === 10) {
          const c = 0.25 * (v0 + v1 + v2 + v3) >= iso;
          if ((idx === 5 && c) || (idx === 10 && !c)) segs.push([pL, pT], [pB, pR]);
          else segs.push([pL, pB], [pR, pT]);
        }
      }
    }
    return segs;
  }

  function computeViewBounds(sim) {
    const { nx, ny, xAxis, yAxis, targetRects } = sim;
    const full = { x0: xAxis[0], x1: xAxis[nx - 1], y0: yAxis[0], y1: yAxis[ny - 1] };
    if (!state.zoomRoi || !targetRects || targetRects.length === 0) return full;
    let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
    for (const r of targetRects) {
      if (r[0] < bx0) bx0 = r[0];
      if (r[1] < by0) by0 = r[1];
      if (r[2] > bx1) bx1 = r[2];
      if (r[3] > by1) by1 = r[3];
    }
    const cx = 0.5 * (bx0 + bx1);
    const cy = 0.5 * (by0 + by1);
    const fullSpan = Math.max(full.x1 - full.x0, full.y1 - full.y0);
    const featSpan = Math.max(bx1 - bx0, by1 - by0, 120);
    const half = Math.min(0.5 * fullSpan, 0.66 * featSpan);
    if (half * 2 >= 0.92 * fullSpan) return full;
    let vx0 = cx - half, vx1 = cx + half;
    let vy0 = cy - half, vy1 = cy + half;
    if (vx0 < full.x0) { vx1 += full.x0 - vx0; vx0 = full.x0; }
    if (vx1 > full.x1) { vx0 -= vx1 - full.x1; vx1 = full.x1; }
    if (vy0 < full.y0) { vy1 += full.y0 - vy0; vy0 = full.y0; }
    if (vy1 > full.y1) { vy0 -= vy1 - full.y1; vy1 = full.y1; }
    return {
      x0: Math.max(full.x0, vx0),
      x1: Math.min(full.x1, vx1),
      y0: Math.max(full.y0, vy0),
      y1: Math.min(full.y1, vy1),
    };
  }

  function readHyperParams() {
    let doseMax = Number(el("doseMaxIn").value);
    if (!Number.isFinite(doseMax) || doseMax < 1.0) doseMax = 2.5;
    doseMax = Math.min(5.0, Math.max(1.0, doseMax));

    let doseLevels = Math.round(Number(el("doseLevelsIn").value) || 64);
    doseLevels = Math.min(256, Math.max(2, doseLevels));

    let doseMin = Number(el("doseMinIn").value);
    if (!Number.isFinite(doseMin) || doseMin < 0) doseMin = doseMax / doseLevels;
    doseMin = Math.min(0.95 * doseMax, Math.max(0.0, doseMin));

    let wienerEps = Number(el("wienerEpsIn").value);
    if (!Number.isFinite(wienerEps) || wienerEps <= 0) wienerEps = 0.025;
    wienerEps = Math.min(1.0, Math.max(1e-4, wienerEps));

    const urpecIters = Math.min(40, Math.max(1, Math.round(Number(el("urpecItersIn").value) || 6)));
    const urpecGain = Math.min(2.2, Math.max(0.1, Number(el("urpecGainIn").value) || 1.2));
    const urpecLevels = Math.min(64, Math.max(2, Math.round(Number(el("urpecLvlsIn").value) || 15)));
    const parikhEdgeNm = Math.min(60, Math.max(4, Number(el("parikhEdgeIn").value) || 10));
    const parikhBlockNm = Math.min(160, Math.max(2 * parikhEdgeNm, Number(el("parikhBlockIn").value) || 40));
    const parikhIters = Math.min(50, Math.max(1, Math.round(Number(el("parikhItersIn").value) || 10)));
    const pesaIters = Math.min(60, Math.max(1, Math.round(Number(el("pesaItersIn").value) || 20)));

    const mackGamma = Math.min(30, Math.max(1.5, Number(el("mackGammaIn").value) || 7.5));
    const mackRmax = Math.min(300, Math.max(1.0, Number(el("mackRmaxIn").value) || 25.0));
    const mackRmin = Math.min(5.0, Math.max(0.0, Number(el("mackRminIn").value) || 0.03));

    const loEff = Math.max(doseMin, doseMax / doseLevels);
    el("solverParamSummary").textContent =
      state.lang === "zh"
        ? `D∈[${loEff.toFixed(3)}, ${doseMax.toFixed(2)}]× · ${doseLevels}级 DAC · ε=${formatCleanFloat(wienerEps, 4)} · urpec ${urpecIters}步/${urpecLevels}档 · Parikh ${parikhEdgeNm}/${parikhBlockNm}nm`
        : `D∈[${loEff.toFixed(3)}, ${doseMax.toFixed(2)}]× · ${doseLevels}-DAC · ε=${formatCleanFloat(wienerEps, 4)} · urpec ${urpecIters}it/${urpecLevels}lvl · Parikh ${parikhEdgeNm}/${parikhBlockNm}nm`;

    el("gdsEncodingHint").textContent =
      state.lang === "zh"
        ? `GDSII: <几何>__<求解器>.gds · Layer 1 · Datatype 0..${doseLevels - 1} (${doseLevels}级 dose-datatype) · Unit 1µm / DBU 1nm + .dose_table.{json,csv}`
        : `GDSII: <geom>__<solver>.gds · Layer 1 · Datatype 0..${doseLevels - 1} (${doseLevels}-lvl dose-datatype) · Unit 1µm / DBU 1nm + .dose_table.{json,csv}`;

    return {
      doseMin,
      doseMax,
      doseLevels,
      wienerEps,
      urpecIters,
      urpecGain,
      urpecLevels,
      parikhEdgeNm,
      parikhBlockNm,
      parikhIters,
      pesaIters,
      mackOpts: { gamma: mackGamma, rMax: mackRmax, rMin: mackRmin },
    };
  }

  function resolveAndValidatePsf(caseDefaultPsf, caseDefaultKv) {
    const sel = el("psfRegimeSelect").value;
    const warnBox = el("psfConstraintMsg");
    const warnings = [];

    let alphaNm, betaNm, eta, kv;
    if (sel === "case" && caseDefaultPsf) {
      alphaNm = Number(caseDefaultPsf.alpha_nm);
      betaNm = Number(caseDefaultPsf.beta_nm);
      eta = Number(caseDefaultPsf.eta);
      kv = caseDefaultKv || (betaNm >= 10000 ? 100 : 30);
    } else if (sel === "100kV") {
      alphaNm = 10.0; betaNm = 30000.0; eta = 0.85; kv = 100;
    } else if (sel === "30kV" || (sel === "case" && !caseDefaultPsf)) {
      alphaNm = 10.0; betaNm = 2850.0; eta = 0.67; kv = 30;
    } else {
      const rawA = Number(el("alphaIn").value);
      const rawB = Number(el("betaIn").value);
      const rawE = Number(el("etaIn").value);

      if (!Number.isFinite(rawA) || rawA <= 0) {
        warnings.push(state.lang === "zh" ? "α 必须 > 0（已钳位至 1 nm）" : "α must be > 0 (clamped to 1 nm)");
        alphaNm = 1.0;
        el("alphaIn").value = "1";
      } else {
        alphaNm = rawA;
      }

      if (!Number.isFinite(rawE) || rawE < 0) {
        warnings.push(
          state.lang === "zh"
            ? "物理约束违背：背散射比 η 不能为负（要求 η ≥ 0，已钳位至 0）"
            : "Physical constraint: η cannot be negative (η ≥ 0 enforced, clamped to 0)"
        );
        eta = 0.0;
        el("etaIn").value = "0";
      } else {
        eta = rawE;
      }

      if (!Number.isFinite(rawB) || rawB <= alphaNm) {
        const fixedB = Math.max(5.0 * alphaNm, 50.0);
        warnings.push(
          state.lang === "zh"
            ? `物理约束违背：背散射程 β 必须显著大于前向散射 α（已修正为 ${formatCleanFloat(fixedB, 1)} nm）`
            : `Physical constraint: β must exceed α (clamped to ${formatCleanFloat(fixedB, 1)} nm)`
        );
        betaNm = fixedB;
        el("betaIn").value = String(fixedB);
      } else {
        betaNm = rawB;
        if (betaNm < 5.0 * alphaNm) {
          warnings.push(
            state.lang === "zh"
              ? `⚠ 物理量级提示：当前 β/α = ${(betaNm / alphaNm).toFixed(1)} < 5（电子束物理中通常要求 β ≫ α，即 β ≥ 5α）`
              : `⚠ Physical regime warning: β/α = ${(betaNm / alphaNm).toFixed(1)} < 5 (EBL backscattering typically satisfies β ≫ α, β ≥ 5α)`
          );
        }
      }
      kv = betaNm >= 10000 ? 100 : 30;
    }

    const cleanEtaStr = formatCleanFloat(eta, 4);
    const betaDisp = betaNm >= 1000 ? `${formatCleanFloat(betaNm / 1000, 2)}µm` : `${formatCleanFloat(betaNm, 1)}nm`;
    el("activePsfReadout").textContent = `α=${formatCleanFloat(alphaNm, 2)}nm · β=${betaDisp} · η=${cleanEtaStr}`;

    if (warnings.length > 0) {
      warnBox.textContent = warnings.join(" | ");
      warnBox.classList.remove("hidden");
    } else {
      warnBox.textContent = "";
      warnBox.classList.add("hidden");
    }

    return {
      psf: { alpha_nm: alphaNm, beta_nm: betaNm, eta: Number(cleanEtaStr) },
      kv,
    };
  }

  function renderSolverList() {
    const box = el("solverToggles");
    box.innerHTML = SOLVER_DEFS.map((s) => {
      const checked = state.selectedSolvers.has(s.id) ? "checked" : "";
      const name = state.lang === "zh" ? s.zh : s.en;
      const desc = state.lang === "zh" ? s.descZh : s.descEn;
      const linkHtml = s.repoSlug
        ? `<a class="src-badge repo-link" href="${s.repoUrl}" target="_blank" rel="noopener noreferrer" title="GitHub: ${s.repoSlug}">GitHub↗</a>`
        : `<a class="src-badge" href="${s.citeUrl}" target="_blank" rel="noopener noreferrer" title="${s.citeLabel}">${s.citeLabel}↗</a>`;
      return `
        <div class="solver-row" title="${desc}">
          <label class="solver-label">
            <input type="checkbox" autocomplete="off" data-solver-cb="${s.id}" ${checked} />
            <span class="solver-swatch" style="background:${s.color}"></span>
            <span class="solver-name">${name}</span>
          </label>
          ${linkHtml}
        </div>
      `;
    }).join("");

    box.querySelectorAll("[data-solver-cb]").forEach((cb) => {
      cb.addEventListener("change", () => {
        const id = cb.dataset.solverCb;
        if (cb.checked) state.selectedSolvers.add(id);
        else state.selectedSolvers.delete(id);
        runSimulation();
      });
    });
  }

  function renderPresetInfo() {
    const c = B.cases[state.presetId];
    if (!c) return;
    document.querySelectorAll("[data-quick]").forEach((btn) => {
      btn.classList.toggle("active-chip", btn.dataset.quick === state.presetId);
    });
    const fovX = c.nx * c.dx_nm, fovY = c.ny * c.dx_nm;
    const cleanEta = formatCleanFloat(c.psf.eta, 4);
    const macroZh = c.macro_pads_nm.length
      ? `${c.macro_pads_nm.length}×外部宏垫 (erf)`
      : "开放视野 (0% 宏垫)";
    const macroEn = c.macro_pads_nm.length
      ? `${c.macro_pads_nm.length}× macro pads (erf)`
      : "Open field (0% macro)";
    el("presetInfoBox").innerHTML =
      state.lang === "zh"
        ? `<div><strong>${c.nx}×${c.ny}</strong> @ ${c.dx_nm}nm (${fovX}×${fovY}nm) · CD <strong>${c.nominal_cd_nm}nm</strong></div><div>标配 α=${formatCleanFloat(c.psf.alpha_nm, 2)}nm, β=${formatCleanFloat(c.psf.beta_nm / 1000, 2)}µm, η=${cleanEta} · ${macroZh}</div>`
        : `<div><strong>${c.nx}×${c.ny}</strong> @ ${c.dx_nm}nm (${fovX}×${fovY}nm) · CD <strong>${c.nominal_cd_nm}nm</strong></div><div>Default α=${formatCleanFloat(c.psf.alpha_nm, 2)}nm, β=${formatCleanFloat(c.psf.beta_nm / 1000, 2)}µm, η=${cleanEta} · ${macroEn}</div>`;
  }

  function syncCustomJson() {
    el("customRectsText").value = JSON.stringify(state.customRects);
    drawCustomCanvas();
  }

  function drawCustomCanvas() {
    const cv = el("drawCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    const fov = Math.max(300, Number(el("customFov").value) || 1000);
    const half = fov / 2;
    const mapX = (x) => ((x + half) / fov) * w;
    const mapY = (y) => ((half - y) / fov) * h;

    ctx.fillStyle = "#061017";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#162d3a";
    ctx.lineWidth = 1;
    for (let k = 1; k < 8; k++) {
      const p = (w * k) / 8;
      ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(w, p); ctx.stroke();
    }
    ctx.strokeStyle = "#295166";
    ctx.beginPath();
    ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
    ctx.stroke();

    for (const r of state.customRects) {
      const x = mapX(r[0]), y = mapY(r[3]);
      ctx.fillStyle = "rgba(56, 189, 248, 0.30)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.fillRect(x, y, mapX(r[2]) - x, mapY(r[1]) - y);
      ctx.strokeRect(x, y, mapX(r[2]) - x, mapY(r[1]) - y);
    }

    if (state.dragStart && state.dragCur) {
      const x0 = Math.min(state.dragStart[0], state.dragCur[0]);
      const x1 = Math.max(state.dragStart[0], state.dragCur[0]);
      const y0 = Math.min(state.dragStart[1], state.dragCur[1]);
      const y1 = Math.max(state.dragStart[1], state.dragCur[1]);
      const x = mapX(x0), y = mapY(y1);
      ctx.fillStyle = "rgba(16, 185, 129, 0.28)";
      ctx.strokeStyle = "#10b981";
      ctx.fillRect(x, y, mapX(x1) - x, mapY(y0) - y);
      ctx.strokeRect(x, y, mapX(x1) - x, mapY(y0) - y);
    }
  }

  function fitHeatmapCanvasSizes() {
    document.querySelectorAll(".hm-canvas-wrap").forEach((wrap) => {
      const cv = wrap.querySelector(".hm-canvas");
      if (!cv) return;
      const rect = wrap.getBoundingClientRect();
      const side = Math.max(82, Math.floor(Math.min(rect.width, rect.height) - 2));
      cv.style.width = `${side}px`;
      cv.style.height = `${side}px`;
    });
  }

  function syncColorbarLegend() {
    const grad = el("cbarGrad");
    const cMin = el("cbarMin");
    const cMax = el("cbarMax");
    const clipBadge = el("cbarClipBadge");
    const sim = state.sim;
    const dMax = sim && sim.hyper ? sim.hyper.doseMax : B.dose_max;

    grad.classList.remove("energy-grad", "xor-grad");
    if (state.mapMode === "dose") {
      cMin.textContent = "0";
      cMax.textContent = `${formatCleanFloat(dMax, 2)}×`;
    } else if (state.mapMode === "energy") {
      grad.classList.add("energy-grad");
      cMin.textContent = "0";
      cMax.textContent = "2·E_th";
    } else {
      grad.classList.add("xor-grad");
      cMin.textContent = state.lang === "zh" ? "蓝:欠曝" : "Under";
      cMax.textContent = state.lang === "zh" ? "红:过曝" : "Over";
    }

    if (sim && sim.results) {
      let maxSat = 0.0, maxNeg = 0.0, satName = "", negName = "";
      for (const r of sim.results) {
        if (r.doseStats.satClipPct > maxSat) {
          maxSat = r.doseStats.satClipPct;
          satName = state.lang === "zh" ? r.def.shortZh : r.def.shortEn;
        }
        if (r.doseStats.negClipPct > maxNeg) {
          maxNeg = r.doseStats.negClipPct;
          negName = state.lang === "zh" ? r.def.shortZh : r.def.shortEn;
        }
      }
      const notes = [];
      if (maxSat > 0) {
        notes.push(
          state.lang === "zh"
            ? `过冲饱和截断 ${satName} ${maxSat.toFixed(1)}%`
            : `Overshoot clip ${satName} ${maxSat.toFixed(1)}%`
        );
      }
      if (maxNeg > 0) {
        notes.push(
          state.lang === "zh"
            ? `负剂量截断 ${negName} ${maxNeg.toFixed(1)}%`
            : `Neg-dose clip ${negName} ${maxNeg.toFixed(1)}%`
        );
      }
      if (notes.length > 0) {
        clipBadge.textContent = `⚠ ${notes.join(" · ")}`;
        clipBadge.classList.remove("hidden");
      } else {
        clipBadge.textContent = "";
        clipBadge.classList.add("hidden");
      }
    }
  }

  function runSimulation() {
    const tStart = performance.now();
    const eTh = Number(el("ethSlider").value) || 0.5;
    const use3d = el("mack3dToggle").checked;
    const thickNm = Number(el("thickSlider").value) || 200;
    const hyper = readHyperParams();

    let ny, nx, dxNm, targetRects, macroPads, psf, nominalCd, beamKv, title, geometrySlug, target;
    let originNm = [0, 0];

    if (state.mode === "preset") {
      const c = B.cases[state.presetId];
      ny = c.ny; nx = c.nx; dxNm = c.dx_nm;
      targetRects = c.target_rects_nm;
      macroPads = c.macro_pads_nm;
      nominalCd = c.nominal_cd_nm;
      const resolved = resolveAndValidatePsf(c.psf, c.beam_kv);
      psf = resolved.psf;
      beamKv = resolved.kv;
      title = state.lang === "zh" ? c.label_zh : c.label_en;
      geometrySlug = slugifyToken(`${state.presetId}_${c.label_en.replace(/^G\d+\s*[·:-]?\s*/i, "")}`);
      target = E.rasterizeRectsNm(targetRects, ny, nx, dxNm);
    } else if (state.mode === "custom") {
      const fov = Math.max(300, Math.min(3000, Number(el("customFov").value) || 1000));
      dxNm = Math.max(2, Math.min(25, Number(el("customDx").value) || 5));
      let nPx = 2 * Math.round((0.5 * fov) / dxNm) + 1;
      if (nPx > 281) {
        dxNm = Math.ceil(fov / 280);
        nPx = 2 * Math.round((0.5 * fov) / dxNm) + 1;
      }
      ny = nPx; nx = nPx;
      nominalCd = Math.max(20, Number(el("customCd").value) || 100);
      try {
        const parsedR = JSON.parse(el("customRectsText").value || "[]");
        if (Array.isArray(parsedR)) state.customRects = parsedR;
      } catch (_e) {}
      try {
        const parsedM = JSON.parse(el("customMacrosText").value || "[]");
        macroPads = Array.isArray(parsedM) ? parsedM : [];
      } catch (_e) {
        macroPads = [];
      }
      targetRects = state.customRects;
      target = E.rasterizeRectsNm(targetRects, ny, nx, dxNm);
      const resolved = resolveAndValidatePsf(null, 30);
      psf = resolved.psf; beamKv = resolved.kv;
      title = state.lang === "zh" ? "手绘曼哈顿版图" : "Custom Manhattan Layout";
      geometrySlug = `custom_${fov}nm_cd${nominalCd}nm`;
    } else {
      if (!state.gdsParsed) return;
      dxNm = Math.max(2, Number(el("gdsDx").value) || 5);
      const span = Math.max(state.gdsParsed.spanXNm, state.gdsParsed.spanYNm) + 200;
      let nPx = 2 * Math.ceil((0.5 * span) / dxNm) + 1;
      if (nPx > 321) {
        dxNm = Math.ceil(span / 320);
        nPx = 2 * Math.ceil((0.5 * span) / dxNm) + 1;
      }
      ny = nPx; nx = nPx;
      targetRects = state.gdsParsed.rectsNm;
      originNm = Array.isArray(state.gdsParsed.originNm) ? state.gdsParsed.originNm : [0, 0];
      macroPads = [];
      target =
        Array.isArray(state.gdsParsed.polygonsNm) && state.gdsParsed.polygonsNm.length > 0 && E.rasterizePolygonsNm
          ? E.rasterizePolygonsNm(state.gdsParsed.polygonsNm, ny, nx, dxNm)
          : E.rasterizeRectsNm(targetRects, ny, nx, dxNm);
      nominalCd = 80;
      const resolved = resolveAndValidatePsf(null, 30);
      psf = resolved.psf; beamKv = resolved.kv;
      title = `GDSII: ${state.gdsParsed.filename}`;
      geometrySlug = slugifyToken(state.gdsParsed.filename);
    }

    const mp = E.getMackParams(beamKv, thickNm, hyper.mackOpts);
    el("mackReadonlyMeta").textContent =
      `${mp.nSlices}-slice · m_th=${mp.mTh.toFixed(2)} · σ_spot=${mp.spotSigma.toFixed(1)}nm · σ_diff=${mp.diffSigma.toFixed(1)}nm · σ_z=${mp.depthSpread.toFixed(1)}nm`;

    const xAxis = new Float64Array(nx);
    const yAxis = new Float64Array(ny);
    const cx = (nx - 1) * 0.5, cy = (ny - 1) * 0.5;
    for (let i = 0; i < nx; i++) xAxis[i] = (i - cx) * dxNm;
    for (let j = 0; j < ny; j++) yAxis[j] = (j - cy) * dxNm;

    const op = E.getOpenOperator(ny, nx, dxNm, psf);
    const ext = E.computeMacroEnergy(ny, nx, dxNm, macroPads, psf);
    let targetArea = 0;
    for (let i = 0; i < ny * nx; i++) if (target[i] > 0.5) targetArea++;
    targetArea = Math.max(1, targetArea);

    const activeDefs = SOLVER_DEFS.filter((s) => state.selectedSolvers.has(s.id));
    if (activeDefs.length === 0) activeDefs.push(SOLVER_DEFS[0]);

    const results = [];
    for (const def of activeDefs) {
      let r;
      if (def.id === "uncorrected") {
        r = E.solveUncorrected(target, ny, nx, hyper.doseMax, hyper.doseLevels, hyper);
      } else if (def.id === "wiener_periodic") {
        r = E.solvePeceblWiener(target, ny, nx, dxNm, psf, eTh, hyper.doseMax, hyper.doseLevels, false, ext, hyper);
      } else if (def.id === "wiener_open_macro") {
        r = E.solvePeceblWiener(target, ny, nx, dxNm, psf, eTh, hyper.doseMax, hyper.doseLevels, true, ext, hyper);
      } else if (def.id === "richardson_fixed") {
        r = E.solveUrpecRichardson(target, ny, nx, dxNm, psf, eTh, hyper.doseMax, hyper.doseLevels, ext, hyper);
      } else if (def.id === "parikh_subshape") {
        r = E.solveParikhSubshape(target, ny, nx, dxNm, psf, eTh, hyper.doseMax, hyper.doseLevels, ext, hyper);
      } else {
        r = E.solveYaoPesaBinary(target, ny, nx, dxNm, psf, eTh, hyper.doseMax, hyper.doseLevels, ext, hyper);
      }

      const openE = op.forward(r.qDose);
      if (ext) for (let i = 0; i < ny * nx; i++) openE[i] += ext[i];

      const metrics2d = E.evaluateContourMetrics(target, openE, ny, nx, dxNm, eTh, nominalCd);
      const evalField = use3d
        ? E.evaluate3dMackBottomField(openE, ny, nx, dxNm, eTh, thickNm, beamKv, hyper.mackOpts)
        : openE;
      const m = use3d
        ? E.evaluateContourMetrics(target, evalField, ny, nx, dxNm, eTh, nominalCd)
        : metrics2d;

      let dSum = 0.0;
      for (let i = 0; i < ny * nx; i++) dSum += r.qDose[i];

      results.push({
        def,
        dose: r.qDose,
        energy: evalField,
        rawShapes: r.rawCount,
        coalescedCount: r.coalescedRects.length,
        coalRects: r.coalescedRects,
        doseStats: r.doseStats,
        writeTimeX: dSum / targetArea,
        metrics: m,
        metrics2d,
      });
    }

    const totalMs = performance.now() - tStart;
    state.cutY = Math.max(yAxis[0], Math.min(yAxis[ny - 1], state.cutY));
    const cutSlider = el("cutYSlider");
    cutSlider.min = String(yAxis[0]);
    cutSlider.max = String(yAxis[ny - 1]);
    cutSlider.step = String(dxNm);
    cutSlider.value = String(state.cutY);
    el("cutYMinTick").textContent = `${Math.round(yAxis[0])}`;
    el("cutYMaxTick").textContent = `+${Math.round(yAxis[ny - 1])}`;

    state.sim = {
      title,
      geometrySlug,
      ny,
      nx,
      dxNm,
      originNm,
      xAxis,
      yAxis,
      eTh,
      use3d,
      thickNm,
      psf,
      hyper,
      target,
      targetRects,
      macroPads,
      results,
      totalMs,
    };
    renderDashboard();
  }

  function paintHeatmapCanvas(cv, item, sim, vb) {
    const ctx = cv.getContext("2d");
    const { ny, nx, xAxis, yAxis, eTh, target, targetRects, hyper } = sim;
    const w = cv.width, h = cv.height;
    const dMax = hyper ? hyper.doseMax : B.dose_max;

    const off = document.createElement("canvas");
    off.width = nx; off.height = ny;
    const octx = off.getContext("2d");
    const img = octx.createImageData(nx, ny);
    const eScale = Math.max(1e-6, 2.0 * eTh);

    for (let j = 0; j < ny; j++) {
      const srcOff = (ny - 1 - j) * nx;
      for (let i = 0; i < nx; i++) {
        const p = (j * nx + i) * 4;
        if (state.mapMode === "dose") {
          const v = item.dose[srcOff + i];
          if (v <= 1e-4) {
            img.data[p] = 6; img.data[p + 1] = 13; img.data[p + 2] = 20; img.data[p + 3] = 255;
          } else {
            const ci = Math.max(0, Math.min(255, Math.round((v / dMax) * 255)));
            img.data[p] = PLASMA_LUT[ci * 3];
            img.data[p + 1] = PLASMA_LUT[ci * 3 + 1];
            img.data[p + 2] = PLASMA_LUT[ci * 3 + 2];
            img.data[p + 3] = 255;
          }
        } else if (state.mapMode === "energy") {
          const ev = item.energy[srcOff + i];
          const ci = Math.max(0, Math.min(255, Math.round((ev / eScale) * 255)));
          img.data[p] = ENERGY_LUT[ci * 3];
          img.data[p + 1] = ENERGY_LUT[ci * 3 + 1];
          img.data[p + 2] = ENERGY_LUT[ci * 3 + 2];
          img.data[p + 3] = 255;
        } else {
          const tgt = target[srcOff + i] > 0.5;
          const dev = item.energy[srcOff + i] >= eTh;
          if (tgt && dev) {
            img.data[p] = 16; img.data[p + 1] = 135; img.data[p + 2] = 98; img.data[p + 3] = 255;
          } else if (!tgt && dev) {
            img.data[p] = 239; img.data[p + 1] = 68; img.data[p + 2] = 68; img.data[p + 3] = 255;
          } else if (tgt && !dev) {
            img.data[p] = 59; img.data[p + 1] = 130; img.data[p + 2] = 246; img.data[p + 3] = 255;
          } else {
            img.data[p] = 6; img.data[p + 1] = 13; img.data[p + 2] = 20; img.data[p + 3] = 255;
          }
        }
      }
    }
    octx.putImageData(img, 0, 0);

    const fullX0 = xAxis[0], fullX1 = xAxis[nx - 1];
    const fullY0 = yAxis[0], fullY1 = yAxis[ny - 1];
    const sx0 = ((vb.x0 - fullX0) / Math.max(1e-6, fullX1 - fullX0)) * nx;
    const sx1 = ((vb.x1 - fullX0) / Math.max(1e-6, fullX1 - fullX0)) * nx;
    const sy0 = ((fullY1 - vb.y1) / Math.max(1e-6, fullY1 - fullY0)) * ny;
    const sy1 = ((fullY1 - vb.y0) / Math.max(1e-6, fullY1 - fullY0)) * ny;

    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#060d14";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(off, sx0, sy0, Math.max(1, sx1 - sx0), Math.max(1, sy1 - sy0), 0, 0, w, h);

    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
    ctx.lineWidth = 1;
    for (let k = 1; k < 4; k++) {
      const p = (w * k) / 4;
      ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(w, p); ctx.stroke();
    }
    ctx.restore();

    const mx = (x) => ((x - vb.x0) / Math.max(1e-6, vb.x1 - vb.x0)) * w;
    const my = (y) => ((vb.y1 - y) / Math.max(1e-6, vb.y1 - vb.y0)) * h;

    ctx.save();
    ctx.strokeStyle = "rgba(248, 250, 252, 0.88)";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 3]);
    for (const r of targetRects) {
      const rx = mx(r[0]), ry = my(r[3]);
      ctx.strokeRect(rx, ry, mx(r[2]) - rx, my(r[1]) - ry);
    }
    ctx.restore();

    const segs = marchingSquaresFlat(item.energy, ny, nx, xAxis, yAxis, eTh);
    ctx.save();
    ctx.strokeStyle = "#2dd4bf";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (const [p0, p1] of segs) {
      ctx.moveTo(mx(p0[0]), my(p0[1]));
      ctx.lineTo(mx(p1[0]), my(p1[1]));
    }
    ctx.stroke();
    ctx.restore();

    const cy = my(state.cutY);
    if (cy >= 0 && cy <= h) {
      ctx.save();
      ctx.strokeStyle = "rgba(250, 204, 21, 0.9)";
      ctx.lineWidth = 1.15;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(0, cy);
      ctx.lineTo(w, cy);
      ctx.stroke();
      ctx.restore();
    }

    const spanNm = vb.x1 - vb.x0;
    const barNm = spanNm <= 600 ? 100 : spanNm <= 1400 ? 200 : 500;
    const barPx = (barNm / Math.max(1e-6, spanNm)) * w;
    ctx.save();
    ctx.strokeStyle = "rgba(226, 232, 240, 0.78)";
    ctx.fillStyle = "rgba(226, 232, 240, 0.82)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(w - 8 - barPx, h - 8);
    ctx.lineTo(w - 8, h - 8);
    ctx.stroke();
    ctx.font = "9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${barNm}nm`, w - 8, h - 12);
    ctx.restore();
  }

  function redrawHeatmapsAndCutline() {
    const sim = state.sim;
    if (!sim) return;
    fitHeatmapCanvasSizes();
    syncColorbarLegend();
    const vb = computeViewBounds(sim);
    sim.viewBounds = vb;
    document.querySelectorAll(".hm-canvas").forEach((cv) => {
      const item = sim.results.find((r) => r.def.id === cv.dataset.sid);
      if (item) paintHeatmapCanvas(cv, item, sim, vb);
    });
    renderCutlineSvg();
  }

  function renderCutlineSvg() {
    const sim = state.sim;
    if (!sim) return;
    const { ny, nx, xAxis, yAxis, eTh, targetRects, results, hyper } = sim;
    const fieldMode = el("profileFieldSelect").value;
    const vb = sim.viewBounds || { x0: xAxis[0], x1: xAxis[nx - 1] };

    let rowIdx = 0, bestD = Infinity;
    for (let j = 0; j < ny; j++) {
      const d = Math.abs(yAxis[j] - state.cutY);
      if (d < bestD) { bestD = d; rowIdx = j; }
    }
    const yVal = yAxis[rowIdx];
    el("cutYReadout").textContent = yVal.toFixed(0);

    el("cutlineLegend").innerHTML = results
      .map((r) => {
        const lbl = state.lang === "zh" ? r.def.shortZh : r.def.shortEn;
        return `<span class="cutline-legend-item"><span class="cutline-line-swatch" style="background:${r.def.color}"></span><span>${lbl}</span></span>`;
      })
      .join("");

    const box = el("svgChartBox");
    const boxRect = box.getBoundingClientRect();
    const W = Math.max(280, Math.round(boxRect.width || 420));
    const H = Math.max(120, Math.round(boxRect.height || 168));
    const pL = 38, pR = 12, pT = 10, pB = 21;
    const pw = W - pL - pR, ph = H - pT - pB;
    const xMin = vb.x0, xMax = vb.x1;

    let yTop = fieldMode === "energy" ? Math.max(1.15, eTh * 2.2) : Math.max(2.6, (hyper ? hyper.doseMax : 2.5) * 1.05);
    for (const r of results) {
      const arr = fieldMode === "energy" ? r.energy : r.dose;
      const off = rowIdx * nx;
      for (let i = 0; i < nx; i++) {
        if (xAxis[i] >= xMin && xAxis[i] <= xMax && arr[off + i] * 1.06 > yTop) {
          yTop = arr[off + i] * 1.06;
        }
      }
    }

    const sx = (x) => pL + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
    const sy = (v) => pT + ph - (Math.max(0, v) / yTop) * ph;

    const svg = [];
    svg.push(`<svg viewBox="0 0 ${W} ${H}" width="100%" height="100%">`);
    svg.push(`<defs><clipPath id="plotClip"><rect x="${pL}" y="${pT}" width="${pw}" height="${ph}"/></clipPath></defs>`);
    svg.push(`<rect x="${pL}" y="${pT}" width="${pw}" height="${ph}" fill="#071117" stroke="#1b3544"/>`);

    for (const tr of targetRects) {
      if (yVal >= tr[1] && yVal <= tr[3]) {
        const rx0 = Math.max(pL, sx(tr[0]));
        const rx1 = Math.min(pL + pw, sx(tr[2]));
        if (rx1 > rx0) {
          svg.push(`<rect x="${rx0.toFixed(1)}" y="${pT}" width="${(rx1 - rx0).toFixed(1)}" height="${ph}" fill="rgba(56,189,248,0.12)"/>`);
        }
      }
    }

    for (let k = 0; k <= 4; k++) {
      const v = (yTop * k) / 4;
      const py = sy(v);
      svg.push(`<line x1="${pL}" y1="${py.toFixed(1)}" x2="${pL + pw}" y2="${py.toFixed(1)}" stroke="#122631"/>`);
      svg.push(`<text x="${pL - 4}" y="${(py + 3.5).toFixed(1)}" fill="#8eaab5" font-size="9.5" font-family="monospace" text-anchor="end">${v.toFixed(2)}</text>`);
    }
    for (let k = 0; k <= 4; k++) {
      const xv = xMin + ((xMax - xMin) * k) / 4;
      const px = sx(xv);
      svg.push(`<line x1="${px.toFixed(1)}" y1="${pT}" x2="${px.toFixed(1)}" y2="${pT + ph}" stroke="#122631"/>`);
      svg.push(`<text x="${px.toFixed(1)}" y="${H - 6}" fill="#8eaab5" font-size="9.5" font-family="monospace" text-anchor="middle">${Math.round(xv)}nm</text>`);
    }

    if (fieldMode === "energy") {
      const ty = sy(eTh);
      svg.push(`<line x1="${pL}" y1="${ty.toFixed(1)}" x2="${pL + pw}" y2="${ty.toFixed(1)}" stroke="#facc15" stroke-width="1.3" stroke-dasharray="4,3"/>`);
      svg.push(`<text x="${pL + 5}" y="${(ty - 4).toFixed(1)}" fill="#fde047" font-size="9.5" font-family="monospace">E_th=${eTh.toFixed(2)}</text>`);
    }

    svg.push(`<g clip-path="url(#plotClip)">`);
    results.forEach((r) => {
      const arr = fieldMode === "energy" ? r.energy : r.dose;
      const off = rowIdx * nx;
      const pts = [];
      for (let i = 0; i < nx; i++) pts.push(`${sx(xAxis[i]).toFixed(1)},${sy(arr[off + i]).toFixed(1)}`);
      svg.push(`<polyline fill="none" stroke="${r.def.color}" stroke-width="1.8" points="${pts.join(" ")}"/>`);
    });
    svg.push(`</g></svg>`);
    box.innerHTML = svg.join("");
  }

  function renderDashboard() {
    const sim = state.sim;
    if (!sim) return;

    const ranked = [...sim.results].sort((a, b) => a.metrics.epe_rms_nm - b.metrics.epe_rms_nm);
    const rankOrder = new Map(ranked.map((r, i) => [r.def.id, i + 1]));
    const best = ranked[0];
    const rawItem = sim.results.find((r) => r.def.id === "uncorrected") || ranked[ranked.length - 1];

    if (best.metrics.uncleared) {
      el("kpiBestVal").textContent = state.lang === "zh" ? "未清胶" : "UNCLEARED";
    } else {
      el("kpiBestVal").textContent = `${best.metrics.epe_rms_nm.toFixed(2)} nm`;
    }
    const mackDelta2d = best.metrics.epe_rms_nm - best.metrics2d.epe_rms_nm;
    const mackSign = mackDelta2d >= 0 ? "+" : "";
    el("kpiBestSub").textContent = sim.use3d
      ? `${state.lang === "zh" ? best.def.shortZh : best.def.shortEn} · 3D较2D ${mackSign}${mackDelta2d.toFixed(2)}nm`
      : `${state.lang === "zh" ? best.def.shortZh : best.def.shortEn} (±0.07nm 网格离散)`;

    if (rawItem.metrics.uncleared) {
      el("kpiRawVal").textContent = state.lang === "zh" ? "未清胶" : "UNCLEARED";
      el("kpiRawSub").textContent =
        state.lang === "zh"
          ? `全局 E < E_th (0 条等值线)`
          : `Global E < E_th (0 contours)`;
    } else {
      el("kpiRawVal").textContent = `${rawItem.metrics.epe_rms_nm.toFixed(2)} nm`;
      el("kpiRawSub").textContent =
        state.lang === "zh"
          ? `角部 ${rawItem.metrics.corner_epe_nm.toFixed(2)} · Max ${rawItem.metrics.max_epe_nm.toFixed(2)} nm`
          : `Cnr ${rawItem.metrics.corner_epe_nm.toFixed(2)} · Max ${rawItem.metrics.max_epe_nm.toFixed(2)} nm`;
    }

    const absDeltaVsRaw = best.metrics.epe_rms_nm - rawItem.metrics.epe_rms_nm;
    const gainPct = rawItem.metrics.epe_rms_nm > 1e-6
      ? ((rawItem.metrics.epe_rms_nm - best.metrics.epe_rms_nm) / rawItem.metrics.epe_rms_nm) * 100
      : 0;
    const absSign = absDeltaVsRaw > 0 ? "+" : "";
    const pctStr = gainPct >= 0 ? `-${gainPct.toFixed(1)}%` : `+${Math.abs(gainPct).toFixed(1)}%`;

    // Show BOTH absolute ΔEPE (nm) and relative % (especially highlighted when 3D Mack is active)
    el("kpiGainVal").textContent = `${absSign}${absDeltaVsRaw.toFixed(2)}nm (${pctStr})`;
    el("kpiGainSub").textContent = sim.use3d
      ? (state.lang === "zh"
          ? `Mack 3D H=${sim.thickNm}nm (2D为 ${best.metrics2d.epe_rms_nm.toFixed(2)}nm)`
          : `Mack 3D H=${sim.thickNm}nm (2D: ${best.metrics2d.epe_rms_nm.toFixed(2)}nm)`)
      : `NILS ${best.metrics.edge_nils.toFixed(2)} vs ${rawItem.metrics.edge_nils.toFixed(2)}`;

    el("kpiTimeVal").textContent = `${sim.totalMs.toFixed(0)} ms`;
    el("kpiTimeSub").textContent = `${sim.geometrySlug}__<solver>.gds`;

    const hmBox = el("heatmapCards");
    hmBox.style.setProperty("--hm-cols", String(Math.max(1, sim.results.length)));
    hmBox.innerHTML = "";
    for (const item of sim.results) {
      const rk = rankOrder.get(item.def.id) || 1;
      const card = document.createElement("div");
      card.className = `hm-card${rk === 1 ? " best-rank" : ""}`;
      const shortName = state.lang === "zh" ? item.def.shortZh : item.def.shortEn;
      const footHref = item.def.repoUrl || item.def.citeUrl;
      const footText = item.def.repoSlug ? item.def.repoSlug.split("/")[1] : item.def.citeLabel;
      const ds = item.doseStats;

      let clipTag = "";
      if (item.metrics.uncleared) {
        clipTag = `<span class="fail-mini">${state.lang === "zh" ? "未清胶" : "UNCLEARED"}</span>`;
      } else if (ds.satClipPct > 0 || ds.negClipPct > 0) {
        const tagParts = [];
        if (ds.satClipPct > 0) tagParts.push(`饱和${ds.satClipPct.toFixed(0)}%`);
        if (ds.negClipPct > 0) tagParts.push(`负截${ds.negClipPct.toFixed(0)}%`);
        clipTag = `<span class="warn-mini" title="raw=[${ds.rawMin}, ${ds.rawMax}]">${tagParts.join("/")}</span>`;
      }

      card.innerHTML = `
        <div class="hm-head">
          <div class="hm-title-wrap">
            <span class="solver-swatch" style="background:${item.def.color}"></span>
            <span class="hm-title" title="${state.lang === "zh" ? item.def.descZh : item.def.descEn}">${shortName}</span>
          </div>
          <span class="tier-badge tier-${item.def.tier}">#${rk}</span>
        </div>
        <div class="hm-dose-strip mono">
          <span title="Active written dose [min, max]">D:[${ds.minActiveDose.toFixed(2)}, ${ds.maxActiveDose.toFixed(2)}]×</span>
          ${clipTag}
        </div>
        <div class="hm-canvas-wrap">
          <canvas class="hm-canvas" width="232" height="232" data-sid="${item.def.id}"></canvas>
        </div>
        <div class="hm-foot">
          <span>EPE <strong>${item.metrics.uncleared ? (state.lang === "zh" ? "未清胶" : "N/C") : item.metrics.epe_rms_nm.toFixed(2)}</strong></span>
          <span title="${item.rawShapes} -> ${item.coalescedCount}"><strong>${item.coalescedCount}</strong>块</span>
          <a class="hm-cite-link" href="${footHref}" target="_blank" rel="noopener noreferrer" title="${footHref}">${footText}↗</a>
        </div>
      `;
      const cv = card.querySelector("canvas");
      cv.addEventListener("click", (ev) => {
        const rect = cv.getBoundingClientRect();
        const uy = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
        const vb = sim.viewBounds || { y0: sim.yAxis[0], y1: sim.yAxis[sim.ny - 1] };
        state.cutY = vb.y1 - uy * (vb.y1 - vb.y0);
        el("cutYSlider").value = String(state.cutY);
        redrawHeatmapsAndCutline();
      });
      cv.addEventListener("mousemove", (ev) => {
        const rect = cv.getBoundingClientRect();
        const ux = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
        const uy = Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(1, rect.height)));
        const vb = sim.viewBounds || { x0: sim.xAxis[0], x1: sim.xAxis[sim.nx - 1], y0: sim.yAxis[0], y1: sim.yAxis[sim.ny - 1] };
        const xNm = vb.x0 + ux * (vb.x1 - vb.x0);
        const yNm = vb.y1 - uy * (vb.y1 - vb.y0);
        const ix = Math.max(0, Math.min(sim.nx - 1, Math.round((xNm - sim.xAxis[0]) / sim.dxNm)));
        const iy = Math.max(0, Math.min(sim.ny - 1, Math.round((yNm - sim.yAxis[0]) / sim.dxNm)));
        const idx = iy * sim.nx + ix;
        el("hoverProbeReadout").textContent =
          `(${Math.round(xNm)}, ${Math.round(yNm)})nm · ${shortName}: D=${item.dose[idx].toFixed(2)}× · E=${item.energy[idx].toFixed(3)}`;
      });
      hmBox.appendChild(card);
    }

    requestAnimationFrame(() => redrawHeatmapsAndCutline());

    const oracleDesc = sim.use3d
      ? `Mack '87 3D (H=${sim.thickNm}nm, γ=${sim.hyper.mackOpts.gamma})`
      : `同算子 2D-FFT + erf (E_th=${sim.eTh.toFixed(2)})`;
    el("oracleFootNote").textContent = `${sim.title} · ${oracleDesc}`;
    el("oracleFootNote").title = `${sim.title} · ${oracleDesc}`;

    const refEpe = rawItem.metrics.epe_rms_nm;
    const tbody = el("rankTableBody");
    tbody.innerHTML = "";
    ranked.forEach((item, i) => {
      const tr = document.createElement("tr");
      if (i === 0) tr.className = "row-best";
      let vsHtml = "--";
      if (item.metrics.uncleared) {
        vsHtml = `<span class="gain-neg">${state.lang === "zh" ? "未清胶" : "UNCLEARED"}</span>`;
      } else if (refEpe > 1e-6) {
        const pct = ((refEpe - item.metrics.epe_rms_nm) / refEpe) * 100;
        if (Math.abs(pct) < 0.05) vsHtml = state.lang === "zh" ? "基准" : "Ref";
        else if (pct > 0) vsHtml = `<span class="gain-pos">-${pct.toFixed(1)}%</span>`;
        else vsHtml = `<span class="gain-neg">+${Math.abs(pct).toFixed(1)}%</span>`;
      }
      const nameLbl = state.lang === "zh" ? item.def.shortZh : item.def.shortEn;
      const srcBadges = [];
      if (item.def.repoSlug) {
        srcBadges.push(
          `<a class="src-badge repo-link" href="${item.def.repoUrl}" target="_blank" rel="noopener noreferrer" title="GitHub: ${item.def.repoSlug}">${item.def.repoSlug}↗</a>`
        );
      }
      if (item.def.citeUrl && item.def.citeUrl !== item.def.repoUrl) {
        srcBadges.push(
          `<a class="src-badge" href="${item.def.citeUrl}" target="_blank" rel="noopener noreferrer" title="${item.def.citeUrl}">${item.def.citeLabel}↗</a>`
        );
      }
      if (item.def.repoBadgeLabel && item.def.repoUrl) {
        srcBadges.push(
          `<a class="src-badge" href="${item.def.repoUrl}" target="_blank" rel="noopener noreferrer">${item.def.repoBadgeLabel}↗</a>`
        );
      }

      const ds = item.doseStats;
      const exportStem = `${sim.geometrySlug}__${item.def.exportSlug}`;
      const rmsCell = item.metrics.uncleared
        ? `<span class="gain-neg">${state.lang === "zh" ? "未清胶" : "UNCLEARED"}</span>`
        : `<strong>${item.metrics.epe_rms_nm.toFixed(3)}</strong>`;
      const maxCell = item.metrics.uncleared
        ? `<span class="gain-neg">${state.lang === "zh" ? "未清胶" : "UNCLEARED"}</span>`
        : item.metrics.max_epe_nm.toFixed(2);

      tr.innerHTML = `
        <td class="mono"><strong>#${i + 1}</strong></td>
        <td title="${state.lang === "zh" ? item.def.descZh : item.def.descEn}">
          <span class="solver-cell"><span class="solver-swatch" style="background:${item.def.color}"></span><strong>${nameLbl}</strong></span>
        </td>
        <td><span class="src-links-cell">${srcBadges.join("")}</span></td>
        <td class="mono">${rmsCell}</td>
        <td class="mono">${maxCell}</td>
        <td class="mono">${vsHtml}</td>
        <td class="mono">${item.metrics.uncleared ? "--" : item.metrics.corner_epe_nm.toFixed(2)}</td>
        <td class="mono">${item.metrics.edge_nils.toFixed(2)}</td>
        <td class="mono">[${ds.minActiveDose.toFixed(2)}, ${ds.maxActiveDose.toFixed(2)}]×</td>
        <td class="mono" title="Raw ${item.rawShapes} -> Coalesced ${item.coalescedCount}">${item.rawShapes}→<strong>${item.coalescedCount}</strong></td>
        <td><button type="button" class="mini-dl-btn" data-dl="${item.def.id}" title="${exportStem}.gds + .dose_table.{json,csv}">.gds</button></td>
      `;
      tr.querySelector("[data-dl]").addEventListener("click", () => downloadClientGds(item, sim));
      tbody.appendChild(tr);
    });
  }

  function renderProvenanceModal() {
    const body = el("provBody");
    const isZh = state.lang === "zh";
    document.querySelectorAll(".prov-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.provtab === state.provTab);
    });

    if (state.provTab === "audit") {
      const rowsHtml = OSS_AUDIT_ROWS.map((r) => `
        <tr>
          <td>
            <a class="src-badge repo-link" href="${r.url}" target="_blank" rel="noopener noreferrer">${r.repo} ↗</a>
            <div style="margin-top:4px;font-size:10.6px;color:var(--muted)">${isZh ? r.orgZh : r.orgEn}</div>
            <div class="mono" style="margin-top:3px;font-size:10px;color:var(--amber)">${r.license}</div>
          </td>
          <td>${isZh ? r.upstreamZh : r.upstreamEn}</td>
          <td><span class="status-pill ${r.statusClass}">${isZh ? r.statusZh : r.statusEn}</span></td>
          <td>${isZh ? r.diffZh : r.diffEn}</td>
        </tr>
      `).join("");
      body.innerHTML = `
        <table class="audit-table">
          <thead>
            <tr>
              <th style="width:21%">${isZh ? "开源仓库与许可证" : "Repository & License"}</th>
              <th style="width:31%">${isZh ? "上游源码真实算法与文件审计" : "Upstream Source Implementation"}</th>
              <th style="width:16%">${isZh ? "沿用状态" : "Fidelity Status"}</th>
              <th style="width:32%">${isZh ? "本工作台实现对齐与改进说明" : "Clean-Room Alignment & Notes"}</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      `;
    } else if (state.provTab === "metrics") {
      const convRowsHtml = GRID_CONVERGENCE_ROWS.map((r) => `
        <tr>
          <td>${r.caseId}</td>
          <td><strong>${r.solver}</strong></td>
          <td class="mono">${r.e5.toFixed(4)} nm</td>
          <td class="mono">${r.e25.toFixed(4)} nm</td>
          <td class="mono"><strong>${r.diff.toFixed(4)} nm</strong></td>
        </tr>
      `).join("");

      body.innerHTML = `
        <div class="ref-list">
          <div class="ref-item">
            <strong>${isZh ? "1. 同算子评估口径声明（Same-Operator Evaluation Disclaimer）" : "1. Same-Operator Evaluation Disclaimer"}</strong>
            <p style="margin:5px 0 0;color:var(--amber);font-weight:700">「同算子评估：同一 PSF/网格/阈值生成并评分，为同模型自洽残差，非预测精度」</p>
            <p style="margin:4px 0 0;color:var(--muted)">${
              isZh
                ? "当未开启 3D Mack 时，正向评分与反演求解共享同一双高斯 PSF K(r)、同一像素间距 dx 与同一清胶标量阈值 E_th，反映的是各算法在给定线性卷积算子下的数学自洽反演残差；开启 Mack (1987) 五层厚胶三维显影后可观测异算子底部轮廓偏移。"
                : "When 3D Mack is off, forward scoring shares the same double-Gaussian PSF, grid pitch dx, and scalar threshold E_th as the solver — measuring iso-model self-consistent inversion residual rather than physical wafer predictive accuracy."
            }</p>
          </div>
          <div class="ref-item">
            <strong>${isZh ? "2. EPE 采样点、边段权重、角部计入方式与 NILS 严格定义（与 evaluation/metrics.py 1:1 对齐）" : "2. Exact EPE Sampling, Weights, Corner Rule & NILS Definitions (1:1 with evaluation/metrics.py)"}</strong>
            <ul style="margin:5px 0 0;padding-left:18px;color:var(--muted)">
              <li><strong>${isZh ? "目标与显影采样点" : "Sampling Points"}</strong>：${
                isZh
                  ? "目标点集 P = {p_i} (i=1..N_t) 取自二值掩膜 M 在全部相邻异值像素间的精确半像素曼哈顿边界面中点；显影等值点集 Q = {q_j} (j=1..N_p) 取自沉积能量场 E(x,y) == E_th 在全部网格边上的亚像素线性插值交点。采用无搜索窗截断的二维空间哈希精确欧氏最近邻查询（彻底消除旧版 1D 扫描窗 1.2·CD 导致的 60/100/120 nm 人工截断上限；当全局 E < E_th 无显影轮廓时显式标记「未清胶」）。"
                  : "Target samples P = {p_i} sit at exact half-pixel Manhattan interfaces of binary mask M; printed samples Q = {q_j} are sub-pixel linear crossings of E(x,y) == E_th, queried via uncapped 2D spatial-hash Euclidean nearest neighbors (zero 60/100/120 nm cap; explicit UNCLEARED flag when N_p == 0)."
              }</li>
              <li><strong>${isZh ? "边段权重与双向聚合" : "Edge-Segment Weights & Bidirectional RMS"}</strong>：${
                isZh
                  ? "每条网格边物理长度恒为 dx_nm，故对双向最近邻向量 [d(p_i, Q), d(q_j, P)] 按等权 w = 1（即按弧长 dx 等权）计算 EPE_RMS = sqrt( (Σ d_t2p² + Σ d_p2t²) / (N_t + N_p) ) 与 Max EPE，同时惩罚边缘偏移与孤立过曝卫星斑。"
                  : "Every grid interface has length dx_nm, so uniform sample weight w = 1 yields exact arc-length weighting over bidirectional distances [d(p_i, Q), d(q_j, P)]."
              }</li>
              <li><strong>${isZh ? "角部 EPE 计入方式" : "Corner Inclusion Rule"}</strong>：${
                isZh
                  ? "提取 2×2 对偶像素块活性和为 1（凸角）、3（凹角）或对角 2（鞍点）的全部二维曼哈顿顶点 V；凡满足 min_{v∈V} ||p_i - v||₂ ≤ 3.0 · dx_nm 的目标边界点计入 Corner EPE_RMS。"
                  : "2D Manhattan vertices V are 2×2 dual-grid corners with active sum 1, 3, or diagonal-2; target samples within Euclidean distance <= 3.0 · dx_nm of V form Corner EPE_RMS."
              }</li>
              <li><strong>${isZh ? "归一化图像对数斜率 NILS" : "Normalized Image Log-Slope (NILS)"}</strong>：${
                isZh
                  ? "在目标边界内外各 1 像素（宽 2·dx）边界带 B₁ = (M \\ erode(M,1)) ∪ (dilate(M,1) \\ M) 上按二维中心差分梯度模计算：NILS = CD_nominal · mean_{B₁}( ||∇E||₂ ) / E_th。"
                  : "Evaluated on the 2-pixel boundary band B_1 = (M \\ erode(M,1)) U (dilate(M,1) \\ M) via 2D central differences: NILS = CD_nominal · mean_{B_1}( ||grad E||_2 ) / E_th."
              }</li>
            </ul>
          </div>
          <div class="ref-item">
            <strong>${isZh ? "3. 空间网格收敛性核查（5.0 nm vs 2.5 nm 同算例 EPE 离散误差量级）" : "3. Spatial Grid Convergence Check (5.0 nm vs 2.5 nm Discretization Uncertainty)"}</strong>
            <p style="margin:4px 0 6px;color:var(--muted)">${
              isZh
                ? "由 evaluation/benchmark.py::run_grid_convergence_check() 实测 G1–G9 多级剂量求解器：5.0 nm 相对 2.5 nm 加密网格的 |ΔEPE_RMS| 中位数为 0.0694 nm、均值 0.0959 nm、P90 为 0.1829 nm（宏补偿求解器最大 0.1877 nm，无宏补偿周期反卷积过曝桥接最大 0.6548 nm）；因此一切亚纳米同算子残差均应附带 ±0.07 nm（中位）/ ±0.18 nm（P90）的网格离散不确定度（注：*纯二值 PESA 受整数像素边界限制，离散误差约 0.5·dx）。"
                : "Measured across G1–G9 multi-level solvers via run_grid_convergence_check(): |ΔEPE_RMS| between 5.0 nm and 2.5 nm has median 0.0694 nm, mean 0.0959 nm, P90 0.1829 nm (macro-compensated max 0.1877 nm; uncompensated periodic bridging max 0.6548 nm). Sub-nanometer iso-operator residuals carry ±0.07 nm (median) / ±0.18 nm (P90) grid discretization uncertainty."
            }</p>
            <table class="audit-table" style="margin-bottom:0">
              <thead>
                <tr>
                  <th>${isZh ? "标准算例" : "Benchmark Case"}</th>
                  <th>${isZh ? "求解器" : "Solver"}</th>
                  <th>EPE @ 5.0 nm</th>
                  <th>EPE @ 2.5 nm</th>
                  <th>|ΔEPE|</th>
                </tr>
              </thead>
              <tbody>${convRowsHtml}</tbody>
            </table>
          </div>
          <div class="ref-item">
            <strong>${isZh ? "4. GDSII 二进制流与配套剂量表（Dose Table）标准交付格式" : "4. Binary GDSII Stream & Companion Dose-Table Delivery Specification"}</strong>
            <ul style="margin:5px 0 0;padding-left:18px;color:var(--muted)">
              <li><strong>${isZh ? "动态命名规则" : "Dynamic Filenames"}</strong>：<code>&lt;geometry_slug&gt;__&lt;solver_slug&gt;.gds</code>、<code>.dose_table.json</code>、<code>.dose_table.csv</code>（例如 <code>g5_l_corner_100nm__proxecco_wiener_open.gds</code>，无写死文件名）。</li>
              <li><strong>${isZh ? "图层、DBU 与剂量编码" : "Layer, DBU & Dose-Datatype"}</strong>：<code>CELL = PEC_TOP</code>，<code>LAYER = 1</code>，<code>UNITS = (1e-3 user_unit/DBU, 1e-9 m/DBU)</code> 即 <strong>User Unit = 1 µm，DBU = 1 nm</strong>；64 级线性 DAC 剂量映射至 <code>GDSII DATATYPE 0..63</code>，经不动点横纵交替无损合并（同输入严格位级确定性同输出）。</li>
              <li><strong>${isZh ? "剂量表双格式交付" : "Dual Dose-Table Formats"}</strong>：同时生成含完整网格/合并元数据的 JSON 与机台数据准备软件直读双列 CSV：</li>
            </ul>
            <div class="code-block">datatype,relative_dose_multiplier
0,0.039063
24,0.992063
63,2.500000</div>
          </div>
        </div>
      `;
    } else if (state.provTab === "papers") {
      const itemsHtml = ACADEMIC_REFS.map((r, idx) => `
        <div class="ref-item">
          <div>
            <strong>[${idx + 1}]</strong> ${r.cite}
            <a class="src-badge" href="${DOI_BASE + r.doi}" target="_blank" rel="noopener noreferrer">DOI: ${r.doi} ↗</a>
          </div>
          <div style="margin-top:3px;font-size:11px;color:var(--muted)">${isZh ? r.roleZh : r.roleEn}</div>
        </div>
      `).join("");
      body.innerHTML = `
        <div class="bib-bar">
          <span style="color:var(--muted)">${isZh ? "全部 10 篇基础物理与 PEC 算法文献均已核验原始期刊卷期页码与 DOI：" : "All 10 foundational EBL physics & PEC papers verified with volume, pages, and DOI:"}</span>
          <button type="button" id="copyAllBibBtn" class="nav-btn accent-btn">${isZh ? "复制全部 BibTeX (.bib)" : "Copy All BibTeX (.bib)"}</button>
        </div>
        <div class="ref-list">${itemsHtml}</div>
      `;
      el("copyAllBibBtn").addEventListener("click", () => {
        const allBib = ACADEMIC_REFS.map((r) => r.bib).join("\n\n");
        if (navigator.clipboard) navigator.clipboard.writeText(allBib).catch(() => {});
        toast(isZh ? "已复制 10 篇文献完整 BibTeX ✓" : "Copied all 10 BibTeX entries ✓");
      });
    } else {
      body.innerHTML = isZh
        ? `
          <div class="ref-list">
            <div class="ref-item">
              <strong>1. 为什么必须采用 Clean-Room 数学方程复现而非直接拷贝开源代码？</strong>
              <p style="margin:5px 0 0;color:var(--muted)">经逐仓库核查许可证：<code>looninho/pecebl</code> 与 <code>sdickreuter/EvoDose</code> 均为强传染性 <strong>GPL-3.0</strong>；<code>nicholgroup/urpec</code> <strong>未声明开源许可证（默认保留全部版权）</strong>；<code>LiuGroupHNU/PEC3.0</code> 仅提供编译后二进制可执行文件（未开源算法代码）。若拷贝上述任意代码片段，将导致本仓库无法以宽松的 <strong>MIT License</strong> 开源分发。</p>
            </div>
            <div class="ref-item">
              <strong>2. 零拷贝洁净室（Clean-Room）与外部规则注入审计边界</strong>
              <p style="margin:5px 0 0;color:var(--muted)"><code>EBL-Sim</code> 全部前端与 Python 模块均严格依据公开发表的数学方程独立编写，<strong>0 行代码</strong>引自 GPL 或无许可证仓库；合规审计脚本 <code>scripts/audit_oss_compliance.py</code> 采用外部环境变量/规则文件注入（不在开源仓存储任何闭源模块清单，无注入时显式 fail-closed 报错退出）。</p>
            </div>
          </div>
        `
        : `
          <div class="ref-list">
            <div class="ref-item">
              <strong>1. Why Clean-Room Equation Reproduction Instead of Direct Code Reuse?</strong>
              <p style="margin:5px 0 0;color:var(--muted)">Upstream license audit confirms that <code>looninho/pecebl</code> and <code>sdickreuter/EvoDose</code> are copyleft <strong>GPL-3.0</strong>, <code>nicholgroup/urpec</code> carries <strong>no license (all rights reserved)</strong>, and <code>LiuGroupHNU/PEC3.0</code> distributes only a compiled Linux binary without C++ source. Copying any code from those repositories would be incompatible with permissive <strong>MIT</strong> distribution.</p>
            </div>
            <div class="ref-item">
              <strong>2. Zero-Copy Clean-Room & Externalized Fail-Closed Compliance Gate</strong>
              <p style="margin:5px 0 0;color:var(--muted)">Every solver in <code>EBL-Sim</code> is independently implemented from published mathematical equations with <strong>zero lines copied</strong> from GPL or unlicensed codebases, and <code>scripts/audit_oss_compliance.py</code> enforces external ruleset injection (failing closed with exit code 2 if unconfigured) so zero proprietary tokens reside in the public repository.</p>
            </div>
          </div>
        `;
    }
  }

  function downloadBlob(bytesOrText, filename, mime) {
    const blob = new Blob([bytesOrText], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function downloadClientGds(item, sim) {
    const { gdsBytes, doseTable, gdsSpec } = G.exportCoalescedGdsBinary(
      item.coalRects, sim.ny, sim.nx, sim.dxNm, 1, "PEC_TOP", sim.originNm || [0, 0]
    );
    const stem = `${sim.geometrySlug}__${item.def.exportSlug}`;
    downloadBlob(gdsBytes, `${stem}.gds`, "application/octet-stream");

    const rawCount = item.rawShapes;
    const mergedCount = item.coalescedCount;
    const reductionPct = rawCount > 0 ? Number(((100.0 * (rawCount - mergedCount)) / rawCount).toFixed(2)) : 0.0;
    const meta = {
      schema_version: "ebl_sim.dose_table.v1",
      generator: "EBL-Sim Clean-Room Browser Workbench v0.5.3 (MIT)",
      evaluation_scope: "same_operator_iso_model_residual",
      gds_file: `${stem}.gds`,
      dose_table_csv_file: `${stem}.dose_table.csv`,
      geometry_slug: sim.geometrySlug,
      layout_title: sim.title,
      solver_id: item.def.id,
      solver_export_slug: item.def.exportSlug,
      provenance_citation: item.def.citeLabel,
      provenance_url: item.def.repoUrl || item.def.citeUrl,
      layer: gdsSpec.layer,
      cell_name: gdsSpec.cell_name,
      unit: 1e-6,
      precision: 1e-10,
      user_unit_um: gdsSpec.user_unit_um,
      dbu_nm: gdsSpec.dbu_nm,
      dac_levels: sim.hyper.doseLevels,
      dose_bounds_multiplier: [Number(item.doseStats.loActive.toFixed(6)), Number(sim.hyper.doseMax.toFixed(6))],
      grid_shape: [sim.ny, sim.nx],
      dx_nm: sim.dxNm,
      epe_rms_nm: Number(item.metrics.epe_rms_nm.toFixed(4)),
      epe_max_nm: Number(item.metrics.max_epe_nm.toFixed(4)),
      uncleared: Boolean(item.metrics.uncleared),
      raw_patch_count: rawCount,
      merged_patch_count: mergedCount,
      reduction_pct: reductionPct,
      dose_table: doseTable,
    };
    const csvText = G.formatDoseTableCsv(doseTable);
    setTimeout(() => {
      downloadBlob(JSON.stringify(meta, null, 2) + "\n", `${stem}.dose_table.json`, "application/json");
    }, 150);
    setTimeout(() => {
      downloadBlob(csvText, `${stem}.dose_table.csv`, "text/csv;charset=utf-8");
    }, 310);
    toast(
      state.lang === "zh"
        ? `已导出 ${stem}.gds + .dose_table.{json,csv}`
        : `Exported ${stem}.gds + .dose_table.{json,csv}`
    );
  }

  function resetHyperDefaults() {
    el("doseMinIn").value = "0.0391";
    el("doseMaxIn").value = "2.50";
    el("doseLevelsIn").value = "64";
    el("wienerEpsIn").value = "0.025";
    el("urpecItersIn").value = "6";
    el("urpecGainIn").value = "1.20";
    el("urpecLvlsIn").value = "15";
    el("parikhEdgeIn").value = "10";
    el("parikhBlockIn").value = "40";
    el("parikhItersIn").value = "10";
    el("pesaItersIn").value = "20";
    el("mackGammaIn").value = "7.5";
    el("mackRmaxIn").value = "25.0";
    el("mackRminIn").value = "0.03";
    runSimulation();
  }

  function syncZoomBtnText() {
    const btn = el("zoomRoiBtn");
    if (!btn) return;
    btn.classList.toggle("active-chip", state.zoomRoi);
    if (state.lang === "zh") {
      btn.textContent = state.zoomRoi ? "🔍 聚焦 ROI" : "⛶ 全域视野";
    } else {
      btn.textContent = state.zoomRoi ? "🔍 Zoom ROI" : "⛶ Full FOV";
    }
  }

  function applyLang() {
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    el("langToggleBtn").textContent = state.lang === "zh" ? "EN" : "中文";
    document.querySelectorAll("[data-zh][data-en]").forEach((node) => {
      node.textContent = node.dataset[state.lang];
    });
    syncZoomBtnText();
    const pSel = el("presetSelect");
    pSel.innerHTML = Object.keys(B.cases)
      .map((k) => {
        const c = B.cases[k];
        const lbl = state.lang === "zh" ? c.label_zh : c.label_en;
        return `<option value="${k}" ${k === state.presetId ? "selected" : ""}>${lbl}</option>`;
      })
      .join("");
    renderPresetInfo();
    renderSolverList();
    if (el("provenanceDialog").open) renderProvenanceModal();
    runSimulation();
  }

  function encodeUrlRecipe() {
    const recipe = {
      m: state.mode,
      p: state.presetId,
      e: Number(el("ethSlider").value),
      d3: el("mack3dToggle").checked ? 1 : 0,
      th: Number(el("thickSlider").value),
      mm: state.mapMode,
      dmax: Number(el("doseMaxIn").value),
      dlvl: Number(el("doseLevelsIn").value),
      eps: Number(el("wienerEpsIn").value),
    };
    if (state.mode === "custom") {
      recipe.r = state.customRects;
      recipe.fov = Number(el("customFov").value);
      recipe.dx = Number(el("customDx").value);
    }
    const b64 = btoa(unescape(encodeURIComponent(JSON.stringify(recipe))));
    window.history.replaceState(null, "", `#recipe=${b64}`);
    if (navigator.clipboard) navigator.clipboard.writeText(window.location.href).catch(() => {});
    toast(state.lang === "zh" ? "已复制当前配方链接 ✓" : "Recipe URL copied ✓");
  }

  function loadUrlRecipe() {
    const hash = window.location.hash || "";
    if (!hash.startsWith("#recipe=")) return;
    try {
      const r = JSON.parse(decodeURIComponent(escape(atob(hash.slice(8)))));
      if (r.p && B.cases[r.p]) state.presetId = r.p;
      if (typeof r.e === "number") {
        el("ethSlider").value = String(r.e);
        el("ethValLabel").textContent = r.e.toFixed(2);
      }
      if (r.d3) {
        el("mack3dToggle").checked = true;
        el("mackParamsPanel").classList.remove("hidden");
      }
      if (typeof r.th === "number") {
        el("thickSlider").value = String(r.th);
        el("thickValLabel").textContent = `${r.th}nm`;
      }
      if (typeof r.dmax === "number") el("doseMaxIn").value = String(r.dmax);
      if (typeof r.dlvl === "number") el("doseLevelsIn").value = String(r.dlvl);
      if (typeof r.eps === "number") el("wienerEpsIn").value = String(r.eps);
      if (r.mm && ["dose", "energy", "xor"].includes(r.mm)) {
        state.mapMode = r.mm;
      }
      if (r.m === "custom" && Array.isArray(r.r)) {
        state.mode = "custom";
        state.customRects = r.r;
        if (r.fov) el("customFov").value = String(r.fov);
        if (r.dx) el("customDx").value = String(r.dx);
      }
    } catch (_e) {}
  }

  function init() {
    loadUrlRecipe();
    const switchMode = (m) => {
      state.mode = m;
      document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
      document.querySelectorAll(".mode-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${m}`));
      if (m === "preset" && el("psfRegimeSelect").value !== "custom") {
        el("psfRegimeSelect").value = "case";
      } else if (m !== "preset" && el("psfRegimeSelect").value === "case") {
        el("psfRegimeSelect").value = "30kV";
      }
      el("psfCustomInputs").classList.toggle("hidden", el("psfRegimeSelect").value !== "custom");
      if (m === "custom") drawCustomCanvas();
      if (m !== "gds" || state.gdsParsed) runSimulation();
    };

    document.querySelectorAll(".mode-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchMode(btn.dataset.mode));
    });
    el("presetSelect").addEventListener("change", (ev) => {
      state.presetId = ev.target.value; state.cutY = 0; renderPresetInfo(); runSimulation();
    });
    document.querySelectorAll("[data-quick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.presetId = btn.dataset.quick;
        el("presetSelect").value = state.presetId;
        state.cutY = 0; renderPresetInfo(); runSimulation();
      });
    });

    document.querySelectorAll("[data-mapmode]").forEach((btn) => {
      btn.classList.toggle("active-chip", btn.dataset.mapmode === state.mapMode);
      btn.addEventListener("click", () => {
        state.mapMode = btn.dataset.mapmode;
        document.querySelectorAll("[data-mapmode]").forEach((b) =>
          b.classList.toggle("active-chip", b.dataset.mapmode === state.mapMode)
        );
        redrawHeatmapsAndCutline();
      });
    });

    el("zoomRoiBtn").addEventListener("click", () => {
      state.zoomRoi = !state.zoomRoi;
      syncZoomBtnText();
      redrawHeatmapsAndCutline();
    });

    const openProv = (tab) => {
      if (tab) state.provTab = tab;
      renderProvenanceModal();
      el("provenanceDialog").showModal();
    };
    el("openProvenanceBtn").addEventListener("click", () => openProv("audit"));
    el("openMetricsSpecBtn").addEventListener("click", () => openProv("metrics"));
    el("bannerSpecLink").addEventListener("click", () => openProv("metrics"));
    el("railAuditLink").addEventListener("click", () => openProv("audit"));
    el("closeProvenanceBtn").addEventListener("click", () => el("provenanceDialog").close());
    el("provenanceDialog").addEventListener("click", (ev) => {
      if (ev.target === el("provenanceDialog")) el("provenanceDialog").close();
    });
    document.querySelectorAll(".prov-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.provTab = btn.dataset.provtab;
        renderProvenanceModal();
      });
    });

    const dcv = el("drawCanvas");
    const toNm = (ev) => {
      const rect = dcv.getBoundingClientRect();
      const fov = Math.max(300, Number(el("customFov").value) || 1000);
      const dx = Math.max(2, Number(el("customDx").value) || 5);
      const ux = (ev.clientX - rect.left) / rect.width;
      const uy = (ev.clientY - rect.top) / rect.height;
      const snap = (v) => Math.round(v / dx) * dx;
      return [snap(-fov / 2 + ux * fov), snap(fov / 2 - uy * fov)];
    };
    dcv.addEventListener("mousedown", (ev) => { state.dragStart = toNm(ev); state.dragCur = state.dragStart; drawCustomCanvas(); });
    window.addEventListener("mousemove", (ev) => { if (!state.dragStart) return; state.dragCur = toNm(ev); drawCustomCanvas(); });
    window.addEventListener("mouseup", () => {
      if (!state.dragStart || !state.dragCur) return;
      const x0 = Math.min(state.dragStart[0], state.dragCur[0]);
      const x1 = Math.max(state.dragStart[0], state.dragCur[0]);
      const y0 = Math.min(state.dragStart[1], state.dragCur[1]);
      const y1 = Math.max(state.dragStart[1], state.dragCur[1]);
      const dx = Math.max(2, Number(el("customDx").value) || 5);
      state.dragStart = null; state.dragCur = null;
      if (x1 - x0 >= dx && y1 - y0 >= dx) {
        state.customRects.push([x0, y0, x1, y1]);
        syncCustomJson(); runSimulation();
      } else drawCustomCanvas();
    });

    el("tplLCorner").addEventListener("click", () => {
      state.customRects = [[-260, -340, -160, 120], [-260, 20, 280, 120]];
      el("customMacrosText").value = "[]"; syncCustomJson(); runSimulation();
    });
    el("tplDense3").addEventListener("click", () => {
      state.customRects = [[-200, -340, -120, 340], [-40, -340, 40, 340], [120, -340, 200, 340]];
      syncCustomJson(); runSimulation();
    });
    el("tplLineEnd").addEventListener("click", () => {
      state.customRects = [[-50, -380, 50, -30], [-50, 30, 50, 380]];
      syncCustomJson(); runSimulation();
    });
    el("tplAddMacro").addEventListener("click", () => {
      el("customMacrosText").value = "[[-36000,-3200,-32000,32000,0.95],[3200,36000,-32000,32000,0.95]]";
      el("psfRegimeSelect").value = "100kV"; runSimulation();
    });
    el("tplClear").addEventListener("click", () => { state.customRects = []; syncCustomJson(); });

    el("gdsFileInput").addEventListener("change", (ev) => {
      const f = ev.target.files && ev.target.files[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const lv = Number(el("gdsLayer").value);
          const parsed = G.parseGdsBuffer(reader.result, Number.isFinite(lv) ? lv : null);
          state.gdsParsed = { ...parsed, filename: f.name };
          const nPolys = Array.isArray(parsed.polygonsNm) ? parsed.polygonsNm.length : parsed.rectsNm.length;
          el("gdsStatusBox").textContent = `${f.name}: ${nPolys} polygons (${parsed.spanXNm}×${parsed.spanYNm} nm, DBU=${parsed.dbuNm}nm)`;
          runSimulation();
        } catch (_e1) {
          try {
            const pAny = G.parseGdsBuffer(reader.result, null);
            state.gdsParsed = { ...pAny, filename: f.name };
            const nPolysAny = Array.isArray(pAny.polygonsNm) ? pAny.polygonsNm.length : pAny.rectsNm.length;
            el("gdsStatusBox").textContent = `${f.name} (all layers): ${nPolysAny} polygons (DBU=${pAny.dbuNm}nm)`;
            runSimulation();
          } catch (err) {
            el("gdsStatusBox").textContent = `GDS parse error: ${err.message}`;
          }
        }
      };
      reader.readAsArrayBuffer(f);
    });

    el("psfRegimeSelect").addEventListener("change", () => {
      el("psfCustomInputs").classList.toggle("hidden", el("psfRegimeSelect").value !== "custom");
      runSimulation();
    });

    [
      "alphaIn", "betaIn", "etaIn",
      "customFov", "customDx", "customCd", "gdsDx", "gdsLayer",
      "doseMinIn", "doseMaxIn", "doseLevelsIn",
      "wienerEpsIn", "urpecItersIn", "urpecGainIn", "urpecLvlsIn",
      "parikhEdgeIn", "parikhBlockIn", "parikhItersIn", "pesaItersIn",
      "mackGammaIn", "mackRmaxIn", "mackRminIn",
    ].forEach((id) => {
      el(id).addEventListener("change", () => runSimulation());
    });

    el("resetHyperBtn").addEventListener("click", resetHyperDefaults);

    el("ethSlider").addEventListener("input", () => {
      el("ethValLabel").textContent = Number(el("ethSlider").value).toFixed(2);
      runSimulation();
    });
    el("mack3dToggle").addEventListener("change", () => {
      el("mackParamsPanel").classList.toggle("hidden", !el("mack3dToggle").checked);
      runSimulation();
    });
    el("thickSlider").addEventListener("input", () => {
      el("thickValLabel").textContent = `${el("thickSlider").value}nm`;
      runSimulation();
    });

    el("cutYSlider").addEventListener("input", () => {
      state.cutY = Number(el("cutYSlider").value);
      redrawHeatmapsAndCutline();
    });
    el("profileFieldSelect").addEventListener("change", () => renderCutlineSvg());
    el("recomputeBtn").addEventListener("click", () => runSimulation());
    el("shareRecipeBtn").addEventListener("click", () => encodeUrlRecipe());

    el("themeToggleBtn").addEventListener("click", () => {
      state.theme = state.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = state.theme;
    });
    el("langToggleBtn").addEventListener("click", () => {
      state.lang = state.lang === "zh" ? "en" : "zh";
      applyLang();
    });

    let resizeTm = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTm);
      resizeTm = setTimeout(() => redrawHeatmapsAndCutline(), 70);
    });

    syncCustomJson();
    switchMode(state.mode);
    applyLang();
  }

  window.addEventListener("DOMContentLoaded", init);
})();
