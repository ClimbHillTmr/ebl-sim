"""Regression tests for EBL-Sim v0.5.3 physics, GDSII I/O, and browser JS engine fixes."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from scipy import integrate

from ebl_sim import (
    DoubleGaussian,
    FracturedRect,
    Grid,
    MackResist3DConfig,
    OpenConvolutionOperator,
    PhysicalProcessOracle,
    TabulatedRadialPSF,
    TripleGaussian,
    dose_pec,
    evaluate_contour_metrics,
    export_pec_gds,
    read_gds_target,
    reconstruct_dose_map,
    rectangle,
    solve_urpec_richardson,
    solve_yao_pesa_binary,
)


def test_triple_gaussian_integral_and_pixel_integrated_kernel() -> None:
    """Verify exact TripleGaussian 2D normalization and coarse-grid kernel conservation."""
    psf3 = TripleGaussian(alpha_nm=10.0, beta_nm=500.0, gamma_nm=120.0, eta=0.5, nu=0.3)
    integral, _ = integrate.quad(lambda r: 2.0 * np.pi * r * float(psf3.radial(r)), 0.0, np.inf, limit=200)
    assert integral == pytest.approx(1.0, rel=1e-4)

    # Pixel-integrated DoubleGaussian conserves total mass even when dx = 2 * alpha
    psf2 = DoubleGaussian(alpha_nm=10.0, beta_nm=200.0, eta=0.5)
    dx = 20.0  # 2 * alpha
    ker = psf2.kernel((161, 161), dx)
    assert float(ker.sum()) == pytest.approx(1.0, rel=1e-3)

    op = OpenConvolutionOperator((121, 121), psf2.radial, dx, pixel_integrate=True)
    impulse = np.zeros((121, 121), dtype=float)
    impulse[60, 60] = 1.0
    e_imp = op.forward(impulse)
    # Near-field integrated energy stays conservative instead of aliasing above 1.0
    assert 0.85 < float(e_imp.sum()) <= 1.0001
    assert float(e_imp[60, 60]) < 1.0

    # TabulatedRadialPSF includes inner disk [0, r[0]] in normalization
    r_tab = np.geomspace(5.0, 1000.0, 200)
    vals = psf2.radial(r_tab)
    tab = TabulatedRadialPSF(r_tab, vals, normalize=True)
    total_tab, _ = integrate.quad(
        lambda r: 2.0 * np.pi * r * float(tab.radial(r)), 0.0, 1000.0, points=[5.0], limit=200
    )
    assert total_tab == pytest.approx(1.0, rel=1e-2)


def test_gds_union_fill_zero_shift_and_additive_dose_map(tmp_path: Path) -> None:
    """Verify union fill preserves overlapping crosses with zero XOR holes and 0.1 nm DBU alignment."""
    gdstk = pytest.importorskip("gdstk")

    lib = gdstk.Library(unit=1e-6, precision=1e-10)
    top = lib.new_cell("CROSS_TOP")
    # Overlapping horizontal + vertical arms forming a cross (must NOT punch an XOR hole at center)
    top.add(gdstk.rectangle((-0.050, -0.010), (0.050, 0.010), layer=1, datatype=0))
    top.add(gdstk.rectangle((-0.010, -0.050), (0.010, 0.050), layer=1, datatype=0))
    in_path = tmp_path / "cross_overlap.gds"
    lib.write_gds(str(in_path))

    raster = read_gds_target(in_path, layer=1, dx_nm=5.0, margin_nm=50.0, fill_rule="union")
    cy, cx = raster.grid.shape[0] // 2, raster.grid.shape[1] // 2
    assert bool(raster.target[cy, cx]) is True

    # Even-span 50.0 nm square round-trips with 0.000 nm center shift at 0.1 nm DBU
    sq_lib = gdstk.Library(unit=1e-6, precision=1e-10)
    sq_cell = sq_lib.new_cell("SQ50")
    sq_cell.add(gdstk.rectangle((-0.025, -0.025), (0.025, 0.025), layer=1, datatype=0))
    sq_path = tmp_path / "sq50.gds"
    sq_lib.write_gds(str(sq_path))

    r_sq = read_gds_target(sq_path, layer=1, dx_nm=5.0, margin_nm=25.0)
    assert r_sq.grid.shape[0] % 2 == 0
    assert r_sq.grid.shape[1] % 2 == 0
    assert r_sq.origin_nm == pytest.approx((0.0, 0.0), abs=1e-6)

    patches = [FracturedRect(5, 15, 5, 15, 1.25)]
    out_gds = tmp_path / "sq50_export.gds"
    exp = export_pec_gds(patches, r_sq.grid, out_gds, layer=1, origin_nm=r_sq.origin_nm)
    assert exp.dbu_nm == pytest.approx(0.1)
    assert exp.gds_path.is_file()

    # Additive overlap reconstruction linearly sums distinct datatype doses
    ov_lib = gdstk.Library(unit=1e-6, precision=1e-10)
    ov_cell = ov_lib.new_cell("OV")
    ov_cell.add(gdstk.rectangle((-0.020, -0.020), (0.020, 0.020), layer=1, datatype=0))
    ov_cell.add(gdstk.rectangle((-0.010, -0.010), (0.010, 0.010), layer=1, datatype=1))
    ov_path = tmp_path / "overlap_dose.gds"
    ov_lib.write_gds(str(ov_path))

    ov_grid = Grid(shape=(20, 20), dx_nm=5.0)
    dose_map = reconstruct_dose_map(ov_path, {0: 1.0, 1: 0.5}, ov_grid, layer=1, accumulate_overlaps=True)
    assert float(dose_map[10, 10]) == pytest.approx(1.5)
    assert float(dose_map[6, 6]) == pytest.approx(1.0)


def test_exponential_dill_mack_and_thickness_sensitivity() -> None:
    """Verify bounded exponential Dill-Mack kinetics and genuine resist-thickness dependence."""
    cfg_thin = MackResist3DConfig(resist_thickness_nm=100.0, ref_thickness_nm=200.0)
    cfg_thick = MackResist3DConfig(resist_thickness_nm=400.0, ref_thickness_nm=200.0)
    oracle_thin = PhysicalProcessOracle(cfg_thin)
    oracle_thick = PhysicalProcessOracle(cfg_thick)

    energies = np.array([0.0, 0.2, 0.5, 1.0, 5.0, 100.0])
    f_sol = oracle_thin.mack_soluble_fraction(energies)
    assert np.all((f_sol >= 0.0) & (f_sol <= 1.0))
    assert float(f_sol[0]) == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(f_sol) >= 0.0)

    # Thick resist exhibits substantially broader depth-spread than thin resist
    assert cfg_thick.scaled_depth_spread_nm() > 5.0 * cfg_thin.scaled_depth_spread_nm()

    grid = Grid(shape=(81, 81), dx_nm=5.0)
    tgt = rectangle(grid, 80.0, 80.0)
    psf = DoubleGaussian(alpha_nm=10.0, beta_nm=500.0, eta=0.5)
    op = OpenConvolutionOperator(grid.shape, psf.radial, grid.dx_nm)
    open_e = op.forward(tgt)

    _, bot_thin = oracle_thin.effective_top_and_bottom_fields(open_e, grid.dx_nm)
    _, bot_thick = oracle_thick.effective_top_and_bottom_fields(open_e, grid.dx_nm)
    max_diff = float(np.max(np.abs(bot_thick - bot_thin)))
    assert max_diff > 0.02


def test_python_dac_clamps_and_topological_bridging() -> None:
    """Verify non-zero active DAC levels, clamped baseline doses, and topological bridge detection."""
    grid = Grid(shape=(40, 40), dx_nm=5.0)
    tgt = rectangle(grid, 50.0, 50.0)
    psf = DoubleGaussian(alpha_nm=10.0, beta_nm=500.0, eta=0.5)

    d_q = dose_pec(tgt, psf, grid.dx_nm, dose_min=0.0, dose_max=2.0, dose_levels=8)
    nz_levels = np.unique(d_q[tgt > 0.5])
    assert np.all(nz_levels > 0.0)

    r_urp = solve_urpec_richardson(tgt, psf, grid.dx_nm, dose_min=0.1, dose_max=0.8)
    assert float(r_urp.dose.max()) <= 0.8 + 1e-9

    r_pesa = solve_yao_pesa_binary(tgt, psf, grid.dx_nm, dose_min=0.1, dose_max=0.9)
    assert float(r_pesa.dose.max()) <= 0.9 + 1e-9

    # Two distinct bars separated by a 2-pixel gap bridged by elevated energy
    two_bars = np.zeros((30, 30), dtype=float)
    two_bars[8:22, 6:12] = 1.0
    two_bars[8:22, 14:20] = 1.0
    bridged_e = two_bars.copy()
    bridged_e[12:16, 12:14] = 1.0  # bridge across gap inside 2-px dilation zone
    cm = evaluate_contour_metrics(two_bars, bridged_e, dx_nm=5.0, threshold=0.5, nominal_cd_nm=30.0)
    assert cm.bridging_pixels >= 8


def test_browser_js_v053_gds_polygons_hierarchy_mack_and_urpec() -> None:
    """Verify Node JS engine: 6-vertex L-corner, PATH/SREF/AREF, 3D Dill-Mack thickness, extEnergy, 0.1nm DBU."""
    node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
    if not Path(node_bin).is_file():
        pytest.skip("Node.js runtime not available")

    repo = Path(__file__).resolve().parents[1]
    js_probe = r"""
const fs = require("fs");
const vm = require("vm");
const ctx = {
  window: {}, globalThis: {}, performance: { now: () => 0 },
  TextEncoder, Uint8Array, Float64Array, Int32Array, ArrayBuffer, DataView,
  Math, Number, Object, Map, Set, Array, console,
};
ctx.window = ctx;
ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["web/physics_pec_engine.js", "web/gds_codec.js"]) {
  vm.runInContext(fs.readFileSync(f, "utf8"), ctx);
}
const E = ctx.EblPhysicsEngine;
const G = ctx.EblGdsCodec;

// Helper to emit binary GDSII records
function writeReal8(val) {
  const b = new ArrayBuffer(8);
  const v = new DataView(b);
  if (val === 0) return new Uint8Array(b);
  let av = Math.abs(val), e = 0;
  while (av >= 1.0) { av /= 16.0; e++; }
  while (av < 1.0 / 16.0) { av *= 16.0; e--; }
  let m = Math.round(av * Math.pow(2, 56));
  if (m >= Math.pow(2, 56)) { m /= 16.0; e++; }
  v.setUint8(0, (val < 0 ? 0x80 : 0) | ((e + 64) & 0x7f));
  for (let k = 7; k >= 1; k--) { v.setUint8(k, m & 0xff); m = Math.floor(m / 256.0); }
  return new Uint8Array(b);
}
function rec(type, dtype, payload) {
  const pad = payload.length % 2;
  const buf = new ArrayBuffer(4 + payload.length + pad);
  const v = new DataView(buf);
  v.setUint16(0, 4 + payload.length + pad, false);
  v.setUint8(2, type);
  v.setUint8(3, dtype);
  new Uint8Array(buf, 4).set(payload);
  return new Uint8Array(buf);
}
const i16 = (a) => {
  const b = new ArrayBuffer(a.length * 2);
  const v = new DataView(b);
  a.forEach((x, i) => v.setInt16(i * 2, x, false));
  return new Uint8Array(b);
};
const i32 = (a) => {
  const b = new ArrayBuffer(a.length * 4);
  const v = new DataView(b);
  a.forEach((x, i) => v.setInt32(i * 4, x, false));
  return new Uint8Array(b);
};
const asc = (s) => new TextEncoder().encode(s);
function concat(chunks) {
  const n = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(n);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}
const units = concat([writeReal8(1e-4), writeReal8(1e-10)]); // 0.1 nm DBU
const dt = [2026, 1, 1, 0, 0, 0, 2026, 1, 1, 0, 0, 0];

// (a) 6-vertex L-corner polygon in binary GDS (in 0.1 nm DBU: 100 nm = 1000 DBU)
const lGds = concat([
  rec(0x00, 0x02, i16([600])),
  rec(0x01, 0x02, i16(dt)),
  rec(0x02, 0x06, asc("TEST")),
  rec(0x03, 0x05, units),
  rec(0x05, 0x02, i16(dt)),
  rec(0x06, 0x06, asc("TOP")),
  rec(0x08, 0x00, new Uint8Array(0)),
  rec(0x0d, 0x02, i16([1])),
  rec(0x0e, 0x02, i16([0])),
  rec(0x10, 0x03, i32([0, 0, 1000, 0, 1000, 500, 500, 500, 500, 1000, 0, 1000, 0, 0])),
  rec(0x11, 0x00, new Uint8Array(0)),
  rec(0x07, 0x00, new Uint8Array(0)),
  rec(0x04, 0x00, new Uint8Array(0)),
]);
const parsedL = G.parseGdsBuffer(lGds.buffer, 1);
if (parsedL.polygonsNm.length !== 1 || parsedL.polygonsNm[0].length !== 6) {
  throw new Error(`Expected 1 polygon with 6 vertices, got ${JSON.stringify(parsedL.polygonsNm)}`);
}
const maskL = E.rasterizePolygonsNm(parsedL.polygonsNm, 40, 40, 5.0);
// Empty top-right quadrant (+25 nm, +25 nm) -> row 25, col 25 (center at 19.5)
const qIdx = 25 * 40 + 25;
if (maskL[qIdx] !== 0.0) {
  throw new Error(`Expected empty L-corner quadrant to be 0.0, got ${maskL[qIdx]}`);
}
// Filled bottom-left corner (-25 nm, -25 nm) -> row 14, col 14
if (maskL[14 * 40 + 14] !== 1.0) {
  throw new Error(`Expected filled L-corner body to be 1.0, got ${maskL[14 * 40 + 14]}`);
}

// (b) PATH + SREF + AREF hierarchy resolution
const hierGds = concat([
  rec(0x00, 0x02, i16([600])),
  rec(0x01, 0x02, i16(dt)),
  rec(0x02, 0x06, asc("HIER")),
  rec(0x03, 0x05, units),
  // Subcell containing a horizontal PATH of width 20 nm (200 DBU)
  rec(0x05, 0x02, i16(dt)),
  rec(0x06, 0x06, asc("BAR")),
  rec(0x09, 0x00, new Uint8Array(0)),
  rec(0x0d, 0x02, i16([1])),
  rec(0x0f, 0x03, i32([200])),
  rec(0x10, 0x03, i32([0, 0, 400, 0])),
  rec(0x11, 0x00, new Uint8Array(0)),
  rec(0x07, 0x00, new Uint8Array(0)),
  // Top cell placing 1 SREF + 2x1 AREF = 3 resolved polygons
  rec(0x05, 0x02, i16(dt)),
  rec(0x06, 0x06, asc("MAIN")),
  rec(0x0a, 0x00, new Uint8Array(0)),
  rec(0x12, 0x06, asc("BAR")),
  rec(0x10, 0x03, i32([0, 0])),
  rec(0x11, 0x00, new Uint8Array(0)),
  rec(0x0b, 0x00, new Uint8Array(0)),
  rec(0x12, 0x06, asc("BAR")),
  rec(0x13, 0x02, i16([2, 1])),
  rec(0x10, 0x03, i32([0, 500, 1200, 500, 0, 1000])),
  rec(0x11, 0x00, new Uint8Array(0)),
  rec(0x07, 0x00, new Uint8Array(0)),
  rec(0x04, 0x00, new Uint8Array(0)),
]);
const parsedH = G.parseGdsBuffer(hierGds.buffer, 1);
if (parsedH.polygonsNm.length !== 3 || parsedH.topCellName !== "MAIN") {
  throw new Error(`Expected 3 polygons in MAIN, got ${parsedH.polygonsNm.length} in ${parsedH.topCellName}`);
}

// (c) evaluate3dMackBottomField differs meaningfully between resistThicknessNm=100 and 400
const ny = 64, nx = 64, dx = 5.0;
const sq = E.rasterizeRectsNm([[-40, -40, 40, 40]], ny, nx, dx);
const psf = { alpha_nm: 10.0, beta_nm: 500.0, eta: 0.5 };
const op = E.getOpenOperator(ny, nx, dx, psf);
const openE = op.forward(sq);
const b100 = E.evaluate3dMackBottomField(openE, ny, nx, dx, 0.5, 100.0, 30);
const b400 = E.evaluate3dMackBottomField(openE, ny, nx, dx, 0.5, 400.0, 30);
let maxDiff = 0.0;
for (let i = 0; i < b100.length; i++) {
  const d = Math.abs(b400[i] - b100[i]);
  if (d > maxDiff) maxDiff = d;
}
if (!(maxDiff > 0.02)) {
  throw new Error(`Expected significant 100nm vs 400nm 3D Mack diff, got ${maxDiff}`);
}

// (d) solveUrpecRichardson responds to extEnergy
const ext = new Float64Array(ny * nx);
for (let i = 0; i < ext.length; i++) ext[i] = 0.35;
const u0 = E.solveUrpecRichardson(sq, ny, nx, dx, psf, 0.5, 2.5, 64, null);
const uExt = E.solveUrpecRichardson(sq, ny, nx, dx, psf, 0.5, 2.5, 64, ext);
let sum0 = 0, sumExt = 0;
for (let i = 0; i < sq.length; i++) {
  sum0 += u0.qDose[i];
  sumExt += uExt.qDose[i];
}
if (!(sumExt < sum0 - 1.0)) {
  throw new Error(`Expected extEnergy to lower URPEC dose: sum0=${sum0}, sumExt=${sumExt}`);
}

// (e) 0.1 nm DBU round-trip preserves exact 50.0 nm width, originNm offset & int16 datatype > 255
const exp50 = G.exportCoalescedGdsBinary(
  [{ x0: 27, x1: 37, y0: 27, y1: 37, lv: 301, dose: 1.5 }],
  64, 64, 5.0, 1, "PEC_TOP", [12.3, -4.7]
);
const parsed50 = G.parseGdsBuffer(exp50.gdsBytes.buffer, 1);
if (Math.abs(parsed50.dbuNm - 0.1) > 1e-6) {
  throw new Error(`Expected dbuNm=0.1, got ${parsed50.dbuNm}`);
}
if (Math.abs(parsed50.spanXNm - 50.0) > 1e-6 || Math.abs(parsed50.spanYNm - 50.0) > 1e-6) {
  throw new Error(`Expected exact 50.0 nm span, got ${parsed50.spanXNm}x${parsed50.spanYNm}`);
}
if (!("300" in exp50.doseTable)) {
  throw new Error(`Expected datatype 300 (>255) in doseTable`);
}
if (Math.abs(parsed50.originNm[0] - 12.3) > 1e-4 || Math.abs(parsed50.originNm[1] + 4.7) > 1e-4) {
  throw new Error(`Expected originNm [12.3, -4.7], got ${JSON.stringify(parsed50.originNm)}`);
}

// (f) Topological bridging detection on narrow 2-px gap
const twoBars = new Float64Array(30 * 30);
for (let y = 8; y < 22; y++) {
  for (let x = 6; x < 12; x++) twoBars[y * 30 + x] = 1.0;
  for (let x = 14; x < 20; x++) twoBars[y * 30 + x] = 1.0;
}
const bridged = Float64Array.from(twoBars);
for (let y = 12; y < 16; y++) {
  for (let x = 12; x < 14; x++) bridged[y * 30 + x] = 1.0;
}
const bm = E.evaluateContourMetrics(twoBars, bridged, 30, 30, 5.0, 0.5, 30.0);
if (bm.bridging_pixels < 8) {
  throw new Error(`Expected topological bridging >= 8 px, got ${bm.bridging_pixels}`);
}

console.log("JS_V053_OK", { maxDiff: Number(maxDiff.toFixed(4)), sum0: Number(sum0.toFixed(2)), sumExt: Number(sumExt.toFixed(2)), bridge: bm.bridging_pixels });
"""
    proc = subprocess.run([node_bin, "-e", js_probe], cwd=repo, capture_output=True, text=True)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "JS_V053_OK" in proc.stdout
