"""Regression tests for open-source numerical credibility, bit-determinism, grid convergence, and audit rules."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest

from ebl_sim import (
    FracturedRect,
    build_standard_cases,
    evaluate_contour_metrics,
    export_pec_gds,
    has_printed_contour,
    merge_quantized_rects,
    reconstruct_dose_map,
    run_grid_convergence_check,
    solve_parikh_spectre,
    solve_pecebl_wiener,
    solve_uncorrected,
    solve_urpec_richardson,
    solve_yao_pesa_binary,
)


def test_auditor_sha256_hash_matching_and_fail_closed(tmp_path: Path) -> None:
    """Verify auditor matches SHA-256 filename/line rules without plaintext tokens in ruleset."""
    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts" / "audit_oss_compliance.py"

    # 1. Fail-closed when uninjected
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"EBL_OSS_AUDIT_RULESET_FILE", "EBL_OSS_AUDIT_RULESET_JSON"}
    }
    res_uninjected = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res_uninjected.returncode == 2
    assert "FAIL-CLOSED" in res_uninjected.stderr

    # 2. SHA-256 hash-only rule catches both filename & token hashes in an isolated non-git temp dir
    mini_ws = tmp_path / "mini_repo"
    (mini_ws / "scripts").mkdir(parents=True)
    shutil.copy2(script, mini_ws / "scripts" / "audit_oss_compliance.py")
    bad_name = "synthetic_secret_probe.py"
    bad_token = "synthetic_closed_ident_v9"
    (mini_ws / bad_name).write_text(f"{bad_token} = 1\n", encoding="utf-8")

    sha_name = hashlib.sha256(bad_name.lower().encode("utf-8")).hexdigest()
    sha_tok = hashlib.sha256(bad_token.lower().encode("utf-8")).hexdigest()
    ruleset_path = tmp_path / "sha_only_ruleset.json"
    ruleset_path.write_text(
        json.dumps(
            {
                "forbidden_filename_sha256": [sha_name],
                "forbidden_token_sha256": [sha_tok],
            }
        ),
        encoding="utf-8",
    )

    res_caught = subprocess.run(
        [
            sys.executable,
            str(mini_ws / "scripts" / "audit_oss_compliance.py"),
            "--ruleset-file",
            str(ruleset_path),
            "--repo-root",
            str(mini_ws),
        ],
        cwd=mini_ws,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert res_caught.returncode == 1
    assert "[FILE-HASH]" in res_caught.stderr
    assert "[TOKEN-HASH:" in res_caught.stderr


def test_uncapped_2d_max_epe_and_explicit_non_clearing() -> None:
    """Ensure baseline Max EPE is never artificially capped at 60/100/120 nm and flags non-clearing."""
    cases = build_standard_cases()
    for c in cases:
        raw = solve_uncorrected(c.target, c.psf, c.grid.dx_nm)
        energy = c.reference_energy(raw.dose)
        cm = evaluate_contour_metrics(
            c.target, energy, c.grid.dx_nm, threshold=c.threshold, nominal_cd_nm=c.nominal_cd_nm
        )
        # No artificial 1.2 * CD scanline cap (60 / 96 / 100 / 120 nm)
        assert cm.epe_max_nm not in {60.0, 96.0, 100.0, 120.0}
        if has_printed_contour(energy, threshold=c.threshold):
            assert 0.5 < cm.epe_max_nm < 25.0

    # Complete non-clearing (E < threshold everywhere): explicit detection via has_printed_contour / inf
    g5 = cases[4]
    zero_energy = np.zeros_like(g5.target, dtype=float)
    assert not has_printed_contour(zero_energy, threshold=g5.threshold)
    cm_inf = evaluate_contour_metrics(
        g5.target,
        zero_energy,
        g5.grid.dx_nm,
        threshold=g5.threshold,
        nominal_cd_nm=g5.nominal_cd_nm,
        uncensored_empty_inf=True,
    )
    assert np.isinf(cm_inf.epe_max_nm)
    assert cm_inf.clearing_fraction == 0.0


def test_python_solver_and_coalescing_bit_determinism() -> None:
    """Same input must produce bit-identical doses and coalesced rectangle lists independent of patch order."""
    g5 = build_standard_cases()[4]
    solvers = [
        lambda: solve_pecebl_wiener(g5.target, g5.psf, g5.grid.dx_nm, open_boundary=True),
        lambda: solve_urpec_richardson(g5.target, g5.psf, g5.grid.dx_nm, faithful_v4=True),
        lambda: solve_parikh_spectre(g5.target, g5.psf, g5.grid.dx_nm, analytic_edge_target=True),
        lambda: solve_yao_pesa_binary(g5.target, g5.psf, g5.grid.dx_nm),
    ]
    for fn in solvers:
        r1 = fn()
        r2 = fn()
        assert np.array_equal(r1.dose, r2.dose)
        assert r1.patches == r2.patches

        # Shuffle raw patches before coalescing: fixed-point coalescer must produce identical canonical list
        m_ref = merge_quantized_rects(r1.patches)
        rng = random.Random(20261224)
        shuffled = list(r1.patches)
        rng.shuffle(shuffled)
        m_shuf = merge_quantized_rects(shuffled)
        assert m_ref == m_shuf

    # Synthetic L-shape equal-dose pixel blocks must coalesce deterministically regardless of input order
    px_rects = [
        FracturedRect(10, 11, 10, 11, 1.25),
        FracturedRect(10, 11, 11, 12, 1.25),
        FracturedRect(11, 12, 10, 11, 1.25),
        FracturedRect(11, 12, 11, 12, 1.25),
    ]
    merged_a = merge_quantized_rects(px_rects)
    merged_b = merge_quantized_rects(list(reversed(px_rects)))
    assert merged_a == merged_b == [FracturedRect(10, 12, 10, 12, 1.25)]


def test_browser_js_engine_determinism_uncapped_epe_and_gds_export() -> None:
    """Verify web/physics_pec_engine.js and web/gds_codec.js in Node for bit-determinism and uncapped EPE."""
    node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
    if not Path(node_bin).is_file():
        pytest.skip("Node.js runtime not available")

    repo = Path(__file__).resolve().parents[1]
    js_probe = """
const fs = require("fs");
const vm = require("vm");
const ctx = { window: {}, globalThis: {}, performance: { now: () => 0 }, TextEncoder, Uint8Array, Float64Array, Int32Array, ArrayBuffer, DataView, Math, Number, Object, Map, Set, console };
ctx.window = ctx;
ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["web/g1_g10_geometries.js", "web/physics_pec_engine.js", "web/gds_codec.js"]) {
  vm.runInContext(fs.readFileSync(f, "utf8"), ctx);
}
const B = ctx.EBL_BENCHMARK_GEOMETRIES;
const E = ctx.EblPhysicsEngine;
const G = ctx.EblGdsCodec;

// 1. Check all G1..G10 uncorrected Max EPE have zero 60/100/120 artificial cap
for (const [cid, c] of Object.entries(B.cases)) {
  const tgt = E.rasterizeRectsNm(c.target_rects_nm, c.ny, c.nx, c.dx_nm);
  const op = E.getOpenOperator(c.ny, c.nx, c.dx_nm, c.psf);
  const ext = E.computeMacroEnergy(c.ny, c.nx, c.dx_nm, c.macro_pads_nm, c.psf);
  const r = E.solveUncorrected(tgt, c.ny, c.nx, B.dose_max, B.dose_levels);
  const e = op.forward(r.qDose);
  if (ext) for (let i = 0; i < e.length; i++) e[i] += ext[i];
  const m = E.evaluateContourMetrics(tgt, e, c.ny, c.nx, c.dx_nm, 0.5, c.nominal_cd_nm);
  if ([60, 100, 120].includes(Math.round(m.max_epe_nm * 1000) / 1000)) {
    throw new Error(`Artificial cap detected on ${cid}: ${m.max_epe_nm}`);
  }
  if (!m.uncleared && !(m.max_epe_nm > 0.5 && m.max_epe_nm < 25.0)) {
    throw new Error(`Unexpected max_epe_nm on ${cid}: ${m.max_epe_nm}`);
  }
}

// 2. Check bit-determinism across repeated runs & shuffled rect coalescing on G5 & G9
for (const cid of ["G5", "G9"]) {
  const c = B.cases[cid];
  const tgt = E.rasterizeRectsNm(c.target_rects_nm, c.ny, c.nx, c.dx_nm);
  const ext = E.computeMacroEnergy(c.ny, c.nx, c.dx_nm, c.macro_pads_nm, c.psf);
  const runners = [
    () => E.solvePeceblWiener(tgt, c.ny, c.nx, c.dx_nm, c.psf, 0.5, 2.5, 64, false, ext),
    () => E.solvePeceblWiener(tgt, c.ny, c.nx, c.dx_nm, c.psf, 0.5, 2.5, 64, true, ext),
    () => E.solveUrpecRichardson(tgt, c.ny, c.nx, c.dx_nm, c.psf, 0.5, 2.5, 64, ext),
    () => E.solveParikhSubshape(tgt, c.ny, c.nx, c.dx_nm, c.psf, 0.5, 2.5, 64, ext),
    () => E.solveYaoPesaBinary(tgt, c.ny, c.nx, c.dx_nm, c.psf, 0.5, 2.5, 64, ext),
  ];
  for (const fn of runners) {
    const a = fn();
    const b = fn();
    if (a.rawCount !== b.rawCount || a.coalescedRects.length !== b.coalescedRects.length) {
      throw new Error(`Non-deterministic shape count on ${cid}`);
    }
    if (JSON.stringify(a.coalescedRects) !== JSON.stringify(b.coalescedRects)) {
      throw new Error(`Non-deterministic coalesced rects on ${cid}`);
    }
    const revMerged = E.mergeCoalescedRectsFixedPoint(a.coalescedRects.slice().reverse());
    if (JSON.stringify(revMerged) !== JSON.stringify(a.coalescedRects)) {
      throw new Error(`Order-dependent coalescing on ${cid}`);
    }
  }
}

// 3. Check GDSII binary roundtrip & CSV dose table format
const g5 = B.cases.G5;
const tgt5 = E.rasterizeRectsNm(g5.target_rects_nm, g5.ny, g5.nx, g5.dx_nm);
const w5 = E.solvePeceblWiener(tgt5, g5.ny, g5.nx, g5.dx_nm, g5.psf, 0.5, 2.5, 64, true, null);
const exp = G.exportCoalescedGdsBinary(w5.coalescedRects, g5.ny, g5.nx, g5.dx_nm, 1, "PEC_TOP");
const csv = G.formatDoseTableCsv(exp.doseTable);
if (!csv.startsWith("datatype,relative_dose_multiplier\\n")) {
  throw new Error("Invalid CSV header");
}
const parsed = G.parseGdsBuffer(exp.gdsBytes.buffer, 1);
if (parsed.rectsNm.length !== w5.coalescedRects.length || Math.abs(parsed.dbuNm - 0.1) > 1e-6) {
  throw new Error("GDSII binary round-trip mismatch");
}
console.log("JS_CREDIBILITY_OK");
"""
    proc = subprocess.run(
        [node_bin, "-e", js_probe],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "JS_CREDIBILITY_OK" in proc.stdout


def test_grid_convergence_5nm_vs_2p5nm() -> None:
    """Verify 5.0 nm vs 2.5 nm grid convergence bounds on canonical multi-level solvers."""
    report = run_grid_convergence_check()
    assert float(report["multilevel_median_abs_diff_nm"]) < 0.12
    assert float(report["multilevel_p90_abs_diff_nm"]) < 0.25
    # Periodic macro-agnostic baseline on G9 shifts ~0.73 nm with exact pixel integration
    assert float(report["multilevel_max_abs_diff_nm"]) < 0.80
    rows = list(report["rows"])  # type: ignore[arg-type]
    assert len(rows) == 6 * 6
    # Macro-aware multi-level solvers stay within < 0.25 nm discretization error across all 6 cases
    macro_aware = [
        r for r in rows if r["solver"] in {"proxecco_open_macro", "parikh_analytic"}
    ]
    assert max(float(r["abs_diff_nm"]) for r in macro_aware) < 0.25


def test_dynamic_geometry_solver_gds_dose_table_roundtrip(tmp_path: Path) -> None:
    """Verify `<geometry>__<solver>.gds` export & exact dose-map reconstruction round-trip."""
    g5 = build_standard_cases()[4]
    res = solve_parikh_spectre(g5.target, g5.psf, g5.grid.dx_nm, analytic_edge_target=True)
    out_gds = tmp_path / f"{g5.case_id.lower()}__parikh_1979_subshape.gds"
    exp = export_pec_gds(res, g5.grid, out_gds, layer=1)
    assert exp.gds_path.name == "g5_l_corner_100nm__parikh_1979_subshape.gds"
    assert exp.dbu_nm == pytest.approx(0.1)
    reconstructed = reconstruct_dose_map(exp.gds_path, exp.dose_table_path, g5.grid, layer=1)
    assert np.allclose(reconstructed, res.dose, atol=1e-6)
