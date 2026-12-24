"""Unit tests for clean-room open-source EBL-Sim physics, literature PEC baselines, and compliance gate."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ebl_sim import (
    MackResist3DConfig,
    PhysicalProcessOracle,
    build_standard_cases,
    evaluate_contour_metrics,
    export_pec_gds,
    read_gds_target,
    solve_parikh_spectre,
    solve_pecebl_wiener,
    solve_uncorrected,
    solve_urpec_richardson,
)


def test_only_clean_room_open_modules_present() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "ebl_sim"
    allowed_rel = {
        "__init__.py",
        "baselines.py",
        "benchmark.py",
        "correct.py",
        "fracture.py",
        "gds_io.py",
        "layout.py",
        "metrics.py",
        "psf.py",
        "resist.py",
        "simulate.py",
        "core/__init__.py",
        "core/fracture.py",
        "core/layout.py",
        "core/psf.py",
        "core/resist.py",
        "core/simulate.py",
        "evaluation/__init__.py",
        "evaluation/benchmark.py",
        "evaluation/metrics.py",
        "io/__init__.py",
        "io/gds_io.py",
        "solvers/__init__.py",
        "solvers/baselines.py",
        "solvers/correct.py",
    }
    actual_rel = {
        p.relative_to(pkg_dir).as_posix()
        for p in pkg_dir.rglob("*.py")
        if "__pycache__" not in p.parts
    }
    assert actual_rel == allowed_rel


def test_literature_baselines_and_3d_mack_on_g5() -> None:
    g5 = build_standard_cases()[4]
    r_unc = solve_uncorrected(g5.target, g5.psf, g5.grid.dx_nm)
    r_pec = solve_pecebl_wiener(g5.target, g5.psf, g5.grid.dx_nm, open_boundary=True)
    r_urp = solve_urpec_richardson(g5.target, g5.psf, g5.grid.dx_nm)
    r_par = solve_parikh_spectre(g5.target, g5.psf, g5.grid.dx_nm, iterations=15)

    m_unc = evaluate_contour_metrics(g5.target, g5.reference_energy(r_unc.dose), g5.grid.dx_nm, nominal_cd_nm=g5.nominal_cd_nm)
    m_pec = evaluate_contour_metrics(g5.target, g5.reference_energy(r_pec.dose), g5.grid.dx_nm, nominal_cd_nm=g5.nominal_cd_nm)
    m_urp = evaluate_contour_metrics(g5.target, g5.reference_energy(r_urp.dose), g5.grid.dx_nm, nominal_cd_nm=g5.nominal_cd_nm)
    m_par = evaluate_contour_metrics(g5.target, g5.reference_energy(r_par.dose), g5.grid.dx_nm, nominal_cd_nm=g5.nominal_cd_nm)

    assert m_pec.epe_rms_nm < m_unc.epe_rms_nm
    assert m_urp.epe_rms_nm < m_unc.epe_rms_nm
    assert m_par.epe_rms_nm < m_unc.epe_rms_nm

    oracle = PhysicalProcessOracle(MackResist3DConfig.for_regime("30kV_Si"))
    ev3 = oracle.evaluate_dose(g5.target, r_pec.dose, g5.psf, g5.grid.dx_nm, nominal_cd_nm=g5.nominal_cd_nm)
    assert ev3.bottom_metrics.epe_rms_nm > 0.0


def test_gds_roundtrip(tmp_path: Path) -> None:
    g1 = build_standard_cases()[0]
    r_pec = solve_pecebl_wiener(g1.target, g1.psf, g1.grid.dx_nm, open_boundary=True)
    out_gds = tmp_path / "g1__pecebl_wiener.gds"
    exp = export_pec_gds(r_pec, g1.grid, out_gds, layer=1)
    assert exp.gds_path.is_file()
    assert read_gds_target(out_gds, layer=1, dx_nm=g1.grid.dx_nm).target.any()


def test_strict_clean_room_audit_fail_closed_and_injected_pass() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts" / "audit_oss_compliance.py"

    # 1. Fail-closed when no ruleset is injected
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"EBL_OSS_AUDIT_RULESET_FILE", "EBL_OSS_AUDIT_RULESET_JSON"}
    }
    proc_no_env = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert proc_no_env.returncode == 2
    assert "FAIL-CLOSED" in proc_no_env.stderr

    # 2. Pass when an external ruleset (or CI injected ruleset) is provided
    injected_env = dict(os.environ)
    if not injected_env.get("EBL_OSS_AUDIT_RULESET_FILE") and not injected_env.get("EBL_OSS_AUDIT_RULESET_JSON"):
        injected_env["EBL_OSS_AUDIT_RULESET_JSON"] = json.dumps(
            {
                "forbidden_filenames": ["nonexistent_secret_module.py"],
                "forbidden_tokens": ["__synthetic_forbidden_marker__" + "x"],
            }
        )
    proc_ok = subprocess.run(
        [sys.executable, str(script), "--git-rev", "HEAD"],
        cwd=repo,
        env=injected_env,
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, f"{proc_ok.stdout}\n{proc_ok.stderr}"


def test_yao_pesa_binary_reduces_corner_error() -> None:
    import numpy as np
    from ebl_sim.core.psf import DoubleGaussian
    from ebl_sim.core.simulate import OpenConvolutionOperator
    from ebl_sim.solvers.baselines import solve_yao_pesa_binary

    ny, nx, dx = 121, 121, 5.0
    target = np.zeros((ny, nx), dtype=float)
    target[35:85, 35:55] = 1.0
    target[65:85, 35:85] = 1.0
    psf = DoubleGaussian(alpha_nm=10.0, beta_nm=2850.0, eta=0.67)
    op = OpenConvolutionOperator(target.shape, psf.radial, dx)

    raw = solve_uncorrected(target, psf, dx)
    pesa = solve_yao_pesa_binary(target, psf, dx)
    m_raw = evaluate_contour_metrics(target, op.forward(raw.dose), dx, threshold=0.5, nominal_cd_nm=100.0)
    m_pesa = evaluate_contour_metrics(target, op.forward(pesa.dose), dx, threshold=0.5, nominal_cd_nm=100.0)
    assert set(np.unique(pesa.dose)).issubset({0.0, 1.0})
    assert m_pesa.epe_rms_nm < m_raw.epe_rms_nm
