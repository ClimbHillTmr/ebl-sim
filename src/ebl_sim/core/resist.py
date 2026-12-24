"""Resist response: 2D threshold contrast curve + 3D finite-contrast Mack & beam-blur oracle.

Provides:
  - `Resist`: first-order smooth 2D sigmoid threshold model (100% backward compatible).
  - `MackResist3DConfig` & `PhysicalProcessOracle`: realistic independent physical process
    verification oracle incorporating finite Gaussian beam spot size, acid/molecular
    diffusion length, 3D depth-dependent forward-scatter broadening (z^{3/2} Greeneich law
    producing top-vs-bottom sidewall bias), finite-contrast Mack dissolution rate kinetics
    (half-plane dose-to-size anchored so base_dose=1 has zero artificial developer bias),
    and +/-5% dose-latitude process window evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage, special

from ebl_sim.evaluation.metrics import ContourMetrics, evaluate_contour_metrics
from ebl_sim.core.psf import DoubleGaussian
from ebl_sim.core.simulate import OpenConvolutionOperator


@dataclass(frozen=True)
class Resist:
    """Positive-tone threshold resist.

    threshold: absorbed-energy level at which the resist clears.
    contrast: steepness of the clearing transition; larger is sharper.
    """

    threshold: float = 0.5
    contrast: float = 8.0

    def cleared_fraction(self, energy: np.ndarray) -> np.ndarray:
        z = self.contrast * (np.asarray(energy, dtype=float) - self.threshold)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

    def developed(self, energy: np.ndarray) -> np.ndarray:
        """Binary cleared pattern at the 50% clearing point."""
        return (self.cleared_fraction(energy) >= 0.5).astype(float)


@dataclass(frozen=True)
class MackResist3DConfig:
    """Physical resist & beam parameters for realistic 3D finite-contrast verification."""

    threshold: float = 0.5
    resist_thickness_nm: float = 200.0
    ref_thickness_nm: float = 200.0
    n_z_slices: int = 5
    spot_sigma_nm: float = 2.5
    diffusion_sigma_nm: float = 1.8
    depth_spread_nm: float = 7.5
    mack_gamma: float = 7.5
    mack_m_th: float = 0.5
    r_max_nm_s: float = 25.0
    r_min_nm_s: float = 0.03
    lateral_diffusion_nm: float = 1.2
    dose_latitude_pct: float = 0.05

    @classmethod
    def for_regime(cls, regime: str, *, threshold: float = 0.5) -> MackResist3DConfig:
        """Return physically calibrated 30 kV (stronger z-broadening) or 100 kV 3D parameters."""
        if "100kV" in regime:
            return cls(
                threshold=threshold,
                resist_thickness_nm=300.0,
                ref_thickness_nm=300.0,
                n_z_slices=5,
                spot_sigma_nm=2.2,
                diffusion_sigma_nm=1.8,
                depth_spread_nm=3.2,
                mack_gamma=8.0,
                lateral_diffusion_nm=1.1,
            )
        return cls(
            threshold=threshold,
            resist_thickness_nm=200.0,
            ref_thickness_nm=200.0,
            n_z_slices=5,
            spot_sigma_nm=2.5,
            diffusion_sigma_nm=1.8,
            depth_spread_nm=8.0,
            mack_gamma=7.5,
            lateral_diffusion_nm=1.2,
        )

    def scaled_depth_spread_nm(self) -> float:
        """Physical Greeneich z^{3/2} forward-scatter broadening scaled by actual resist thickness."""
        h_ratio = max(float(self.resist_thickness_nm), 1.0) / max(float(self.ref_thickness_nm), 1.0)
        return float(self.depth_spread_nm) * (h_ratio ** 1.5)

    def effective_2d_psf(self, base_psf: DoubleGaussian) -> DoubleGaussian:
        """Depth-averaged effective 2D DoubleGaussian incorporating spot, diffusion & thickness-scaled z-spread."""
        extra_alpha2_top = 2.0 * (float(self.spot_sigma_nm) ** 2 + float(self.diffusion_sigma_nm) ** 2)
        ds = self.scaled_depth_spread_nm()
        alpha_eff = np.sqrt(
            float(base_psf.alpha_nm) ** 2 + extra_alpha2_top + 0.5 * (ds**2)
        )
        beta_eff = np.sqrt(float(base_psf.beta_nm) ** 2 + extra_alpha2_top)
        return DoubleGaussian(alpha_nm=float(alpha_eff), beta_nm=float(beta_eff), eta=float(base_psf.eta))


@dataclass(frozen=True)
class ProcessOracleEvaluation:
    """Comprehensive 3D + finite-contrast Mack + dose-latitude physical verification record."""

    bottom_metrics: ContourMetrics
    top_metrics: ContourMetrics
    bottom_effective_energy: np.ndarray
    top_effective_energy: np.ndarray
    sidewall_bot_minus_top_cd_nm: float
    epe_rms_dose_minus_pct_nm: float
    epe_rms_dose_plus_pct_nm: float
    worst_window_epe_rms_nm: float


class PhysicalProcessOracle:
    """Independent 3D depth-broadened + Gaussian spot/diffusion + Mack dissolution oracle."""

    def __init__(self, config: MackResist3DConfig = MackResist3DConfig()) -> None:
        self.config = config

    def mack_soluble_fraction(self, energy: np.ndarray | float) -> np.ndarray:
        """Strictly bounded [0, 1] exponential Dill-Mack soluble resist fraction f_sol(E).

        Uses first-order Dill kinetics M(E) = exp(-C * E) where C = -ln(m_th) / E_th so
        M(E_th) = m_th, paired with the bounded Mack (1987) 4-parameter dissolution curve:
          m = 1 - M(E) in [0, 1),
          f_sol = (a + 1) * m^n / (a + m^n) in [0, 1].
        """
        cfg = self.config
        n = float(cfg.mack_gamma)
        m_th = float(np.clip(cfg.mack_m_th, 0.05, 0.95))
        e_th = max(float(cfg.threshold), 1e-9)
        c_dill = -np.log(m_th) / e_th
        m_inhib = np.exp(-c_dill * np.maximum(np.asarray(energy, dtype=float), 0.0))
        m_conv = np.clip(1.0 - m_inhib, 0.0, 1.0)
        m_conv_th = 1.0 - m_th
        a_mack = ((n + 1.0) / max(n - 1.0, 1e-6)) * (m_conv_th**n)
        u = m_conv**n
        return np.clip((a_mack + 1.0) * u / (a_mack + u + 1e-30), 0.0, 1.0)

    def mack_rate(self, energy: np.ndarray | float) -> np.ndarray:
        """Mack (1987) 4-parameter positive-resist dissolution rate R(E) in [R_min, R_max] nm/s."""
        cfg = self.config
        return float(cfg.r_min_nm_s) + (float(cfg.r_max_nm_s) - float(cfg.r_min_nm_s)) * self.mack_soluble_fraction(energy)

    def _raw_inverse_clearing_times(
        self,
        base_open_energy: np.ndarray,
        dx_nm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute 1/T_clear at top slice and full-thickness bottom resist with thickness-scaled z-spread."""
        cfg = self.config
        nz = max(2, int(cfg.n_z_slices))
        dz = float(cfg.resist_thickness_nm) / nz
        sig_base2 = float(cfg.spot_sigma_nm) ** 2 + float(cfg.diffusion_sigma_nm) ** 2
        ds = cfg.scaled_depth_spread_nm()
        lat_px = float(cfg.lateral_diffusion_nm) / float(dx_nm)

        t_clear_acc = np.zeros_like(base_open_energy, dtype=float)
        t_top_slice = np.zeros_like(base_open_energy, dtype=float)

        for k in range(nz):
            z_frac = (k + 0.5) / nz
            sig_z_nm = np.sqrt(sig_base2 + (ds**2) * (z_frac**3))
            sig_px = sig_z_nm / float(dx_nm)
            e_slice = (
                ndimage.gaussian_filter(base_open_energy, sigma=sig_px, mode="nearest")
                if sig_px > 0.05
                else base_open_energy.copy()
            )
            m_sol = self.mack_soluble_fraction(e_slice)
            if lat_px > 0.05:
                # Fickian lateral diffusion on bounded soluble species [0, 1] (zero 1/R_min blowup)
                m_sol = ndimage.gaussian_filter(m_sol, sigma=lat_px, mode="nearest")
            rate_z = float(cfg.r_min_nm_s) + (float(cfg.r_max_nm_s) - float(cfg.r_min_nm_s)) * m_sol
            dt_z = dz / np.maximum(rate_z, 1e-9)
            if k == 0:
                t_top_slice = dt_z
            t_clear_acc += dt_z

        return 1.0 / np.maximum(t_top_slice, 1e-9), 1.0 / np.maximum(t_clear_acc, 1e-9)

    def effective_top_and_bottom_fields(
        self,
        base_open_energy: np.ndarray,
        dx_nm: float,
        *,
        alpha_ref_nm: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate 3D Dill-Mack dissolution kinetics and return slope-faithful top/bottom fields."""
        _ = alpha_ref_nm
        cfg = self.config
        nz = max(2, int(cfg.n_z_slices))
        dz = float(cfg.resist_thickness_nm) / nz
        r_ref = float(self.mack_rate(cfg.threshold))
        t_dev = float(cfg.resist_thickness_nm) / max(r_ref, 1e-12)
        t_top_ref = dz / max(r_ref, 1e-12)

        inv_t_top, inv_t_bot = self._raw_inverse_clearing_times(base_open_energy, dx_nm)
        n = float(cfg.mack_gamma)
        m_th = float(np.clip(cfg.mack_m_th, 0.05, 0.95))
        m_conv_th = 1.0 - m_th
        a_mack = ((n + 1.0) / max(n - 1.0, 1e-6)) * (m_conv_th**n)
        eff_exp = max(
            1.0,
            n
            * (a_mack / (a_mack + m_conv_th**n))
            * (-np.log(m_th) * m_th / max(m_conv_th, 1e-6))
            * ((float(cfg.r_max_nm_s) - float(cfg.r_min_nm_s)) * self.mack_soluble_fraction(cfg.threshold) / max(r_ref, 1e-12)),
        )
        inv_eff = 1.0 / eff_exp
        phi_bot = float(cfg.threshold) * np.power(np.maximum(t_dev * inv_t_bot, 0.0), inv_eff)
        phi_top = float(cfg.threshold) * np.power(np.maximum(t_top_ref * inv_t_top, 0.0), inv_eff)
        return phi_top, phi_bot

    def evaluate_dose(
        self,
        target: np.ndarray,
        dose: np.ndarray,
        psf: Any,
        dx_nm: float,
        *,
        macro_energy: np.ndarray | None = None,
        nominal_cd_nm: float = 80.0,
        open_operator: OpenConvolutionOperator | None = None,
    ) -> ProcessOracleEvaluation:
        """Evaluate bottom/top 3D contours, sidewall undercut bias, and +/-5% dose window."""
        cfg = self.config
        op = (
            open_operator
            if open_operator is not None
            else OpenConvolutionOperator(target.shape, psf.radial, dx_nm)
        )
        alpha_ref = float(getattr(psf, "alpha_nm", 10.0))
        e_local = op.forward(dose)
        e_ext = np.asarray(macro_energy, dtype=float) if macro_energy is not None else 0.0

        e_nom = e_local + e_ext
        phi_top, phi_bot = self.effective_top_and_bottom_fields(
            e_nom, dx_nm, alpha_ref_nm=alpha_ref
        )
        m_bot = evaluate_contour_metrics(
            target, phi_bot, dx_nm, threshold=cfg.threshold, nominal_cd_nm=nominal_cd_nm
        )
        m_top = evaluate_contour_metrics(
            target, phi_top, dx_nm, threshold=cfg.threshold, nominal_cd_nm=nominal_cd_nm
        )

        # Subpixel bottom-vs-top effective CD bias via interpolated cleared fraction sum
        t_bool = np.asarray(target) > 0.5
        perim_nm = max(
            float(
                np.count_nonzero(t_bool[:, :-1] != t_bool[:, 1:])
                + np.count_nonzero(t_bool[:-1, :] != t_bool[1:, :])
            )
            * float(dx_nm),
            float(dx_nm),
        )
        # Smooth cleared indicator (high-steepness subpixel area) so sub-pixel z-broadening is exact
        s_bot = 1.0 / (1.0 + np.exp(-np.clip(40.0 * (phi_bot - cfg.threshold), -50.0, 50.0)))
        s_top = 1.0 / (1.0 + np.exp(-np.clip(40.0 * (phi_top - cfg.threshold), -50.0, 50.0)))
        area_diff_nm2 = float(np.sum(s_bot - s_top)) * (float(dx_nm) ** 2)
        sidewall_bias_nm = 2.0 * area_diff_nm2 / perim_nm

        dp = float(cfg.dose_latitude_pct)
        _, phi_minus = self.effective_top_and_bottom_fields(
            (1.0 - dp) * e_nom, dx_nm, alpha_ref_nm=alpha_ref
        )
        _, phi_plus = self.effective_top_and_bottom_fields(
            (1.0 + dp) * e_nom, dx_nm, alpha_ref_nm=alpha_ref
        )
        epe_minus = evaluate_contour_metrics(
            target, phi_minus, dx_nm, threshold=cfg.threshold, nominal_cd_nm=nominal_cd_nm
        ).epe_rms_nm
        epe_plus = evaluate_contour_metrics(
            target, phi_plus, dx_nm, threshold=cfg.threshold, nominal_cd_nm=nominal_cd_nm
        ).epe_rms_nm

        return ProcessOracleEvaluation(
            bottom_metrics=m_bot,
            top_metrics=m_top,
            bottom_effective_energy=phi_bot,
            top_effective_energy=phi_top,
            sidewall_bot_minus_top_cd_nm=round(float(sidewall_bias_nm), 4),
            epe_rms_dose_minus_pct_nm=round(float(epe_minus), 4),
            epe_rms_dose_plus_pct_nm=round(float(epe_plus), 4),
            worst_window_epe_rms_nm=round(float(max(m_bot.epe_rms_nm, epe_minus, epe_plus)), 4),
        )
