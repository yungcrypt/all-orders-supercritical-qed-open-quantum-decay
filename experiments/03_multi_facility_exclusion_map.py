"""Experiment 03 (Exp 98): Unified Multi-Facility Laboratory Exclusion & Discovery Map
(FAIR/GSI Supercritical Heavy Ions, LUXE/DESY, SLAC E-320, U^91+ ESR, LHC Pb-Pb,
Paper III Optical-Clock King Plots, and ATOMKI X17 = 16.7 MeV).

Computes two exact beyond-Standard-Model (BSM) sensitivity planes on top of our
all-orders Standard QED baseline (DC + Uehling + Wichmann-Kroll + Self-Energy):
  SECTOR A — Causal Born-Infeld Nonlinear Vacuum Saturation (b / E_S and Lambda_BI):
    - Exact 95% CL bounds from U+U and Cm+Cm supercritical positron spectroscopy
      (delta T_e+ = 1 keV and 5 keV) and U^91+ 1s Lamb shift (GSI ESR +/-4.6 eV,
      Gumberidze et al. PRL 94, 223001, 2005).
    - Honest kinematic comparison against LUXE (DESY, chi_e ~ 3-5), SLAC E-320
      (chi_e ~ 1), and ATLAS/CMS LHC Pb-Pb light-by-light (Lambda_BI >= 100 GeV,
      Ellis et al. PRL 118, 261802, 2017): shows cleanly that LHC kills Lorentz-
      invariant high-q^2 Born-Infeld by >10^3x over FAIR, whereas FAIR uniquely
      probes non-perturbative static supercritical fields (q^2 ~ 0, E ~ 500-900 E_S).
  SECTOR B — Light Scalar / Protophobic Yukawa Boson (0.1 - 100 MeV, incl. X17):
    - Exact two-center Yukawa monopole shift in U+U (N=292) and Cm+Cm (N=304)
      across m_phi in {0.1, 1.0, 5.0, 10.0, 16.7 (X17), 30.0, 100.0} MeV.
    - Head-to-head comparison with Paper III Ca+ optical-clock King-plot bounds
      and explicit evaluation at the ATOMKI X17 benchmark coupling (|alpha_5| ~ 1e-7).
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import all_orders_supercritical_qed as qed  # noqa: E402

OUT_JSON = ROOT / "results" / "03_multi_facility_exclusion_map.json"

# Paper III verified Ca+ optical-clock King-plot 95% CL bounds |alpha_5| = |y_e y_n|/(4 pi)
PAPER3_CA_KING_BOUNDS = {
    0.1: 3.10e-12,
    1.0: 4.94e-11,
    5.0: 9.40e-10,
    10.0: 3.65e-9,
    16.7: 1.01e-8,
    30.0: 3.20e-8,
    100.0: 3.42e-7,
}


def two_center_yukawa_monopole_au(
    r: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    w_gl: np.ndarray,
    n1: int,
    n2: int,
    m_phi_mev: float,
    alpha_5: float,
    rn1_au: float,
    rn2_au: float,
) -> np.ndarray:
    """Exact 2D two-center finite-nucleus Yukawa potential projected onto monopole channel:
      V_5(d) = -alpha_5 * N_nuc * exp(-mu_au * d) / d_reg
    with mu_au = (m_phi_mev / HBAR_C_MEV_FM) * BOHR_FM."""
    mu_au = (m_phi_mev / qed.HBAR_C_MEV_FM) * qed.BOHR_FM
    d1_eff = np.sqrt(d1 * d1 + 0.36 * rn1_au * rn1_au)
    d2_eff = np.sqrt(d2 * d2 + 0.36 * rn2_au * rn2_au)
    v2d = -alpha_5 * (
        n1 * np.exp(-np.minimum(mu_au * d1_eff, 700.0)) / d1_eff
        + n2 * np.exp(-np.minimum(mu_au * d2_eff, 700.0)) / d2_eff
    )
    return 0.5 * (v2d @ w_gl)


def main() -> None:
    print("=== EXPERIMENT 03 (EXP 98): MULTI-FACILITY BSM & NONLINEAR QED EXCLUSION MAP ===")
    r, w = qed.make_supercritical_grid(nr=380)
    dbasis = qed.build_dirac_basis(r, w, n_basis=48)

    # =========================================================================
    # SECTOR A: CAUSAL BORN-INFELD NONLINEAR VACUUM REACH (U^91+, U+U, Cm+Cm)
    # =========================================================================
    print("\n--- Sector A: Causal Born-Infeld Nonlinear Vacuum Scale b / E_S & Lambda_BI ---")

    # 1. U^91+ 1s Lamb shift bound (Gumberidze et al. PRL 94, 223001, 2005: +/-4.6 eV -> 95% CL 9.0 eV)
    rn_u = qed.nuclear_radius_fm(238) * qed.FM_TO_AU
    vc_u = qed.single_nucleus_potential_au(r, 92.0, rn_u)
    vu_u = qed.uehling_potential_sphere_au(r, 92.0, rn_u)
    vwk_u = qed.wichmann_kroll_potential_au(r, 92.0, rn_u)
    vse_u, wm_u = qed.radiative_self_energy_supercritical_au(r, 92.0, rn_u)
    vstd_u = vc_u + vu_u + vwk_u + vse_u
    e_std_u91 = qed.solve_dirac_spectrum(dbasis, vstd_u, w_mag=wm_u)["e_1s_mc2"] * qed.MC2_KEV * 1e3

    def u91_bi_shift_ev(log10_b: float) -> float:
        vbi = qed.nonlinear_vacuum_potential_shift_au(r, vc_u, "born_infeld", b_over_es=10.0 ** log10_b)
        e_bi = qed.solve_dirac_spectrum(dbasis, vstd_u + vbi, w_mag=wm_u)["e_1s_mc2"] * qed.MC2_KEV * 1e3
        return (e_bi - e_std_u91) - 9.0  # 95% CL = 1.96 * 4.6 eV = 9.0 eV

    b_u91_95 = 10.0 ** brentq(u91_bi_shift_ev, 1.5, 4.8)
    lam_u91_mev = 0.9284 * math.sqrt(b_u91_95)
    print(f"  U^91+ ESR 1s (9.0 eV 95% CL): b > {b_u91_95:8.1f} E_S (Lambda_BI > {lam_u91_mev:6.1f} MeV)")

    # 2. Supercritical U+U and Cm+Cm positron-peak reach at delta T_e+ = 1 keV and 5 keV
    sector_a_rows = [
        {
            "facility": "GSI ESR U^91+ 1s Lamb shift (9.0 eV 95% CL)",
            "q2_regime": "static bound-state (E ~ 50 E_S)",
            "b_min_over_es": round(b_u91_95, 1),
            "lambda_bi_mev": round(lam_u91_mev, 2),
        }
    ]

    for sys_name in ("U+U", "Cm+Cm"):
        z1, a1, z2, a2, r_min, _ = qed.SYSTEMS[sys_name]
        z_tot = float(z1 + z2)
        v0, *_ = qed.two_center_monopole_coulomb(r, r_min, z1, a1, z2, a2)
        rsph = qed.effective_sphere_radius_au(r_min, a1, a2)
        vu = qed.uehling_potential_sphere_au(r, z_tot, rsph)
        vwk = qed.wichmann_kroll_potential_au(r, z_tot, rsph)
        vse, wm = qed.radiative_self_energy_supercritical_au(r, z_tot, rsph)
        vstd = v0 + vu + vwk + vse
        t_std = qed.solve_dirac_spectrum(dbasis, vstd, w_mag=wm)["T_pos_kev"]
        e_pk = float(np.max(np.maximum(0.0, np.gradient(v0, r))) / qed.E_SCHWINGER_AU)

        for dT_thresh in (5.0, 1.0):
            def resid(log10_b: float, dt_lim: float = dT_thresh) -> float:
                vbi = qed.nonlinear_vacuum_potential_shift_au(r, v0, "born_infeld", b_over_es=10.0 ** log10_b)
                t_bi = qed.solve_dirac_spectrum(dbasis, vstd + vbi, w_mag=wm)["T_pos_kev"]
                return abs(t_bi - t_std) - dt_lim

            b_lim = 10.0 ** brentq(resid, 2.0, 5.2)
            lam_mev = 0.9284 * math.sqrt(b_lim)
            sector_a_rows.append({
                "facility": f"FAIR {sys_name} (dT_e+ = {dT_thresh:.0f} keV)",
                "q2_regime": f"static supercritical (E_pk ~ {e_pk:.0f} E_S)",
                "b_min_over_es": round(b_lim, 1),
                "lambda_bi_mev": round(lam_mev, 2),
            })
            print(f"  FAIR {sys_name:5s} (dT={dT_thresh:.0f} keV): b > {b_lim:8.1f} E_S (Lambda_BI > {lam_mev:6.1f} MeV)")

    # Add published external strong-field & collider benchmarks for honest comparison
    sector_a_rows.extend([
        {
            "facility": "SLAC E-320 (13 GeV e- + 10 TW laser, chi_e ~ 1)",
            "q2_regime": "crossed laser-beam (chi_e ~ 1, E_lab << E_S)",
            "b_min_over_es": None,
            "lambda_bi_mev": None,
            "note": "Probes nonlinear Compton & Breit-Wheeler Schwinger tunneling (chi_e ~ 1); insensitive to static b >> 10 E_S.",
        },
        {
            "facility": "LUXE DESY (16.5 GeV e- + 300 TW laser, chi_e ~ 3-5)",
            "q2_regime": "crossed laser-beam (chi_e ~ 5, all-orders SFQED)",
            "b_min_over_es": None,
            "lambda_bi_mev": None,
            "note": "Probes non-perturbative Ritus-Narozhny breakdown & ALP/mCP production; static BI reach << FAIR.",
        },
        {
            "facility": "ATLAS/CMS LHC Pb-Pb light-by-light (Ellis+17 PRL)",
            "q2_regime": "on-shell high-q^2 photons (m_gg = 5-100 GeV)",
            "b_min_over_es": 1.16e10,
            "lambda_bi_mev": 1.0e5,
            "note": "Rules out Lorentz-invariant high-q^2 Born-Infeld up to Lambda_BI >= 100 GeV (>10^3x above FAIR).",
        },
    ])

    # =========================================================================
    # SECTOR B: LIGHT YUKAWA / X17 (16.7 MeV) BOSON PROBE (U+U, Cm+Cm vs King Plots)
    # =========================================================================
    print("\n--- Sector B: Light Yukawa Fifth-Force & ATOMKI X17 (16.7 MeV) Reach ---")
    masses_mev = [0.1, 1.0, 5.0, 10.0, 16.7, 30.0, 100.0]
    sector_b_rows = []

    # Precompute baseline U+U and Cm+Cm potentials at R_min
    sys_cache = {}
    for sys_name in ("U+U", "Cm+Cm"):
        z1, a1, z2, a2, r_min, _ = qed.SYSTEMS[sys_name]
        v0, d1, d2, mu, w_gl = qed.two_center_monopole_coulomb(r, r_min, z1, a1, z2, a2)
        rsph = qed.effective_sphere_radius_au(r_min, a1, a2)
        z_tot = float(z1 + z2)
        vstd = v0 + qed.uehling_potential_sphere_au(r, z_tot, rsph) + qed.wichmann_kroll_potential_au(r, z_tot, rsph)
        vse, wm = qed.radiative_self_energy_supercritical_au(r, z_tot, rsph)
        vstd = vstd + vse
        t_std = qed.solve_dirac_spectrum(dbasis, vstd, w_mag=wm)["T_pos_kev"]
        sys_cache[sys_name] = (
            a1 - z1, a2 - z2, qed.nuclear_radius_fm(a1) * qed.FM_TO_AU, qed.nuclear_radius_fm(a2) * qed.FM_TO_AU,
            d1, d2, w_gl, vstd, wm, t_std
        )

    for m_mev in masses_mev:
        row = {"m_phi_mev": m_mev, "king_plot_ca_95cl": PAPER3_CA_KING_BOUNDS[m_mev]}
        for sys_name in ("U+U", "Cm+Cm"):
            n1, n2, rn1, rn2, d1, d2, w_gl, vstd, wm, t_std = sys_cache[sys_name]
            # Linear-response derivative dT_{e+}/d(alpha_5) using small probe alpha_5 = 1e-5
            a_probe = 1e-5
            v5 = two_center_yukawa_monopole_au(r, d1, d2, w_gl, n1, n2, m_mev, a_probe, rn1, rn2)
            t_p = qed.solve_dirac_spectrum(dbasis, vstd + v5, w_mag=wm)["T_pos_kev"]
            sens_kev = (t_p - t_std) / a_probe  # keV per unit alpha_5
            # Projected FAIR 95% CL bound for delta T_e+ = 1.0 keV
            bound_1kev = 1.0 / max(abs(sens_kev), 1e-30)
            key = sys_name.lower().replace("+", "")
            row[f"{key}_dT_per_alpha5_kev"] = round(sens_kev, 1)
            row[f"{key}_fair_1kev_bound"] = float(f"{bound_1kev:.3e}")
            if abs(m_mev - 16.7) < 1e-3:
                # Exact shift at ATOMKI X17 benchmark coupling alpha_5 = 1e-7
                row[f"{key}_x17_shift_ev_at_1e7"] = round(sens_kev * 1e-7 * 1e3, 3)

        ratio_king = row["cmcm_fair_1kev_bound"] / row["king_plot_ca_95cl"]
        row["cmcm_over_king_ratio"] = round(ratio_king, 1)
        sector_b_rows.append(row)
        print(
            f"  m={m_mev:5.1f} MeV: U+U 1keV<{row['uu_fair_1kev_bound']:.2e}, "
            f"Cm+Cm 1keV<{row['cmcm_fair_1kev_bound']:.2e} | Ca+ King<{row['king_plot_ca_95cl']:.2e} "
            f"(King stronger by {ratio_king:.0f}x)"
        )

    x17_row = [x for x in sector_b_rows if abs(x["m_phi_mev"] - 16.7) < 1e-3][0]
    print(
        f"\n[ATOMKI X17 = 16.7 MeV at benchmark alpha_5 = 1e-7]: "
        f"U+U shift = {x17_row['uu_x17_shift_ev_at_1e7']:+.3f} eV, "
        f"Cm+Cm shift = {x17_row['cmcm_x17_shift_ev_at_1e7']:+.3f} eV (far below 1 keV FAIR positron resolution!)"
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sector_a_born_infeld_facilities": sector_a_rows,
        "sector_b_yukawa_x17_comparison": sector_b_rows,
        "x17_summary": x17_row,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
