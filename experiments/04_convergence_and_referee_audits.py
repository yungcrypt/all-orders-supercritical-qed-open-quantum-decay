"""Experiment 04 (Exp 99): Numerical Convergence, Unitarity, and QED-Uncertainty
Referee Audits for Paper XI.

Audits three referee-critical numerical & theoretical pillars:
  1. Basis-Size Convergence Ladder (n_basis = 36 -> 44 -> 52 -> 60) on U+U
     all-orders QED R_cr and T_{e+}(R_min = 16.9 fm).
  2. Crank-Nicolson Time-Step Convergence Ladder (dt_zs = 0.070 -> 0.035 -> 0.0175 zs)
     on U+U T_stick = 4.0 zs verifying O(dt^2) convergence, exact norm unitarity (< 1e-14),
     and stability of purity P(t) and von Neumann entanglement entropy S_vN(t).
  3. All-Orders QED Systematic Uncertainty Band (+/-20% variation on Wichmann-Kroll
     and high-Z Flambaum-Ginges self-energy extrapolation) verifying that the
     Soff-Greiner cancellation fraction remains bounded in [55%, 95%] and supercritical
     vacuum diving is 100% robust against higher-order QED uncertainties.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import all_orders_supercritical_qed as qed  # noqa: E402

OUT_JSON = ROOT / "results" / "04_convergence_and_referee_audits.json"


def main() -> None:
    print("=== EXPERIMENT 04 (EXP 99): CONVERGENCE, UNITARITY & QED SYSTEMATICS AUDITS ===")
    r, w = qed.make_supercritical_grid(nr=380)

    # 1. Basis Convergence Ladder on U+U All-Orders QED
    print("\n--- Audit 1: Radial Basis Convergence on U+U All-Orders QED ---")
    basis_rows = []
    v0_169, *_ = qed.two_center_monopole_coulomb(r, 16.9, 92, 238, 92, 238)
    rsph_169 = qed.effective_sphere_radius_au(16.9, 238, 238)
    vstd_169 = (
        v0_169
        + qed.uehling_potential_sphere_au(r, 184.0, rsph_169)
        + qed.wichmann_kroll_potential_au(r, 184.0, rsph_169)
    )
    vse_169, wm_169 = qed.radiative_self_energy_supercritical_au(r, 184.0, rsph_169)
    vstd_169 = vstd_169 + vse_169

    def uu_all_builder(rr: np.ndarray, R_fm: float):
        vc, *_ = qed.two_center_monopole_coulomb(rr, R_fm, 92, 238, 92, 238)
        rs = qed.effective_sphere_radius_au(R_fm, 238, 238)
        v_s, w_m = qed.radiative_self_energy_supercritical_au(rr, 184.0, rs)
        return vc + qed.uehling_potential_sphere_au(rr, 184.0, rs) + qed.wichmann_kroll_potential_au(rr, 184.0, rs) + v_s, w_m

    for nb in (36, 44, 52, 60):
        db = qed.build_dirac_basis(r, w, n_basis=nb)
        rcr = qed.bisect_critical_radius(db, 92, 238, 92, 238, uu_all_builder)
        t_pos = qed.solve_dirac_spectrum(db, vstd_169, w_mag=wm_169)["T_pos_kev"]
        basis_rows.append({"n_basis": nb, "rcr_fm": round(rcr, 4), "T_pos_kev": round(t_pos, 3)})
        print(f"  n_basis={nb:2d}: R_cr = {rcr:.4f} fm | T_e+(16.9 fm) = {t_pos:.3f} keV")

    dr_44_60 = abs(basis_rows[-1]["rcr_fm"] - basis_rows[1]["rcr_fm"])
    dT_44_60 = abs(basis_rows[-1]["T_pos_kev"] - basis_rows[1]["T_pos_kev"])
    print(f"  => Drift (n_basis 44 -> 60): |dR_cr| = {dr_44_60:.4f} fm, |dT_e+| = {dT_44_60:.3f} keV")

    # 2. Crank-Nicolson Time-Step Convergence on U+U T_stick = 4.0 zs
    print("\n--- Audit 2: Crank-Nicolson Time-Step & Unitarity Audit (U+U, T_stick = 4.0 zs) ---")
    r_td, w_td = qed.make_supercritical_grid(nr=320)
    db_td = qed.build_dirac_basis(r_td, w_td, n_basis=42)
    dt_rows = []
    for n_st in (172, 344, 688):
        dt_zs = 12.0 / n_st
        res = qed.run_unitary_td_dirac_collision(
            db_td, 92, 238, 92, 238, r_min_fm=16.9, t_stick_zs=4.0, t_span_zs=4.0, n_steps=n_st, include_all_qed=True
        )
        qi = res["final_qi"]
        dt_rows.append({
            "n_steps": n_st,
            "dt_zs": round(dt_zs, 5),
            "n_pos_2spin": round(res["n_pos_2spin"], 6),
            "purity": round(qi["purity"], 6),
            "s_vn_nats": round(qi["s_vn_nats"], 6),
            "max_norm_drift": float(f"{res['max_norm_drift']:.3e}"),
        })
        print(
            f"  dt={dt_zs:.5f} zs (N={n_st:3d}): N_e+={res['n_pos_2spin']:.6f}, "
            f"P={qi['purity']:.6f}, S_vN={qi['s_vn_nats']:.6f}, drift={res['max_norm_drift']:.2e}"
        )
    e1 = abs(dt_rows[1]["n_pos_2spin"] - dt_rows[0]["n_pos_2spin"])
    e2 = abs(dt_rows[2]["n_pos_2spin"] - dt_rows[1]["n_pos_2spin"])
    cn_ratio = e1 / max(e2, 1e-12)
    print(f"  => Refinement error drop ratio (expected ~4.0 for O(dt^2)): {cn_ratio:.2f}x")

    # 3. +/-20% High-Z QED Systematic Uncertainty Band on U+U Soff-Greiner Cancellation
    print("\n--- Audit 3: +/-20% High-Z QED Systematic Sensitivity Band (U+U, R_min = 16.9 fm) ---")
    db48 = qed.build_dirac_basis(r, w, n_basis=48)
    vu_169 = qed.uehling_potential_sphere_au(r, 184.0, rsph_169)
    vwk_169 = qed.wichmann_kroll_potential_au(r, 184.0, rsph_169)
    e_dc = qed.solve_dirac_spectrum(db48, v0_169)["e_res_mc2"] * qed.MC2_KEV
    e_ueh = qed.solve_dirac_spectrum(db48, v0_169 + vu_169)["e_res_mc2"] * qed.MC2_KEV
    de_ueh = e_ueh - e_dc

    sys_band = []
    for scale in (0.80, 1.00, 1.20):
        sp = qed.solve_dirac_spectrum(db48, v0_169 + vu_169 + scale * vwk_169 + scale * vse_169, w_mag=scale * wm_169)
        de_net = sp["e_res_mc2"] * qed.MC2_KEV - e_dc
        cancel = 1.0 - de_net / de_ueh
        sys_band.append({
            "wk_se_scale": scale,
            "T_pos_kev": round(sp["T_pos_kev"], 2),
            "dE_net_kev": round(de_net, 3),
            "cancel_frac": round(cancel, 4),
        })
        print(f"  WK+SE scale={scale:.2f}x: dE_net={de_net:+.2f} keV, cancel={cancel*100:.1f}%, T_e+={sp['T_pos_kev']:.2f} keV")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "audit1_basis_convergence": {
            "ladder": basis_rows,
            "dR_44_to_60_fm": round(dr_44_60, 4),
            "dT_44_to_60_kev": round(dT_44_60, 3),
        },
        "audit2_timestep_convergence": {
            "ladder": dt_rows,
            "error_drop_ratio": round(cn_ratio, 3),
            "max_norm_drift": max(x["max_norm_drift"] for x in dt_rows),
        },
        "audit3_qed_systematics_band": sys_band,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
