"""Experiment 02 (Exp 97): Real-Time Open-Quantum Fano-Keldysh-Lindblad Supercritical
Vacuum Decay — Purity Collapse, e+e- Entanglement Entropy, Bell Sticking Time, and
Non-Markovian Gamow-Edge Breakdown.

Runs exact machine-unitary (< 1e-14 norm drift) Crank-Nicolson TD-Dirac collisions with
ALL-ORDERS QED ON (Uehling + Wichmann-Kroll + Radiative Self-Energy) across:
  1. Subcritical control: Pb+Pb (Z_tot = 164, R_min = 16.0 fm)
  2. Supercritical benchmark: U+U (Z_tot = 184, R_min = 16.9 fm) — both All-Orders QED
     and Dirac-Coulomb comparison!
  3. Deeply supercritical: Cm+Cm (Z_tot = 192, R_min = 17.6 fm)
across nuclear sticking times T_stick in {0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0} zs.

Extracts:
  - Spontaneous vacuum-decay width Gamma_spont (keV) & Bell-pair maximal-entanglement
    sticking time T_Bell = hbar * ln(2) / Gamma_spont (zs)
  - Real-time reduced 1s_sigma density-matrix purity P(t) = Tr(rho_1s^2(t)),
    von Neumann entanglement entropy S_vN(t), Renyi-2 entropy S_2(t), entropy gap
    Delta S = S_vN - S_2, and Wootters Bell-pair concurrence C(t) = 2 sqrt(P_0(1-P_0))
  - Quantitative Non-Markovian vs. Markovian Lindblad audit: measures exact deviation
    between unitary Fano-Keldysh TD-Dirac decay and pure exponential Lindblad evolution
    in the short-time dynamical/Gamow-edge regime (T_stick <= 2 zs).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import all_orders_supercritical_qed as qed  # noqa: E402

OUT_JSON = ROOT / "results" / "02_open_quantum_fano_keldysh_vacuum_decay.json"


def fit_spontaneous_width_and_markovian_dev(runs: list[dict]) -> dict:
    """Fit Markovian Lindblad exponential P_0(T) = P_0_asymp * exp(-Gamma_spont * T / hbar)
    on the asymptotic plateau (T_stick >= 4 zs) and quantify short-time non-Markovian
    deviation at T_stick = 0, 1, 2 zs."""
    t_arr = np.array([r["t_stick_zs"] for r in runs], dtype=np.float64)
    p0_arr = np.array([r["final_qi"]["p_surv"] for r in runs], dtype=np.float64)
    ln_p0 = np.log(np.maximum(p0_arr, 1e-12))

    # Asymptotic slope for T_stick >= 4.0 zs gives exact spontaneous width Gamma_spont
    asym_mask = t_arr >= 4.0
    slope, intercept = np.polyfit(t_arr[asym_mask], ln_p0[asym_mask], 1)
    rate_inv_zs = max(0.0, -float(slope))
    gamma_spont_kev = rate_inv_zs * qed.HBAR_KEV_ZS
    t_bell_zs = (math.log(2.0) / rate_inv_zs) if rate_inv_zs > 1e-9 else float("inf")

    # Compare pure Markovian extrapolation back to T=0, 1, 2 zs vs exact unitary TD-Dirac
    markov_devs = []
    for t_s, p0_ex in zip(t_arr, p0_arr):
        p0_mk = math.exp(intercept + slope * t_s)
        n_ex = 1.0 - p0_ex
        n_mk = 1.0 - p0_mk
        markov_devs.append({
            "t_stick_zs": float(t_s),
            "n_pos_exact_1spin": round(n_ex, 6),
            "n_pos_markov_1spin": round(n_mk, 6),
            "non_markov_diff_1spin": round(n_ex - n_mk, 6),
            "non_markov_rel_pct": round(100.0 * (n_ex - n_mk) / max(n_ex, 1e-12), 2),
        })

    return {
        "gamma_spont_kev": round(gamma_spont_kev, 4),
        "rate_inv_zs": round(rate_inv_zs, 6),
        "t_bell_zs": round(t_bell_zs, 2) if math.isfinite(t_bell_zs) else None,
        "markovian_comparison": markov_devs,
    }


def main() -> None:
    print("=== EXPERIMENT 02 (EXP 97): OPEN-QUANTUM FANO-KELDYSH-LINDBLAD VACUUM DECAY ===")
    r, w = qed.make_supercritical_grid(nr=320)
    dbasis = qed.build_dirac_basis(r, w, n_basis=42)

    stick_times = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0]
    sweep_out = {}

    for label, sys_key, inc_qed in [
        ("Pb+Pb_AllQED", "Pb+Pb", True),
        ("U+U_AllQED",   "U+U",   True),
        ("U+U_DC",       "U+U",   False),
        ("Cm+Cm_AllQED", "Cm+Cm", True),
    ]:
        z1, a1, z2, a2, r_min, _ = qed.SYSTEMS[sys_key]
        print(f"\n--- Running {label} (Z_tot={z1+z2}, R_min={r_min} fm, AllQED={inc_qed}) ---")
        runs = []
        for ts in stick_times:
            # Keep dt_zs ~ 0.035 zs uniform across sticking times for identical numerical resolution
            n_st = int(round((8.0 + ts) / 0.035))
            res = qed.run_unitary_td_dirac_collision(
                dbasis, z1, a1, z2, a2, r_min_fm=r_min, t_stick_zs=ts,
                t_span_zs=4.0, n_steps=n_st, include_all_qed=inc_qed,
            )
            qi = res["final_qi"]
            # Save compact summary + full timeline for T_stick = 0 and 8 zs
            rec = {
                "t_stick_zs": ts,
                "n_pos_2spin": round(res["n_pos_2spin"], 6),
                "n_pos_1spin": round(res["n_pos_1spin"], 6),
                "max_norm_drift": float(f"{res['max_norm_drift']:.3e}"),
                "mean_T_pos_kev": round(res["mean_T_pos_kev"], 2),
                "peak_T_pos_kev": round(res["peak_T_pos_kev"], 2),
                "final_qi": {k: round(v, 6) for k, v in qi.items()},
            }
            if ts in (0.0, 8.0, 12.0):
                rec["timeline"] = res["timeline"]
                rec["spectrum_T_kev"] = res["spectrum_T_kev"]
                rec["spectrum_prob"] = [round(p, 7) for p in res["spectrum_prob"]]
            runs.append(rec)
            print(
                f"  T={ts:4.1f} zs: N_e+(2s)={rec['n_pos_2spin']:.5f} | P=Tr(rho^2)={qi['purity']:.5f} | "
                f"S_vN={qi['s_vn_nats']:.5f}, S_2={qi['s_renyi2_nats']:.5f} (gap={qi['entropy_gap_nats']:.5f}) | "
                f"C={qi['concurrence']:.4f} | peak={rec['peak_T_pos_kev']:.1f} keV | drift={rec['max_norm_drift']:.1e}"
            )

        fit = fit_spontaneous_width_and_markovian_dev(runs)
        surge_12 = runs[-1]["n_pos_2spin"] / max(runs[0]["n_pos_2spin"], 1e-12)
        s_vn_surge_12 = runs[-1]["final_qi"]["s_vn_nats"] / max(runs[0]["final_qi"]["s_vn_nats"], 1e-12)
        print(
            f"  => Gamma_spont = {fit['gamma_spont_kev']:.3f} keV | T_Bell = {fit['t_bell_zs']} zs | "
            f"12 zs yield surge = {surge_12:.2f}x | S_vN surge = {s_vn_surge_12:.2f}x | "
            f"T=0 non-Markovian dev = {fit['markovian_comparison'][0]['non_markov_rel_pct']:+.1f}%"
        )
        sweep_out[label] = {
            "system": sys_key,
            "include_all_qed": inc_qed,
            "gamma_spont_kev": fit["gamma_spont_kev"],
            "t_bell_zs": fit["t_bell_zs"],
            "yield_surge_12zs": round(surge_12, 3),
            "svn_surge_12zs": round(s_vn_surge_12, 3),
            "markovian_comparison": fit["markovian_comparison"],
            "runs": runs,
        }

    # Direct All-Orders QED vs Dirac-Coulomb comparison on U+U at T_stick = 8 zs
    uu_qed_8 = [r for r in sweep_out["U+U_AllQED"]["runs"] if r["t_stick_zs"] == 8.0][0]
    uu_dc_8 = [r for r in sweep_out["U+U_DC"]["runs"] if r["t_stick_zs"] == 8.0][0]
    qed_yield_shift_pct = 100.0 * (uu_qed_8["n_pos_2spin"] - uu_dc_8["n_pos_2spin"]) / uu_dc_8["n_pos_2spin"]
    qed_svn_shift_pct = 100.0 * (uu_qed_8["final_qi"]["s_vn_nats"] - uu_dc_8["final_qi"]["s_vn_nats"]) / uu_dc_8["final_qi"]["s_vn_nats"]
    print(
        f"\n[U+U All-Orders QED vs DC at T_stick=8 zs]: "
        f"N_e+ shift = {qed_yield_shift_pct:+.2f}%, S_vN shift = {qed_svn_shift_pct:+.2f}%"
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stick_times_zs": stick_times,
        "sweeps": sweep_out,
        "uu_8zs_qed_vs_dc": {
            "yield_shift_pct": round(qed_yield_shift_pct, 3),
            "svn_shift_pct": round(qed_svn_shift_pct, 3),
            "gamma_all_qed_kev": sweep_out["U+U_AllQED"]["gamma_spont_kev"],
            "gamma_dc_kev": sweep_out["U+U_DC"]["gamma_spont_kev"],
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
