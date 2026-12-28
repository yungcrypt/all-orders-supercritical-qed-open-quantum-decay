"""Automated 14-test verification suite for Paper XI:
All-Orders Non-Perturbative Strong-Field QED & Open-Quantum Supercritical Vacuum Decay."""

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import all_orders_supercritical_qed as qed  # noqa: E402

RES = ROOT / "results"


class TestPaper11AllOrdersSupercriticalQED(unittest.TestCase):
    def test_01_single_ion_u91_and_au78_qed_benchmarks(self) -> None:
        d = json.loads((RES / "01_all_orders_qed_diving_and_cancellation.json").read_text())
        by_ion = {x["ion"]: x for x in d["single_ion_qed_benchmarks"]}
        u = by_ion["U^91+"]
        au = by_ion["Au^78+"]
        self.assertAlmostEqual(u["dUeh_ev"], -93.6, delta=2.0)
        self.assertAlmostEqual(u["dWK_ev"], 4.4, delta=0.5)
        self.assertAlmostEqual(u["dSE_ev"], 355.0, delta=25.0)
        self.assertAlmostEqual(au["dAll_QED_ev"], 164.5, delta=8.0)

    def test_02_soff_greiner_cancellation_across_all_supercritical_systems(self) -> None:
        d = json.loads((RES / "01_all_orders_qed_diving_and_cancellation.json").read_text())
        for row in d["five_system_all_orders_qed"]:
            if row["Z_tot"] >= 180:
                self.assertGreater(row["rcr_all_qed_fm"], 20.0)
                self.assertLess(row["dE_ueh_kev"], -10.0)
                self.assertGreater(row["dE_wk_kev"], 0.2)
                self.assertGreater(row["dE_se_kev"], 7.0)
                self.assertGreater(row["soff_greiner_cancel_frac"], 0.65)
                self.assertLess(row["soff_greiner_cancel_frac"], 0.90)

    def test_03_pb_pb_remains_subcritical_under_all_orders_qed(self) -> None:
        d = json.loads((RES / "01_all_orders_qed_diving_and_cancellation.json").read_text())
        pb = [x for x in d["five_system_all_orders_qed"] if x["system"] == "Pb+Pb"][0]
        self.assertEqual(pb["rcr_dc_fm"], 0.0)
        self.assertEqual(pb["rcr_all_qed_fm"], 0.0)

    def test_04_local_euler_heisenberg_fails_sign_test_vs_nonlocal_qed(self) -> None:
        d = json.loads((RES / "01_all_orders_qed_diving_and_cancellation.json").read_text())
        self.assertGreater(d["local_eh_breakdown_diagnostic_kev"], 5.0)

    def test_05_born_infeld_quenches_diving_below_500_es_and_recovers_above_5000_es(self) -> None:
        d = json.loads((RES / "01_all_orders_qed_diving_and_cancellation.json").read_text())
        bi = {x["b_over_es"]: x for x in d["uu_born_infeld_sweep"]}
        self.assertEqual(bi[500.0]["T_pos_kev"], 0.0)
        self.assertGreater(bi[10000.0]["T_pos_kev"], 270.0)

    def test_06_reduced_vacancy_entanglement_exact_bell_identities(self) -> None:
        qi_half = qed.reduced_vacancy_entanglement_metrics(0.5)
        self.assertAlmostEqual(qi_half["purity"], 0.5, places=12)
        self.assertAlmostEqual(qi_half["s_vn_nats"], math.log(2.0), places=12)
        self.assertAlmostEqual(qi_half["s_renyi2_nats"], math.log(2.0), places=12)
        self.assertAlmostEqual(qi_half["concurrence"], 1.0, places=12)

    def test_07_exp02_machine_unitarity_across_all_td_dirac_runs(self) -> None:
        d = json.loads((RES / "02_open_quantum_fano_keldysh_vacuum_decay.json").read_text())
        for sw in d["sweeps"].values():
            for r in sw["runs"]:
                self.assertLess(r["max_norm_drift"], 5.0e-13)

    def test_08_exp02_sticking_surge_and_purity_collapse_uu_and_cmcm_vs_pbpb(self) -> None:
        d = json.loads((RES / "02_open_quantum_fano_keldysh_vacuum_decay.json").read_text())
        pb = d["sweeps"]["Pb+Pb_AllQED"]
        uu = d["sweeps"]["U+U_AllQED"]
        cm = d["sweeps"]["Cm+Cm_AllQED"]
        self.assertLess(pb["yield_surge_12zs"], 1.5)
        self.assertGreater(uu["yield_surge_12zs"], 5.0)
        self.assertGreater(cm["yield_surge_12zs"], 8.0)
        self.assertGreater(uu["gamma_spont_kev"], 1.0)
        self.assertGreater(cm["gamma_spont_kev"], 5.0)
        self.assertLess(cm["runs"][-1]["final_qi"]["purity"], 0.78)
        self.assertGreater(cm["runs"][-1]["final_qi"]["concurrence"], 0.65)

    def test_09_exp02_all_orders_qed_boosts_uu_yield_and_entanglement(self) -> None:
        d = json.loads((RES / "02_open_quantum_fano_keldysh_vacuum_decay.json").read_text())
        comp = d["uu_8zs_qed_vs_dc"]
        self.assertGreater(comp["yield_shift_pct"], 1.0)
        self.assertGreater(comp["svn_shift_pct"], 1.0)

    def test_10_exp03_born_infeld_bounds_and_lhc_hierarchy(self) -> None:
        d = json.loads((RES / "03_multi_facility_exclusion_map.json").read_text())
        sa = {x["facility"]: x for x in d["sector_a_born_infeld_facilities"]}
        b_uu_1k = sa["FAIR U+U (dT_e+ = 1 keV)"]["b_min_over_es"]
        b_cm_1k = sa["FAIR Cm+Cm (dT_e+ = 1 keV)"]["b_min_over_es"]
        self.assertGreater(b_uu_1k, 1.0e4)
        self.assertGreater(b_cm_1k, 1.0e4)

    def test_11_exp03_x17_sub_kev_and_king_plot_dominance(self) -> None:
        d = json.loads((RES / "03_multi_facility_exclusion_map.json").read_text())
        x17 = d["x17_summary"]
        self.assertGreater(x17["cmcm_over_king_ratio"], 50.0)
        self.assertLess(abs(x17["uu_x17_shift_ev_at_1e7"]), 100.0)

    def test_12_exp04_basis_and_timestep_convergence(self) -> None:
        d = json.loads((RES / "04_convergence_and_referee_audits.json").read_text())
        self.assertLess(d["audit1_basis_convergence"]["dR_44_to_60_fm"], 0.05)
        self.assertLess(d["audit1_basis_convergence"]["dT_44_to_60_kev"], 2.0)
        self.assertGreater(d["audit2_timestep_convergence"]["error_drop_ratio"], 2.5)
        self.assertLess(d["audit2_timestep_convergence"]["max_norm_drift"], 5.0e-13)

    def test_13_exp04_qed_systematics_preserve_cancellation_and_diving(self) -> None:
        d = json.loads((RES / "04_convergence_and_referee_audits.json").read_text())
        for row in d["audit3_qed_systematics_band"]:
            self.assertGreater(row["cancel_frac"], 0.55)
            self.assertLess(row["cancel_frac"], 0.98)
            self.assertGreater(row["T_pos_kev"], 260.0)

    def test_14_vector_pdf_figures_exist_and_nonempty(self) -> None:
        for fn in (
            "fig1_all_orders_qed_cancellation_and_bi.pdf",
            "fig2_open_quantum_purity_entanglement_sticking.pdf",
            "fig3_multi_facility_exclusion_map.pdf",
        ):
            p = ROOT / "paper" / fn
            self.assertTrue(p.exists(), f"Missing {fn}")
            self.assertGreater(p.stat().st_size, 1500)


if __name__ == "__main__":
    unittest.main()
