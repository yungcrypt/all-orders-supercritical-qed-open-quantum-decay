# All-Orders Non-Perturbative Strong-Field QED & Open-Quantum Supercritical Vacuum Decay (Paper XI)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, *Independent Theoretical Physics Research*)  
**Manuscript:** [Paper11_All_Orders_Supercritical_QED_Open_Quantum_Decay.pdf](paper/Paper11_All_Orders_Supercritical_QED_Open_Quantum_Decay.pdf)

Self-contained Python codebase, all-orders finite-nucleus two-center Dirac + QED engine, machine-unitary Crank–Nicolson TD-Dirac open-quantum vacuum-decay solver, vector PDF figures, REVTeX 4.2 manuscript, and 14-test automated verification suite for **Paper XI**.

## Headline Results
1. **All-Orders Strong-Field QED & Soff–Greiner Cancellation (`experiments/01`):**
   - Benchmarked on single-ion `Au^78+` (`+162.0` vs. `+164.5 eV`, `1.5%`) and `U^91+` (`Ueh = -93.90`, `WK = +4.41`, `SE = +334.94 eV`) against Yerokhin & Shabaev (2015).
   - Across `Pb+Pb`, `Th+Th`, `U+U`, `U+Cm`, `Cm+Cm` (`E_pk ~ 1000 E_S`), repulsive Wichmann–Kroll (`+0.23–0.49 keV`) and radiative self-energy (`+4.81–10.14 keV`) cancel **`70.7%–79.1%`** of attractive Uehling polarization (`-6.38` to `-15.05 keV`), leaving a modest net diving shift (`U+U`: `-3.20 keV`, `+0.211 fm`; `59.5%–89.8%` under `±20%` systematics) while proving naive local Euler–Heisenberg fails with the wrong sign (`+14.97` vs. `-12.18 keV`).
2. **Open-Quantum Fano–Keldysh Vacuum-Decay Purity & Entanglement (`experiments/02`):**
   - Exact machine-unitary Crank–Nicolson TD-Dirac evolution (`norm drift <= 1.3e-13`, `3.60×` $O(\Delta t^2)$ error drop) tracks reduced $1s\sigma_g$ purity $\mathcal{P}=\mathrm{Tr}(\hat{\rho}_{1s}^2)$, von Neumann & Rényi-2 $e^+e^-$ entanglement entropies, and Wootters Bell-pair concurrence across $T_{\mathrm{stick}} \in [0, 12]\;\mathrm{zs}$:
     - **Pb+Pb (subcritical):** stays pure (`P = 0.99983`, `Gamma_spont = 0.000 keV`).
     - **U+U (`Gamma_spont = 1.554 keV`, `T_Bell = 293.5 zs`):** `6.41×` yield surge, `4.50×` $S_{\mathrm{vN}}$ surge (`0.1437 nats`, `P = 0.9369`, `C = 0.355`), with **`+2.89%`** all-orders QED yield boost (`+2.28%` $S_{\mathrm{vN}}$).
     - **Cm+Cm (`Gamma_spont = 8.675 keV`, `T_Bell = 52.6 zs`):** `9.88×` yield surge (`0.3091`, `1,818×` Pb+Pb), purity collapses to **`0.7387`**, $S_{\mathrm{vN}} = \mathbf{0.4305\;\mathrm{nats}}$ (`62.1%` of $\ln 2$), Bell concurrence **`C = 0.7229`**, and **`+44.0%`** short-time non-Markovian Gamow-edge deviation.
3. **Unified Multi-Facility Exclusion Map (`experiments/03` & `04`):**
   - **Causal Born–Infeld:** GSI ESR `U^91+` (`b > 6,768 E_S`, `Lambda_BI > 76.4 MeV`), FAIR `U+U` `1 keV` (`b > 16,942 E_S`, `120.8 MeV`), FAIR `Cm+Cm` `1 keV` (`b > 18,758 E_S`, `127.2 MeV`) in the unique static $q^2 \approx 0, E \sim 1000\,E_S$ regime—contrasted honestly against LHC Pb–Pb light-by-light (`Lambda_BI >= 100 GeV` for high-$q^2$ photons), LUXE, and SLAC E-320.
   - **Light Yukawa / ATOMKI X17 (`16.7 MeV`):** Paper III `Ca+` optical-clock King plots beat FAIR `1 keV` positron spectroscopy by `> 5×10^4×`; at `|alpha_5| = 1e-7`, X17 shifts `U+U`/`Cm+Cm` by only **`+0.13–0.16 eV`**.

## Quick Verification
```bash
./scripts/run.sh --test     # Run all 14 automated verification tests (~0.02 s)
./scripts/run.sh --figures  # Regenerate all 3 vector PDF figures
./scripts/run.sh --all      # Re-run all 4 QED experiments + figures + 14 tests
```
