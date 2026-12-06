# Adaptive Sliding-Petal Rocket Nozzle — Simulation & Analysis

A high-fidelity 1-DOF / RocketPy 6-DOF flight-mechanics and multidisciplinary simulation suite comparing a **fixed-geometry bell nozzle** against a **3-sliding-petal adaptive nozzle** engineered for continuous sea-level-to-vacuum altitude compensation.

> **Evidence Scope (TRL 2–3 Conceptual Trade Study):** All results below are simulation predictions under published NASA/AIAA models (RocketCEA equilibrium, Rao TOP parabolic contour, Van Driest II friction, Hermsen two-phase lag, Schmucker separation, Hoerner/NASA SP-8061 base bleed, RL10 double-finger seals, USSA-76 atmosphere). No experimental hardware test data exist in this repository (`Stage-1 Gate = NOT_DEMONSTRATED`; physical Stages `S2–S9` require CAD/CFD/FEA/datasheets/hot-fire tests).

---

## Authoritative Configuration (`AUTHORITATIVE_MISSION_PRESET`)

| Subsystem / Parameter | Authoritative Specification | Heritage Reference |
| --- | --- | --- |
| **Nozzle Architecture** | 3 axially-sliding translational petals (`AR0 = 15.13` → `ARmax = 75.0`) | Zero-hinge linear ball-screw |
| **Bell Contour** | 80% Rao TOP parabolic (`λ = 0.9920`) on both fixed and adaptive | Rao (1958) / NASA SP-8120 |
| **Drivetrain** | Single master BLDC motor + synchronous Kevlar cogged belt (`4.320 kg`, 24 components) | Pratt & Whitney RL10B-2 CCNE |
| **Thermal Protection** | Radiative 2.2 mm 3D C/C–ZrC shell + 3.0 mm Pyrogel 2250 standoffs (`8.00 kg/m²`) | NASA NTRS / RL10B-2 Novoltex® |
| **Inter-Petal Sealing** | Staggered dual-stage double finger seals (`0.035 mm` gap, `Cd = 0.42`, 6 seams) | NASA/TM-2003-212388 & SP-8076 |
| **Propellant & Core** | AP 68 / Al 18 / HTPB 14 (`243.15 kg`, `47.39 s` burn), `60.0 kg` core dry | RocketCEA equilibrium grid |
| **Internal Flow Losses** | Symmetric Van Driest II BL, TN D-1111 δ*, Hermsen dynamic two-phase (`η = 0.9705`), Schmucker separation | NASA TN D-1111, AFAL-TR-87-038 |
| **External Aero & Gravity** | Powered plume base bleed vs. geometric unpowered coast drag split; inverse-square $g(r)$ | NASA SP-8061 / Hoerner Eq. 10-22 |

---

## Synchronized Mission & UQ Results

- **Primary Trajectory (`rocketpy_6dof` / `rocketpy_6dof`):**
  - Fixed baseline (`AR = 15.13`): **`933.65 km`** apogee (`715,738 N·s`, effective $I_{\text{sp}}$ `300.17 s`)
  - Adaptive 3-petal (`AR = 15.13 → 75.0`): **`995.41 km`** apogee (`745,468 N·s`, effective $I_{\text{sp}}$ `312.63 s`)
  - **Net Adaptive Advantage:** **`+61.77 km` (`+6.62%`)**, staying strictly within the USSA-76 1,000 km atmosphere ceiling (`Atmosphere validity: PASS`)
  - **Seal & Hardware Accounting:** `0.0156%` mean RL10 double-finger blow-by (`4.320 kg` bottom-up mechanism mass included in adaptive dry mass)
- **ASME V&V 20-2009 Grid Convergence (`dt = 0.04, 0.02, 0.01 s` RK4):**
  - Fixed GCI = `0.0001%`, Adaptive GCI = `0.0001%`, Net Gain GCI = `0.0001%` (`PASS`)
- **Stratified Latin Hypercube UQ (`N = 48` samples across $C_d$, $\rho$, $m_{\text{mech}}$, gap, $\mu_{\text{rail}}$, $\eta_{2\phi}$, $\dot{q}$, $c^*$):**
  - Net apogee gain 90% CI (`p05`–`p95`): **`[+54.01, +72.28] km` (`[+5.85%, +7.49%]`)**
  - Probability adaptive outperforms fixed: **`100.0%`** | $P(\text{apogee} \le 1000\text{ km})$ = `54.2%`
  - Worst-case `p95` RL10 seal leak: `0.0212%` (< `0.10%`) | `p05` torque SF: `41.78` | `p95` rail bondline: `464.4 K` (< `550 K`)
- **NASA-STD-7009A Assessment:** Verification & UQ mean level **`3.00 / 4.0`** | Physical Hardware Validation Level **`1 / 4.0`** (`G1.1–G1.3, G1.5–G1.10 COMPUTED_CONSISTENT`, `G1.4 FINDING`)

---

## Project Structure

### Core Modules
| File | Description |
| --- | --- |
| [`nozzle_sim_21_v4_evidence.py`](nozzle_sim_21_v4_evidence.py) | Coupled nozzle gasdynamics, Picard thrust/trajectory solver (1-DOF & RocketPy 6-DOF), checks & reporting. |
| [`primary_mission_config.py`](primary_mission_config.py) | Single source of truth for mission baselines, 24-component mass catalog, Rao bell, RL10B-2 belt, radiative TPS, and RL10 finger seals. |
| [`vv_uq_credibility.py`](vv_uq_credibility.py) | ASME V&V 20-2009 GCI, Latin Hypercube UQ, coupled thermal-structural rigor bridge, NASA-STD-7009 matrix, and doc sync. |
| [`adaptive_feasibility_gate.py`](adaptive_feasibility_gate.py) | Staged mechanical feasibility gate (`G1.1–G1.10` + `S2–S9` hardware gaps). |
| [`actuator_feasibility_corrected.py`](actuator_feasibility_corrected.py) | Linear ball-screw flight actuator using exact $dA_e/ds$ and live CEA $\gamma(P_c, AR)$. |
| [`thermal_seal_feasibility.py`](thermal_seal_feasibility.py) | Radiative C/C-ZrC + Pyrogel aerothermal & RL10 double-finger leakage feasibility. |
| [`mechanical_supplier_and_structural_rigor.py`](mechanical_supplier_and_structural_rigor.py) | Vacuum motor thermal, AGMA gear fatigue, ISO 3408 L10 ball screw, 3D stress tensor, RL10B-2 belt model. |
| [`advanced_3d_thermal_and_sealing_rigor.py`](advanced_3d_thermal_and_sealing_rigor.py) | 2D step-heating seam conduction & autogenous $\text{Al}_2\text{O}_3$ Ergun filtration. |
| [`comprehensive_vv_audit.py`](comprehensive_vv_audit.py) | Independent analytical limiting-case & V&V verification runner. |

### Verification Suites (`pytest`)
Latest verified baseline: **`150 passed, 1 skipped across tests/core/ (138 passed, 1 skipped) and Rao/gravity/TPS subsystem suites; 0 cycles across 18 src/adaptive_nozzle modules`** across V&V, UQ, GCI, Stage-1 gate, actuator kinematics, mass accounting, gasdynamics, thermal/sealing, and audit suites (`README.md` and `vv_uq_credibility_report.json` synced via `vv_uq_credibility.write_credibility_report_and_sync_readme`).

```bash
python -c "import nozzle_sim_21_v4_evidence as ns, vv_uq_credibility as vv; p=dict(ns.AUTHORITATIVE_MISSION_PRESET); r=ns.compare_nozzles(p); c=vv.evaluate_full_vv_uq_credibility(r,p); vv.write_credibility_report_and_sync_readme(r,p,c)"
pytest -v test_vv_uq_credibility.py test_propulsive_aero_rl10_seal_upgrade.py
```

---
*Auto-synchronized from live simulation results & SHA-256 provenance ledger.*
