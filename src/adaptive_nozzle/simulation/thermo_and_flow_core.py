"""Thermochemistry tables, shared model dicts, gravity, and core 1D flow helpers."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
import sys
from typing import Any, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None


def _facade_module():
    """Return the live nozzle_sim_21_v4_evidence facade module when loaded."""
    mod = sys.modules.get("nozzle_sim_21_v4_evidence")
    if mod is not None and hasattr(mod, "NOZZLE_MODEL"):
        return mod
    for candidate in list(sys.modules.values()):
        fp = getattr(candidate, "__file__", None) or ""
        if fp.endswith("nozzle_sim_21_v4_evidence.py") and hasattr(candidate, "NOZZLE_MODEL"):
            return candidate
    import nozzle_sim_21_v4_evidence as _ns
    return _ns


G0 = 9.80665
SUMMERFIELD_RATIO_THRESHOLD = 0.35   # legacy static criterion (separationModel="summerfield"): Pe/Pa below which the flow separates
SCHMUCKER_A, SCHMUCKER_EXP = 1.88, -0.64   # Schmucker (1973): p_sep / p_a = (1.88 Ma_sep - 1)^(-0.64), Ma_sep = wall Mach number at separation
AREA_RATIO_EPS = 1 + 1e-9
MDOT_ACTIVE_FRACTION = 1e-6
EARTH_RADIUS_M = 6_371_000.0
# v21 FIX (gravity parity between backends). RocketPy (verified on 1.13.0) discretises a callable `gravity` over 0-80 km only (100 points, spline,
# constant extrapolation), so a flight above 80 km used g = 9.5649 m/s^2 FROZEN instead of the inverse-square g(h) that gravity_at() defines and the
# 1-DOF backend integrates (7.33 m/s^2 at 1000 km): the 6-DOF coast decelerated up to ~2.3 m/s^2 too hard and the primary apogee was understated by
# ~14%. True re-instates the documented model for RocketPy. False reproduces the v19/v20 6-DOF numbers bit-for-bit (regression use only).
RP_FULL_RANGE_GRAVITY = True
ATMOSPHERE_TABLE_TOP_M = 3_000_000.0   # top of the USSA-76 table handed to RocketPy: USSA-76 to 1000 km, exponential continuation above
TC_DEFAULT = 2860.0                # K; chamber temperature is PROPELLANT CHEMISTRY, fixed independent of any nozzle geometry
# ODE-solver settings (FIX 3). Module-level so the tolerance-convergence study can vary them.
RP_RTOL, RP_ATOL = 1e-6, 1e-6                    # RocketPy 6-DOF (LSODA); was 1e-3. Tolerance study: apogee error ~1 m at 1e-6 (~0.001%)
RP_MAX_TIME_STEPS = (0.1, 0.05)                 # RocketPy max_time_step attempts; was (0.2, 0.1)
ODE1D_RTOL, ODE1D_ATOL, ODE1D_MAX_STEP = 1e-8, 1e-8, 0.05   # 1-DOF (RK45); was 1e-4/1e-4/0.5 (~7 m apogee error), now < 0.1 m
NOZZLE_EXIT_TO_BODY_DIAMETER_MAX = 0.95   # the AR=ARmax exit must physically fit inside the airframe (geometry, not a tuning knob)
MISSION_MIN_ALTITUDE_M = 75_000.0  # mission altitude CHECKPOINT (first-stage-separation-class), per requirement
# v20 terminology: 75 km is a mission-altitude CHECKPOINT that the vehicle passes through, NOT a target it stops at
# (the flight is deliberately propagated to apogee). Three different altitudes are reported separately everywhere:
# the checkpoint crossing, the powered-burnout altitude and the apogee. Same value/same logic as MISSION_MIN_ALTITUDE_M.
MISSION_ALTITUDE_CHECKPOINT_M = MISSION_MIN_ALTITUDE_M
# v20 REPORTING-ONLY numerical floor for relative pressure mismatch |Pe-Pa|/max(Pa, P_min). It is a numerical/reporting
# device chosen only so the ratio stays finite as Pa -> 0; it has NO physical meaning and is not a nozzle-quality threshold.
PRESSURE_REPORTING_FLOOR_PA = 1000.0
# v20: documented tolerance used ONLY to raise a validation WARNING when the sizing (bookkeeping) impulse and the simulated
# motor impulse differ by more than this fraction. A warning is not a failure and nothing is rescaled to close the gap.
IMPULSE_SIZING_VS_SIMULATED_WARN_FRAC = 0.10
# v20: relative tolerance for the integral-consistency regression checks (I1 + I2 = I_total, F_bar = I/dt, ...)
REGRESSION_INTEGRAL_RTOL = 1e-9
P0_SEA_LEVEL = 101_325.0           # P0 in the governing law: standard sea-level pressure (Pa)


def sizing_isp(params: dict) -> float:
    """Return the explicit Isp used only to convert sizing impulse into propellant mass."""
    value = float(params.get("sizingIsp", params.get("isp", 230.0)))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("sizingIsp must be a finite positive number")
    return value


# =============================================================================
# SECTION 1 -- ISENTROPIC GAS RELATIONS  (verbatim from nozzle_sim_2.py)
# =============================================================================

def area_mach_relation(M: float, gamma: float) -> float:
    return (1.0 / M) * ((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M * M)) ** (
        (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )


def solve_exit_mach(area_ratio: float, gamma: float) -> float:
    """Bisection solve for supersonic exit Mach given area ratio Ae/At."""
    if area_ratio <= AREA_RATIO_EPS:
        return 1.0

    def f(M: float) -> float:
        return area_mach_relation(M, gamma) - area_ratio

    lo, hi = 1 + 1e-6, 50.0
    if f(lo) > 0:
        return 1.0
    f_hi = f(hi)
    guard = 0
    while f_hi < 0 and guard < 20:
        hi *= 2.0
        f_hi = f(hi)
        guard += 1
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-10:
            return mid
        if fm > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def isentropic_pressure_ratio(M: float, gamma: float) -> float:
    return (1.0 + 0.5 * (gamma - 1.0) * M * M) ** (-gamma / (gamma - 1.0))


def isentropic_temperature_ratio(M: float, gamma: float) -> float:
    return 1.0 / (1.0 + 0.5 * (gamma - 1.0) * M * M)


# =============================================================================
# THERMOCHEMISTRY (v12): RocketCEA 2-D lookup replaces the frozen constants gamma, R, Tc
# =============================================================================
# The static (gamma, R, Tc) triple is replaced by values interpolated from a table pre-computed ONCE (per process,
# with an on-disk cache) from NASA CEA via RocketCEA, over chamber pressure Pc and nozzle expansion ratio eps.
# CEA is never called inside the integration or Picard loops -- only scipy RectBivariateSpline lookups are.
#
# What is tabulated at each (Pc, eps) grid point (equilibrium / shifting-equilibrium CEA solution):
#     Tc      chamber temperature (K)                        [CEA, independent of eps]
#     c*      characteristic velocity (m/s)                  [CEA, independent of eps]
#     R_ch*Tc chamber gas energy R_chamber * Tc (J/kg)       [CEA chamber molecular weight]
#     gamma_e EFFECTIVE isentropic exponent: the value for which the script's isentropic area-Mach / pressure
#             relations give CEA's exit pressure ratio Pe/Pc at that eps
#     R_e     EFFECTIVE gas constant: the value for which Ve = sqrt(2 gamma_e/(gamma_e-1) R_e Tc (1-(Pe/Pc)^((g-1)/g)))
#             equals CEA's exit velocity  (Ve = g0*Isp_vac - (Pe/Pc) eps c*)
# (gamma_e, R_e) are therefore CALIBRATED equivalents, not raw CEA molecular properties: with them the existing
# isentropic nozzle equations reproduce CEA's equilibrium exit pressure, exit velocity and vacuum Isp at every grid
# point, so the thrust coefficient matches CEA while the rest of the code is unchanged. Between grid points the
# fields are bicubic splines in (ln Pc, ln eps).
# =============================================================================
CEA_PROPELLANT_CARD_DEFAULT = """
 name NH4CLO4(I)   wt%=68.0
 name AL(cr)   wt%=18.0
 name R-45(HTPB FROM_RPL_DATA) C 7.3165 H 10.3360 O 0.1063    wt%=14.00
 h,cal= 1200.0 t(k)=298.15 rho=0.9220
"""                                    # AP 68 / Al 18 / HTPB 14 composite (ASSUMED composition; override via params)
THERMO_PC_BAR_GRID = (0.5, 300.0, 16)      # (min, max, points), log-spaced
THERMO_EPS_GRID = (1.0, 200.0, 32)         # expansion ratio Ae/At, log-spaced (1 = throat)
_PSI_PER_BAR, _FT_TO_M, _RANKINE_TO_K, _RU = 14.5037738, 0.3048, 1.0 / 1.8, 8314.462618


class ThermoTable:
    """Bicubic-spline tables of the CEA-derived thermochemistry, indexed by (ln Pc[bar], ln eps)."""

    def __init__(self, ln_pc, ln_eps, fields: dict, card: str,
                 flow_model: str = "equilibrium", recombination_fraction: float = 1.0):
        from scipy.interpolate import RectBivariateSpline
        self.ln_pc, self.ln_eps, self.fields, self.card = ln_pc, ln_eps, fields, card
        self._sp = {k: RectBivariateSpline(ln_pc, ln_eps, v, kx=3, ky=3) for k, v in fields.items()}
        self.pc_min, self.pc_max = math.exp(ln_pc[0]) * 1e5, math.exp(ln_pc[-1]) * 1e5
        self.eps_max = math.exp(ln_eps[-1])
        self.pc_ref = 80.0e5                       # reference pressure for scalar (non-array) c* requests
        self.flow_model = str(flow_model).lower().strip()
        self.recombination_fraction = float(np.clip(recombination_fraction, 0.0, 1.0))

    def _x(self, Pc, eps):
        Pc = np.clip(np.asarray(Pc, dtype=float), self.pc_min, self.pc_max)
        eps = np.clip(np.asarray(eps, dtype=float), 1.0, self.eps_max)
        return np.log(Pc / 1e5), np.log(eps)

    def gamma(self, Pc, eps):
        v = self._sp["gamma"].ev(*self._x(Pc, eps))
        g_eq = float(np.clip(v, 1.02, 1.67)) if np.ndim(v) == 0 else np.clip(v, 1.02, 1.67)
        if self.flow_model in ("equilibrium", "shifting") and self.recombination_fraction >= 0.999999:
            return g_eq
        eps_val = np.maximum(np.asarray(eps, dtype=float), 1.0)
        g_frz = g_eq + 0.105 * (1.0 - (eps_val ** -0.32))
        f = self.recombination_fraction if self.flow_model in ("kinetic_recombination", "partial") else (0.0 if self.flow_model in ("frozen", "frozen_throat") else 1.0)
        g_eff = (1.0 - f) * g_frz + f * g_eq
        return float(np.clip(g_eff, 1.02, 1.67)) if np.ndim(g_eff) == 0 else np.clip(g_eff, 1.02, 1.67)

    def R(self, Pc, eps):
        v = self._sp["R"].ev(*self._x(Pc, eps))
        R_eq = float(v) if np.ndim(v) == 0 else v
        if self.flow_model in ("equilibrium", "shifting") and self.recombination_fraction >= 0.999999:
            return R_eq
        R_frz = getattr(pmc, "FROZEN_THROAT_GAS_CONST", 309.48)
        f = self.recombination_fraction if self.flow_model in ("kinetic_recombination", "partial") else (0.0 if self.flow_model in ("frozen", "frozen_throat") else 1.0)
        R_eff = (1.0 - f) * R_frz + f * R_eq
        return float(R_eff) if np.ndim(R_eff) == 0 else R_eff

    def Tc(self, Pc):
        v = self._sp["Tc"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def cstar(self, Pc):
        v = self._sp["cstar"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def rtc_chamber(self, Pc):
        v = self._sp["rtc"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def mu_chamber(self, Pc):
        """Chamber-gas dynamic viscosity [Pa s] from CEA transport properties."""
        v = self._sp["mu"].ev(*self._x(Pc, 1.0))
        return float(v) if np.ndim(v) == 0 else v

    def props(self, Pc, eps):
        """(gamma_e, R_e, Tc) at chamber pressure Pc [Pa] and expansion ratio eps."""
        return self.gamma(Pc, eps), self.R(Pc, eps), self.Tc(Pc)

    def ve_limit(self) -> float:
        """Largest isentropic limit sqrt(2 g/(g-1) R Tc) over the grid (a bound on any Ve the model can return)."""
        g, R, T = self.fields["gamma"], self.fields["R"], self.fields["Tc"]
        return float(np.max(np.sqrt(2.0 * g / (g - 1.0) * R * T)))


THERMO: Optional[ThermoTable] = None
_THERMO_CACHE: dict = {}


def build_thermo_table(card: Optional[str] = None,
                       pc_bar=THERMO_PC_BAR_GRID, eps_grid=THERMO_EPS_GRID,
                       flow_model: str = "equilibrium", recombination_fraction: float = 1.0) -> ThermoTable:
    """Pre-computation step: query RocketCEA over the (Pc, eps) grid and fit the equivalent (gamma_e, R_e). Cached
    in memory and on disk (keyed by the propellant card and grid), so CEA is queried once per machine."""
    import hashlib
    import os
    import tempfile

    from scipy.optimize import brentq
    card = card or CEA_PROPELLANT_CARD_DEFAULT
    key = hashlib.md5((card + repr(pc_bar) + repr(eps_grid)).encode()).hexdigest()[:16]
    if key in _THERMO_CACHE:
        table = _THERMO_CACHE[key]
        table.flow_model = str(flow_model).lower().strip()
        table.recombination_fraction = float(np.clip(recombination_fraction, 0.0, 1.0))
        return table
    ln_pc = np.linspace(math.log(pc_bar[0]), math.log(pc_bar[1]), pc_bar[2])
    ln_eps = np.linspace(math.log(eps_grid[0]), math.log(eps_grid[1]), eps_grid[2])
    path = os.path.join(tempfile.gettempdir(), f"nozzle_sim_cea_grid_{key}.npz")
    fields = None
    if os.path.exists(path):
        try:
            z = np.load(path)
            fields = {k: z[k] for k in ("gamma", "R", "Tc", "cstar", "rtc", "mu")}
        except Exception:
            fields = None
    if fields is None:
        try:
            from rocketcea.cea_obj import CEA_Obj, add_new_propellant
        except Exception as exc:
            raise ImportError("thermoModel='cea' needs the RocketCEA package (pip install rocketcea; on Linux it "
                              "compiles a Fortran core and needs gfortran). Set thermoModel='frozen' to use the old "
                              "constant gamma/R/Tc instead.") from exc
        pname = f"SIM_PROP_{key}"
        add_new_propellant(pname, card)
        cea = CEA_Obj(propName=pname)
        npc, neps = len(ln_pc), len(ln_eps)
        gam, Reff, Tcm, cst, rtc, muc = (np.zeros((npc, neps)) for _ in range(6))
        for i, lp in enumerate(ln_pc):
            pc_bar_i = math.exp(lp)
            psia = pc_bar_i * _PSI_PER_BAR
            for j, le in enumerate(ln_eps):
                eps = math.exp(le)
                ivac, cstar_fts, tc_r = cea.get_IvacCstrTc(Pc=psia, eps=eps)
                pcope = float(cea.get_PcOvPe(Pc=psia, eps=eps))
                mw_ch, _g_ch = cea.get_Chamber_MolWt_gamma(Pc=psia, eps=eps)
                _cp_c, visc_mp, _k_c, _pr_c = cea.get_Chamber_Transport(Pc=psia, eps=eps)     # chamber viscosity [millipoise]
                cstar_ms, Tc_k = float(cstar_fts) * _FT_TO_M, float(tc_r) * _RANKINE_TO_K
                pe_pc = 1.0 / pcope
                ve = G0 * float(ivac) - pe_pc * eps * cstar_ms          # CEA exit velocity
                def _pe_residual(g: float, _eps: float = eps, _pe_pc: float = pe_pc) -> float:
                    m = 1.0 if _eps <= 1.0 + 1e-9 else solve_exit_mach(_eps, g)
                    return isentropic_pressure_ratio(m, g) - _pe_pc
                try:
                    g_eff = brentq(_pe_residual, 1.01, 1.67, xtol=1e-10)
                except ValueError:
                    g_eff = 1.15
                term = 1.0 - pe_pc ** ((g_eff - 1.0) / g_eff)
                R_eff = ve * ve / (2.0 * g_eff / (g_eff - 1.0) * Tc_k * term)
                gam[i, j], Reff[i, j], Tcm[i, j], cst[i, j] = g_eff, R_eff, Tc_k, cstar_ms
                rtc[i, j] = (_RU / float(mw_ch)) * Tc_k
                muc[i, j] = float(visc_mp) * 1.0e-4                    # millipoise -> Pa s
        fields = {"gamma": gam, "R": Reff, "Tc": Tcm, "cstar": cst, "rtc": rtc, "mu": muc}
        try:
            np.savez(path, **fields)
        except Exception as exc:
            warnings.warn(f"CEA spline disk cache write skipped ({path}): {exc}", RuntimeWarning, stacklevel=2)
    table = ThermoTable(ln_pc, ln_eps, fields, card, flow_model=flow_model, recombination_fraction=recombination_fraction)
    _THERMO_CACHE[key] = table
    return table


def configure_thermo(params: dict) -> None:
    """thermoModel = 'cea' (default; RocketCEA grid + RectBivariateSpline) | 'frozen' (constant gamma/R/Tc).
    flowChemistryModel = 'equilibrium' (default; shifting CEA equilibrium) | 'frozen_throat' (frozen at throat) | 'kinetic_recombination' (Bray criterion partial recombination).
    """
    global THERMO
    model = params.get("thermoModel", "cea")
    if model == "frozen" and "flowChemistryModel" not in params:
        THERMO = None
    elif model == "cea" or "flowChemistryModel" in params:
        flow_chem = str(params.get("flowChemistryModel", "equilibrium")).lower().strip()
        recomb_frac = float(params.get("recombinationFraction", 1.0 if flow_chem in ("equilibrium", "shifting") else (0.0 if flow_chem in ("frozen", "frozen_throat") else 0.85)))
        THERMO = build_thermo_table(params.get("thermoPropellantCard"), flow_model=flow_chem, recombination_fraction=recomb_frac)
        THERMO.flow_model = flow_chem
        THERMO.recombination_fraction = recomb_frac
    else:
        raise ValueError("thermoModel must be 'cea' or 'frozen'")


def compute_characteristic_velocity(gamma: float, R: float, Tc: float, Pc: Optional[float] = None) -> float:
    """c* = sqrt(R Tc)/Gamma(gamma). With the CEA thermochemistry active it is interpolated from the pre-computed grid
    at chamber pressure `Pc` (default: the reference design pressure) and the arguments are ignored."""
    if THERMO is not None:
        return float(THERMO.cstar(THERMO.pc_ref if Pc is None else Pc))
    gamma_term = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    return math.sqrt(R * Tc) / gamma_term


def compute_chamber_pressure_from_mdot(mdot: np.ndarray, At, c_star: float) -> np.ndarray:
    mdot_arr = np.asarray(mdot, dtype=np.float64)
    At_arr = np.asarray(At, dtype=np.float64)
    if At_arr.ndim == 0:
        At_arr = np.full(len(mdot_arr), float(At), dtype=np.float64)
    elif len(At_arr) != len(mdot_arr):
        At_arr = np.full(len(mdot_arr), float(At_arr[0]), dtype=np.float64)
    Pc = np.array([(m * c_star) / max(At_arr[i], 1e-12) for i, m in enumerate(mdot_arr)], dtype=np.float64)
    if THERMO is not None:
        # Pc = mdot c*(Pc) / At is implicit in Pc (c* depends weakly on Pc): 4 fixed-point passes on the spline table
        for _ in range(4):
            Pc = mdot_arr * THERMO.cstar(np.maximum(Pc, 1.0)) / np.maximum(At_arr, 1e-12)
    return Pc


def compute_baseline_chamber_conditions(Ae0: float, At: float, mdot_ref: float, c_star: float, gamma: float):
    AR0 = max(Ae0 / At, AREA_RATIO_EPS)
    Pc0 = (mdot_ref * c_star) / At
    if THERMO is not None:
        Pc0 = float(compute_chamber_pressure_from_mdot(np.array([mdot_ref]), At, c_star)[0])
        gamma = THERMO.gamma(Pc0, AR0)
    Me0 = solve_exit_mach(AR0, gamma)
    Pe0 = Pc0 * isentropic_pressure_ratio(Me0, gamma)
    return {"Pc0": Pc0, "Me0": Me0, "Pe0": Pe0}


def schmucker_ratio(M):
    """Schmucker separation criterion: incipient-separation wall pressure over ambient,
    p_sep/p_a = (1.88 Ma_sep - 1)^(-0.64), with Ma_sep the local wall Mach number at the separation station.
    Unlike Summerfield's fixed 0.35 it demands a lower wall pressure the higher the local Mach number (0.52 at Ma 2,
    0.37 at Ma 3, 0.26 at Ma 5). It contains no explicit gamma: gamma (here the effective CEA gamma) and the chamber
    pressure enter through the isentropic wall pressure p_w(M) = Pc * pr(M, gamma) that it is compared with."""
    M = np.maximum(np.asarray(M, dtype=np.float64), 1.0)
    return (SCHMUCKER_A * M - 1.0) ** SCHMUCKER_EXP


def find_schmucker_station(Pc: float, Pa: float, ar_e: float, m_e: float, gamma: float, R: float, Tc: float):
    """Separation station of an over-expanded bell under the Schmucker criterion. Solves, on the supersonic branch
    1 <= M_s <= M_e,
            Pc * pr(M_s, gamma) / Pa  =  (1.88 M_s - 1)^(-0.64)
    (wall pressure from the attached isentropic solution = Schmucker separation pressure). Returns
    (M_s, AR_s, gamma_s, R_s, Tc_s). The bell is truncated at AR_s: 1 <= AR_s <= AR_exit is enforced, and if the
    criterion is already violated at the throat (Pc/Pa too low) the station is the throat (M_s = 1, AR_s = 1). With the
    CEA table the effective gamma/R are re-evaluated at the station's own expansion ratio (2 passes)."""
    from scipy.optimize import brentq
    g_i, R_i, T_i = gamma, R, Tc
    M_s, ar_s = m_e, ar_e
    for _ in range(3 if THERMO is not None else 1):
        def _schmucker_res(M: float, _g: float = g_i) -> float:
            return Pc * isentropic_pressure_ratio(M, _g) / Pa - float(schmucker_ratio(M))
        if _schmucker_res(1.0) <= 0.0:
            M_s = 1.0                                   # criterion violated even at the throat
        elif _schmucker_res(m_e) >= 0.0:
            M_s = m_e                                   # attached at this station (numerical edge)
        else:
            M_s = brentq(_schmucker_res, 1.0, m_e, xtol=1e-12)
        ar_s = min(max(area_mach_relation(M_s, g_i), 1.0), ar_e)
        if THERMO is None:
            break
        g_i, R_i, T_i = THERMO.props(Pc, ar_s)
    return M_s, ar_s, g_i, R_i, T_i


# =============================================================================
# SECTION 3 -- THRUST CURVE  (verbatim from nozzle_sim_2.py)
# =============================================================================

# =============================================================================
# SOLID MOTOR INTERNAL BALLISTICS (v11): BATES grains + r_b = a * Pc^n
# =============================================================================
# Replaces the prescribed trapezoidal thrust curve when params["motorModel"] == "bates" (default). The motor is
# described by REAL design variables -- BATES grain geometry, propellant density, burn-rate law and throat area --
# and chamber pressure and mass flow FOLLOW from them (nothing here is a prescribed thrust curve):
#
#     burning area   A_b(x) = N * [ 2 pi r (L - 2x) + 2 pi (R^2 - r^2) ],   r = r0 + x   (core + both end faces burn,
#                                                                                     outer surface inhibited)
#     burn rate      dx/dt  = a * Pc^n                                       (Saint-Robert / Vieille law)
#     gas generated  mdot_gen = rho_p * A_b * dx/dt
#     nozzle flow    mdot_out = Pc * At / c*                                 (choked; c* from the fixed Tc, gamma, R)
#     chamber mass   dPc/dt = (R Tc / Vc) * (mdot_gen - mdot_out) - (Pc / Vc) * dVc/dt,   dVc/dt = A_b * dx/dt
#
# Quasi-steady, Pc = (rho_p a c* A_b / At)^(1/(1-n)), so Pc and mdot depend on A_b/At (Kn) exactly as in a real motor;
# the lumped-volume ODE additionally gives a physical ignition transient (from the igniter pressure) and a tail-off
# after web burnout (chamber blowdown, time constant Vc c* / (R Tc At)). The nominal thrust curve handed to the
# nozzle model is F_nom(t) = mdot_out(t) * (isp g0), i.e. exactly the mdot(t) and Pc(t) = mdot c*/At the rest of the
# script already derives from it. RocketPy receives the same grains through SolidMotor (see build_rocketpy_rocket).
#
# Propellant defaults are ASSUMPTIONS. A long burn in a 0.35 m case needs a SLOW propellant: web = r_b * t_burn must
# fit in the case radius, so an 80 s burn needs r_b ~ 1.5 mm/s at ~7.5 MPa. Standard APCP (~7 mm/s at 7 MPa)
# would limit the burn to ~20 s in this case; `bates_design` raises MotorInfeasible if the web cannot fit.
# =============================================================================
class MotorInfeasible(ValueError):
    """Requested burn cannot be realised by a BATES grain inside the motor case (web too thick / core too small)."""


_MOTOR_DEFAULTS: dict[str, Any] = {"model": "bates", "rho_p": 1750.0, "a": 5.9e-6, "n": 0.35, "r0_min": 0.02, "igniter_pa": 1.2e6,
                   "plenum_m": 0.15, "wall_m": 0.012, "grain_sep_m": 0.006, "max_grains": 14,
                   "At": 0.0008, "Tc": 2860.0, "gamma": 1.2, "gasConst": 300.0, "diameter": 0.35, "isp": 230.0,
                   "fixed_N": None,   # motorGrainCount pins the BATES grain count explicitly (None = optimal evaluation)
                   # ── Phase-2 efficiency factors (default 1.0 = ideal; do not derate until independently justified) ──
                   "divergence_loss": 1.0,      # η_div: nozzle divergence-angle correction (= (1+cos θ)/2 for a cone; <1 for finite half-angle θ)
                   "two_phase_flow_loss": 1.0,  # η_tp:  two-phase-flow penalty from condensed-phase alumina particles
                   "combustion_efficiency": 1.0, # η_c:  ratio of actual c* to theoretical c* (combustion completeness)
                   # ── Priority 6: Ballistics Refinements (Erosive Burning & Temperature Sensitivity) ──
                   "couple_erosive_burning": False, # Lenoir-Robillard erosive burn rate coupling
                   "propellant_temperature_k": 294.15, # Initial propellant temperature (ref = 294.15 K)
                   "sigma_p": 0.0020,               # Temperature sensitivity coefficient d(ln r)/dT0 [1/K]
                   "alpha_erosive": 6.0e-7,          # Lenoir-Robillard alpha [m^2.6 / (s^0.2 * kg^0.8)] (5% to 8% spike)
                   "beta_erosive": 85.0,             # Lenoir-Robillard beta transpiration damping parameter
                   "g_crit_erosive": 180.0}          # G_crit threshold [kg/(m^2*s)]
MOTOR_MODEL: dict[str, Any] = dict(_MOTOR_DEFAULTS)
_MOTOR_KEYMAP = {"motorModel": "model", "propellantDensity": "rho_p", "burnRateA": "a", "burnRateN": "n",
                 "coreRadiusMinM": "r0_min", "igniterPressurePa": "igniter_pa", "motorPlenumLengthM": "plenum_m",
                 "caseWallThicknessM": "wall_m", "grainSeparationM": "grain_sep_m",
                 "At": "At", "Tc": "Tc", "gamma": "gamma", "gasConst": "gasConst", "diameter": "diameter", "isp": "isp",
                 "motorGrainCount": "fixed_N",
                 # Phase-2 efficiency params (param-dict key → MOTOR_MODEL key)
                 "nozzleDivergenceLoss": "divergence_loss",
                 "twoPhaseFlowLoss": "two_phase_flow_loss",
                 "combustionEfficiency": "combustion_efficiency",
                 # Priority 6 ballistics parameters
                 "coupleErosiveBurning": "couple_erosive_burning",
                 "propellantTemperatureK": "propellant_temperature_k",
                 "propellantTempK": "propellant_temperature_k",
                 "sigmaP": "sigma_p",
                 "alphaErosive": "alpha_erosive",
                 "betaErosive": "beta_erosive",
                 "GcritErosive": "g_crit_erosive"}
_BATES_CACHE: dict = {}


THRUST_GRID_DT_S = 0.1   # maximum time step of the thrust/mass-flow/Pc/area grid; the grid SCALES with burn time
THRUST_RISE_S, THRUST_FALL_S = 6.0, 9.0   # ignition ramp / tail-off durations: set by igniter and grain, NOT by burn time
                          # from a sea-level launch (denser low-altitude air
                          # means a longer climb/coast than the 10 km-AGL case).
                          # Keep this generous -- see docstring point 7: a
                          # tight max_time can cause RocketPy's apogee-event
                          # detection to silently fail even when the real
                          # apogee occurs well within a shorter window.


def gravity_at(h_asl: float, model: str = "inverse_square") -> float:
    """Inverse-square gravity, g(h) = g0 * (Re / (Re + h))^2. Shared by the 1-DOF solver AND RocketPy so
    both backends use one gravity model. (RocketPy's own gravity function was frozen at its 80 km value
    above 80 km -- 9.54 m/s^2 -- which would understate apogee by several percent on a 300+ km flight.)"""
    if hasattr(pmc, "compute_newtonian_gravity"):
        return float(pmc.compute_newtonian_gravity(h_asl, model=model, r_earth=EARTH_RADIUS_M, g0=G0))
    if model == "constant_g0":
        return float(G0)
    return G0 * (EARTH_RADIUS_M / (EARTH_RADIUS_M + max(float(h_asl), 0.0))) ** 2
