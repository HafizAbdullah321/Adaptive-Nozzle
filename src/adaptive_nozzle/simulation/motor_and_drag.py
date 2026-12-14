"""BATES grain ballistics, thrust curves, supersonic/Newtonian drag, and Isp helpers."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
from typing import Any, Optional, cast

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation import thermo_and_flow_core as _thermo_core
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    _BATES_CACHE,
    _MOTOR_DEFAULTS,
    _MOTOR_KEYMAP,
    G0,
    MDOT_ACTIVE_FRACTION,
    MOTOR_MODEL,
    THRUST_FALL_S,
    THRUST_GRID_DT_S,
    THRUST_RISE_S,
    MotorInfeasible,
    compute_characteristic_velocity,
    sizing_isp,
)


def configure_motor_model(params: dict) -> None:
    new = dict(_MOTOR_DEFAULTS)
    for pk, mk in _MOTOR_KEYMAP.items():
        if params.get(pk) is not None:
            new[mk] = params[pk]
    new["isp"] = sizing_isp(params)
    if new["model"] not in ("bates", "prescribed_thrust"):
        raise ValueError("motorModel must be 'bates' or 'prescribed_thrust'")

    # Temperature sensitivity adjustment on Saint-Robert burn rate coefficient 'a' (P6)
    t0_k = float(new.get("propellant_temperature_k", 294.15))
    t_ref_k = 294.15
    sigma_p = float(new.get("sigma_p", 0.0020))
    if abs(t0_k - t_ref_k) > 1e-6:
        new["a"] = float(new["a"]) * math.exp(sigma_p * (t0_k - t_ref_k))

    _curr_key = tuple(sorted(MOTOR_MODEL.items()))
    _new_key = tuple(sorted(new.items()))
    if _new_key != _curr_key:
        _BATES_CACHE.clear()
    MOTOR_MODEL.clear()
    MOTOR_MODEL.update(new)


def _bates_case_radius() -> float:
    return 0.5 * MOTOR_MODEL["diameter"] - MOTOR_MODEL["wall_m"]


def _bates_qs_pressure(Ab, cstar0: float):
    """Quasi-steady Pc = (rho a c* Ab/At)^(1/(1-n)); with the CEA table c* = c*(Pc), so a few fixed-point passes."""
    cfg = MOTOR_MODEL
    cst = cstar0
    for _ in range(5 if _thermo_core.THERMO is not None else 1):
        Pc = (cfg["rho_p"] * cfg["a"] * cst * Ab / cfg["At"]) ** (1.0 / (1.0 - cfg["n"]))
        if _thermo_core.THERMO is None:
            break
        cst = _thermo_core.THERMO.cstar(np.maximum(Pc, 1.0))
    return Pc


def _bates_burn_area(x, r0: float, R: float, L: float, N: int):
    r = r0 + x
    return N * 2.0 * math.pi * (r * (L - 2.0 * x) + R * R - r * r)


def _bates_quasi_steady_burn_time(r0: float, R: float, V: float, N: int, cstar: float):
    """Web burn time from the quasi-steady balance Pc = (rho a c* A_b/At)^(1/(1-n)), t_b = integral dx / (a Pc^n)."""
    cfg = MOTOR_MODEL
    web = R - r0
    L = V / (N * math.pi * (R * R - r0 * r0))
    x = np.linspace(0.0, web * (1.0 - 1e-9), 401)
    Ab = np.maximum(_bates_burn_area(x, r0, R, L, N), 1e-9)      # (a stack whose ends outrun the web is rejected by the caller)
    Pc = _bates_qs_pressure(Ab, cstar)
    rb = cfg["a"] * Pc ** cfg["n"]
    y = 1.0 / rb
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))), L, Ab


def bates_design(m_prop: float, burn_time: float, grain_count: Optional[int] = None) -> dict:
    """BATES grain stack that holds `m_prop` of propellant and finishes its web burn early enough that the chamber
    blowdown tail (5 time constants) ends at `burn_time`. Evaluates grain count(s) and picks the one whose burning-area
    history is flattest, preferring a slightly regressive start (peak Pc at ignition, i.e. near sea level).
    Explicitly parameterized: if grain_count or MOTOR_MODEL['fixed_N'] is set, evaluates that grain count directly
    without hidden mutable process state. Cached."""
    from scipy.optimize import brentq
    cfg = MOTOR_MODEL
    target_N = grain_count if grain_count is not None else cfg.get("fixed_N")
    target_N = int(target_N) if target_N is not None else None
    key = (round(m_prop, 6), round(burn_time, 6), target_N, tuple(sorted((k, v) for k, v in cfg.items())))
    if key in _BATES_CACHE:
        return _BATES_CACHE[key]
    R = _bates_case_radius()
    V = m_prop / cfg["rho_p"]
    cstar = compute_characteristic_velocity(cfg["gamma"], cfg["gasConst"], cfg["Tc"])
    RTc, At = cfg["gasConst"] * cfg["Tc"], cfg["At"]
    if _thermo_core.THERMO is not None:
        RTc = float(_thermo_core.THERMO.rtc_chamber(_thermo_core.THERMO.pc_ref))     # v12: chamber gas energy from CEA
    tail = 3.0
    best = None
    for _ in range(3):                                  # fixed point: tail depends on the (final) chamber volume
        t_target = burn_time - tail
        if t_target <= 5.0:
            raise MotorInfeasible(f"burn time {burn_time:.1f} s too short for a BATES motor with this tail-off")
        best = None
        if target_N is not None:
            n_candidates = [target_N]
        else:
            n_candidates = list(range(2, int(cfg["max_grains"]) + 1))
        for N in n_candidates:
            def _qs_err(r0: float, _n: int = N, _tt: float = t_target) -> float:
                return _bates_quasi_steady_burn_time(r0, R, V, _n, cstar)[0] - _tt
            lo, hi = cfg["r0_min"], R - 0.004
            if _qs_err(lo) < 0.0:
                continue                                # even the smallest core is too fast for the target web time
            if _qs_err(hi) > 0.0:
                continue
            r0 = brentq(_qs_err, lo, hi, xtol=1e-9)
            tb, L, Ab = _bates_quasi_steady_burn_time(r0, R, V, N, cstar)
            web = R - r0
            if L < 2.05 * web:                          # ends would consume the grain before the web does
                continue
            spread = (Ab.max() - Ab.min()) / Ab.mean()
            peak_pos = int(np.argmax(Ab)) / (len(Ab) - 1)
            score = spread + (0.0 if peak_pos <= 0.15 else 0.5)
            if best is None or score < best["score"]:
                best = {"N": N, "L": L, "R": R, "r0": r0, "web": web, "score": score, "spread": spread, "V": V}
        if best is None:
            raise MotorInfeasible(
                f"no BATES grain (case radius {R:.3f} m, core >= {cfg['r0_min']:.3f} m) burns {m_prop:.0f} kg for "
                f"{t_target:.0f} s with r_b = {cfg['a']:.2e}*Pc^{cfg['n']}: the web would not fit. Use a slower "
                f"propellant (burnRateA), a larger case, or a shorter burn.")
        V_free0 = best["N"] * math.pi * best["r0"] ** 2 * best["L"] + math.pi * R * R * cfg["plenum_m"]\
            + (best["N"] - 1) * math.pi * R * R * cfg["grain_sep_m"]
        tail = 5.0 * (V_free0 + V) * cstar / (RTc * At)
    assert best is not None
    best.update({"m_prop": m_prop, "burn_time": burn_time, "t_web_target": burn_time - tail, "tail_s": tail,
                 "V_free0": V_free0, "V_total": V_free0 + V, "cstar": cstar})
    _BATES_CACHE[key] = best
    return best


def bates_ballistics(design: dict, t_grid) -> dict:
    """Lumped-parameter internal ballistics on the time grid `t_grid`: Pc(t), regression x(t), burning area A_b(t),
    Kn(t) = A_b/At and mdot_out(t)."""
    from scipy.integrate import solve_ivp
    cfg = MOTOR_MODEL
    N, L, R, r0, web = design["N"], design["L"], design["R"], design["r0"], design["web"]
    a, n, rho, At, cstar = cfg["a"], cfg["n"], cfg["rho_p"], cfg["At"], design["cstar"]
    RTc, V_total = cfg["gasConst"] * cfg["Tc"], design["V_total"]
    t_grid = np.asarray(t_grid, dtype=float)
    def _cst(Pc): return float(_thermo_core.THERMO.cstar(Pc)) if _thermo_core.THERMO is not None else cstar          # v12: c*(Pc) from the CEA table
    def _rtc(Pc): return float(_thermo_core.THERMO.rtc_chamber(Pc)) if _thermo_core.THERMO is not None else RTc

    def parts(Pc, x):
        x = min(max(x, 0.0), web)
        Ab = float(_bates_burn_area(x, r0, R, L, N))
        Vp = N * math.pi * (R * R - (r0 + x) ** 2) * (L - 2.0 * x)
        return Ab, V_total - Vp

    def rhs(t, y):
        Pc, x = y
        Pc = max(Pc, 1.0)
        Ab, Vc = parts(Pc, x)
        rb_base = a * Pc ** n
        # Lenoir-Robillard erosive burning velocity correction (P6)
        if cfg.get("couple_erosive_burning", False):
            r_curr = min(r0 + max(x, 0.0), R)
            A_port = math.pi * (r_curr ** 2)
            D_port = 2.0 * r_curr
            mdot_port = Pc * At / _cst(Pc)
            G_flux = mdot_port / max(A_port, 1e-8)
            G_crit = float(cfg.get("g_crit_erosive", 180.0))
            if G_flux > G_crit:
                alpha_er = float(cfg.get("alpha_erosive", 6.0e-7))
                beta_er = float(cfg.get("beta_erosive", 85.0))
                arg = np.clip(beta_er * rho * rb_base / max(G_flux, 1e-6), 0.0, 50.0)
                d_r_erosive = alpha_er * (G_flux ** 0.8) / max(D_port ** 0.2, 1e-4) * math.exp(-arg)
            else:
                d_r_erosive = 0.0
            rb = rb_base + d_r_erosive
        else:
            rb = rb_base
        mgen = rho * Ab * rb
        return [(_rtc(Pc) / Vc) * (mgen - Pc * At / _cst(Pc)) - Pc * (Ab * rb) / Vc, rb]

    def web_done(t: float, y: Any) -> float:
        return web - float(y[1])

    cast(Any, web_done).terminal = True
    cast(Any, web_done).direction = -1
    sol = solve_ivp(rhs, [0.0, float(t_grid[-1])], [cfg["igniter_pa"], 0.0], method="LSODA", rtol=1e-8,
                    atol=[1.0, 1e-10], events=web_done, dense_output=True, max_step=0.5)
    t_e = float(sol.t[-1]) if sol.t_events[0].size else float("inf")
    if sol.t_events[0].size:
        t_e = float(sol.t_events[0][0])
        Pc_e = float(sol.sol(t_e)[0])
    tau = V_total * _cst(Pc_e if sol.t_events[0].size else 8.0e6) / (_rtc(Pc_e if sol.t_events[0].size else 8.0e6) * At)
    Pc = np.zeros_like(t_grid)
    x = np.zeros_like(t_grid)
    Ab = np.zeros_like(t_grid)
    for i, t in enumerate(t_grid):
        if t <= t_e:
            Pc[i], x[i] = sol.sol(t)[0], sol.sol(t)[1]
            Ab[i] = parts(Pc[i], x[i])[0]
        else:
            Pc[i], x[i], Ab[i] = Pc_e * math.exp(-(t - t_e) / tau), web, 0.0
    if t_grid[0] == 0.0:                       # t = 0 is the PRE-IGNITION instant; the igniter pulse acts from t = 0+
        Pc[0], x[0], Ab[0] = 0.0, 0.0, 0.0
    mdot = np.array([pc_i * At / _cst(pc_i) for pc_i in Pc])
    # v4 (diagnostic only; no number above changes): chamber gas inventory at ignition and at the end of the grid. The igniter
    # pressure start (igniter_pa) puts gas in the chamber that is NOT propellant, which is the origin of the small
    # excess of the raw integral of mdot over the grain mass (see _bates_thrust_curve).
    _vc0 = V_total - N * math.pi * (R * R - r0 * r0) * L
    _gas0 = cfg["igniter_pa"] * _vc0 / _rtc(cfg["igniter_pa"])
    _gasT = float(Pc[-1]) * V_total / _rtc(max(float(Pc[-1]), 1.0))
    return {"t": t_grid, "Pc": Pc, "mdot": mdot, "x": x, "burnArea": Ab, "Kn": Ab / At, "tWebBurnout": t_e, "tau": tau,
            "igniterGasKg": float(_gas0), "gasLeftAtEndKg": _gasT,
            "coupleErosiveBurning": bool(cfg.get("couple_erosive_burning", False)),
            "propellantTemperatureK": float(cfg.get("propellant_temperature_k", 294.15)),
            "effectiveA": float(a), "effectiveSigmaP": float(cfg.get("sigma_p", 0.0020))}


def _bates_grid(T: float) -> np.ndarray:
    """Non-uniform time grid: 0.02 s through ignition and the final 4 s (tail-off), ~0.12 s in between."""
    a = np.arange(0.0, 1.5, 0.02)
    m = np.arange(1.5, T - 4.0, 0.12)
    z = np.linspace(T - 4.0, T, 201)
    return np.unique(np.concatenate([a, m, z, [T]]))


def _bates_thrust_curve(total_impulse: float, burn_time: float, grain_count: Optional[int] = None) -> dict:
    cfg = MOTOR_MODEL
    # ── Phase-2: sizing Ve uses only the ISP sizing parameter (η factors are not applied here — they affect
    # delivered performance, not the propellant-mass budget set by the impulse target).
    Ve0 = cfg["isp"] * G0
    # ── Phase-2: η_div·η_tp·η_c are the three independent loss factors applied EXACTLY ONCE to the
    # delivered exhaust velocity.  With all defaults = 1.0 the output is identical to the pre-Phase-2 baseline.
    eta_div = float(cfg.get("divergence_loss", 1.0))       # nozzle divergence correction
    eta_tp  = float(cfg.get("two_phase_flow_loss", 1.0))   # two-phase-flow penalty
    eta_c   = float(cfg.get("combustion_efficiency", 1.0)) # combustion completeness
    Ve_eff  = Ve0 * eta_div * eta_tp * eta_c               # effective delivered exhaust velocity
    m_prop = total_impulse / Ve0                            # propellant mass from sizing budget (Ve0, not Ve_eff)
    design = bates_design(m_prop, burn_time, grain_count=grain_count)
    t = _bates_grid(burn_time)
    ball = bates_ballistics(design, t)
    mdot = ball["mdot"]
    m_out = trapz(mdot, t)
    m_out_raw, norm = float(m_out), float(m_prop / m_out)
    mdot = mdot * (m_prop / m_out)          # conserve propellant mass exactly (removes the igniter-gas offset: +0.022 % for the primary design)
    F = mdot * Ve_eff                       # ← Phase-2: delivered thrust uses Ve_eff, applied exactly once
    live = t <= ball["tWebBurnout"]
    F_ref = trapz(F[live], t[live]) / t[live][-1]          # mean nominal thrust over the web burn
    return {"t": t, "F": F, "Fref": F_ref, "mdot": mdot, "Pc": ball["Pc"] * (m_prop / m_out), "burnArea": ball["burnArea"],
            "Kn": ball["Kn"], "regression": ball["x"], "design": design, "tWebBurnout": ball["tWebBurnout"],
            "mOutRawKg": m_out_raw, "normalisationFactor": norm, "igniterGasKg": ball["igniterGasKg"],
            "gasLeftAtEndKg": ball["gasLeftAtEndKg"],
            # ── Phase-2 diagnostic fields ──────────────────────────────────────────────────────────────────
            "Ve_sizing_ms": Ve0, "Ve_eff_ms": Ve_eff,
            "eta_divergence": eta_div, "eta_two_phase": eta_tp, "eta_combustion": eta_c,
            "eta_combined": eta_div * eta_tp * eta_c}


def motor_max_feasible_burn_time(impulse_for, T_lo: float, T_hi: float, grain_count: Optional[int] = None) -> float:
    """Largest burn time in [T_lo, T_hi] for which build_thrust_curve(impulse_for(T), T) is realisable (BATES web must
    fit the case). Returns T_hi for the prescribed-thrust model."""
    if MOTOR_MODEL["model"] != "bates":
        return T_hi
    def _ok(T: float) -> bool:
        try:
            _bates_thrust_curve(impulse_for(T), T, grain_count=grain_count)
            return True
        except MotorInfeasible:
            return False
    if _ok(T_hi):
        return T_hi
    if not _ok(T_lo):
        raise MotorInfeasible("even the shortest sizing burn is not realisable with this grain/propellant")
    lo, hi = T_lo, T_hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _ok(mid) else (lo, mid)
    return lo

def build_thrust_curve(total_impulse: float, burn_time: float, n_points: Optional[int] = None,
                        rise_fraction: Optional[float] = None, fall_fraction: Optional[float] = None,
                        grain_count: Optional[int] = None):
    """Trapezoidal thrust curve with ABSOLUTE ramp times (THRUST_RISE_S / THRUST_FALL_S; pass rise_fraction /
    fall_fraction to use fractions of burn time instead). Because the ramps do not stretch with burn time, a
    longer burn lengthens only the plateau and the plateau thrust is
    f_plateau = impulse / (burn - rise/2 - fall/2),
    so holding f_plateau fixed (what derive_mission_parameters does) keeps peak mass flow and plateau
    chamber pressure -- and therefore the derived AR0 -- unchanged while burn time changes. The time grid is
    at least 600 points and never coarser than THRUST_GRID_DT_S."""
    if MOTOR_MODEL["model"] == "bates" and n_points is None and rise_fraction is None and fall_fraction is None:
        return _bates_thrust_curve(total_impulse, burn_time, grain_count=grain_count)      # internal ballistics, not a prescribed curve
    if n_points is None:
        n_points = max(600, int(math.ceil(burn_time / THRUST_GRID_DT_S)) + 1)
    t_rise = rise_fraction * burn_time if rise_fraction is not None else min(THRUST_RISE_S, 0.4 * burn_time)
    t_fall = fall_fraction * burn_time if fall_fraction is not None else min(THRUST_FALL_S, 0.6 * burn_time)
    t_flat = burn_time - t_rise - t_fall
    if t_flat < 0:
        t_rise, t_fall, t_flat = burn_time * 0.4, burn_time * 0.6, 0.0

    denom = t_flat + t_rise / 2 + t_fall / 2
    f_peak = total_impulse / denom if denom > 0 else total_impulse / burn_time

    t = np.zeros(n_points)
    F = np.zeros(n_points)
    for i in range(n_points):
        ti = (burn_time * i) / (n_points - 1)
        t[i] = ti
        if ti <= t_rise:
            f = f_peak * (ti / t_rise) if t_rise > 0 else f_peak
        elif ti <= t_rise + t_flat:
            f = f_peak
        else:
            into = ti - t_rise - t_flat
            f = f_peak * max(0.0, 1 - into / t_fall) if t_fall > 0 else 0.0
        F[i] = f

    actual_impulse = trapz(F, t)
    if actual_impulse > 0:
        F = F * (total_impulse / actual_impulse)
    return {"t": t, "F": F}


def trapz(y, x) -> float:
    s = 0.0
    for i in range(1, len(y)):
        s += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1])
    return s


def cumtrapz(y, x) -> np.ndarray:
    out = np.zeros(len(y), dtype=np.float64)
    for i in range(1, len(y)):
        out[i] = out[i - 1] + 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1])
    return out


# =============================================================================
# SECTION 3b -- MACH-DEPENDENT DRAG, ISA ATMOSPHERE, PRESSURE-COUPLED Isp
# Real-time equation-driven parameter evolution coupled with altitude z and
# ambient pressure Pa, creating a high-fidelity physical feedback loop for the
# adaptive nozzle.  Isp(Pa), Cd(M), and speed-of-sound are the sole
# authoritative implementations; nothing downstream redefines them.
# =============================================================================

# -- Air constants shared by every atmosphere consumer. The atmosphere itself (temperature, pressure, density, speed of
#    sound: isa_temperature, isa_speed_of_sound, _isa_pressure, _isa_density) is defined ONCE, in the "US STANDARD
#    ATMOSPHERE 1976" section further down, and is what BOTH the 1-DOF solver and RocketPy use. --
_GAMMA_AIR = 1.4        # ratio of specific heats for dry air (also RocketPy's value for its speed of sound)
_R_AIR     = 287.05287  # specific gas constant of dry air [J/(kg K)] = RocketPy's Environment.air_gas_constant


# =============================================================================
# HYPERSONIC-CAPABLE DRAG MODEL (v12): Mach 0 - 30
# =============================================================================
# The old curve was a Gaussian bump on a constant base value (flat 0.32 above Mach ~1.4), which is not a physical
# description of supersonic or hypersonic drag. The total drag coefficient (reference area = frontal area) is now
# built from components with the right Mach dependence:
#
#   Cd(M) = Cd_friction(M) + Cd_base(M) + Cd_pressure(M)
#
#   Cd_friction  Van Driest / Eckert compressible turbulent skin friction:  f0 / (1 + 0.144 M^2)^0.65
#   Cd_base      base drag, base pressure coefficient -> -1/M^2 at high Mach: 1 / (1/b0 + M^2/0.8)
#                (harmonic blend: b0 at low speed, 0.8/M^2 = base-area fraction / M^2 at high speed)
#   Cd_pressure  nose + fin pressure/wave drag, in three regimes:
#                 * subsonic to M~3.5: monotone (PCHIP, C1) curve through anchors -- mild Prandtl-Glauert growth,
#                   drag divergence from M~0.8, transonic peak near M = 1.1 (4.25 x the subsonic pressure drag),
#                   supersonic decay;
#                 * hypersonic: MODIFIED NEWTONIAN theory,  Cd_pressure = Cp_max(M) * A_eff,
#                   Cp_max = 2/(gamma M^2) { [ (g+1)^2 M^2 / (4 g M^2 - 2(g-1)) ]^(g/(g-1)) (1-g+2 g M^2)/(g+1) - 1 }
#                   (Rayleigh pitot pressure behind a normal shock, gamma = 1.4 air), A_eff = effective projected
#                   area of nose + fin leading edges, calibrated so the Newtonian limit is 1.6 x the subsonic
#                   pressure drag (Cp_max -> 1.839);
#                 * smoothstep blend of the two between Mach 3 and 5 (no kink for the ODE solvers).
# The subsonic total equals `cd_base` exactly (friction 35 % / base 40 % / pressure 25 % of it -- ASSUMED split).
# It is still a component build-up, not a CFD or wind-tunnel curve: no aerothermal effects, no Reynolds-number or
# angle-of-attack dependence, no separate power-on base-drag reduction.
# =============================================================================
_CD_FRAC_FRICTION, _CD_FRAC_BASE, _CD_FRAC_PRESSURE = 0.35, 0.40, 0.25
_CD_BASE_AREA_OVER_M2 = 0.8            # base-area fraction: Cd_base -> 0.8 / M^2 at high Mach
_CD_PRESSURE_ANCHOR_M = (0.0, 0.6, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 4.0, 5.0)
_CD_PRESSURE_ANCHOR_X = (1.0, 1.02, 1.15, 1.6, 3.3, 4.0, 4.25, 4.0, 3.3, 2.6, 2.1, 1.75, 1.6, 1.56, 1.57)   # x subsonic pressure drag
_CD_NEWTON_LIMIT_X = 1.6               # Newtonian pressure drag at M -> infinity, x subsonic pressure drag
_CD_NEWTON_BLEND = (3.0, 5.0)
_CD_GAMMA_AIR = 1.4


def _cp_max_newtonian(M, gamma: float = _CD_GAMMA_AIR):
    """Stagnation-point pressure coefficient behind a normal shock (modified Newtonian theory), M > 1."""
    M = np.asarray(M, dtype=np.float64)
    M2 = np.maximum(M * M, 1.0 + 1e-9)
    p02_over_p = ((gamma + 1.0) ** 2 * M2 / (4.0 * gamma * M2 - 2.0 * (gamma - 1.0))) ** (gamma / (gamma - 1.0)) \
        * (1.0 - gamma + 2.0 * gamma * M2) / (gamma + 1.0)
    return 2.0 / (gamma * M2) * (p02_over_p - 1.0)


def compute_mach_drag(M_arr, cd_base: float = 0.32, Ae=None, D_body: Optional[float] = None,
                      Ae0: Optional[float] = None, Pe_over_Pa=None, is_powered: bool = True,
                      enable_plume_bleed: bool = False,
                      enable_skirt_flare: bool = False,
                      flare_half_angle_deg: float = 15.0,
                      flare_visc_factor: float = 1.12) -> np.ndarray:
    """Total drag coefficient Cd(M) for Mach 0 -> 30 (see the block comment above). Result clamped to [0.05, 2.5].
    When Ae, D_body, and Ae0 are provided (P4: Annular Plume Base Drag Relief), base suction drag is scaled
    by the exposed aft annular area ratio eta_base = max(A_body - Ae, 0) / max(A_body - Ae0, 1e-9).
    When enable_plume_bleed is True (NASA SP-8061 / Hoerner 1965), supersonic plume recompression further
    alleviates base suction drag as a function of the plume expansion ratio Pe/Pa.
    When enable_skirt_flare is True (Hoerner Ch. 16 / NASA TR R-100), protruding skirts (Ae > A_body) incur
    conical shock wave drag on the frontal protruding area max(Ae - A_body, 0).
    When omitted, reproduces legacy uncoupled drag bitwise identically."""
    from scipy.interpolate import PchipInterpolator
    M = np.asarray(M_arr, dtype=np.float64)
    f0, b0, p0 = (_CD_FRAC_FRICTION * cd_base, _CD_FRAC_BASE * cd_base, _CD_FRAC_PRESSURE * cd_base)
    Cd_fric = f0 / (1.0 + 0.144 * M * M) ** 0.65

    if Ae is not None and D_body is not None and Ae0 is not None:
        A_body_calc = math.pi * 0.25 * (float(D_body) ** 2)
        A_base_0 = max(A_body_calc - float(Ae0), 1e-9)
        A_base = np.maximum(A_body_calc - np.asarray(Ae, dtype=np.float64), 0.0)
        eta_base = np.clip(A_base / A_base_0, 0.0, 1.0)
        if enable_plume_bleed and is_powered and Pe_over_Pa is not None:
            pr = np.maximum(np.asarray(Pe_over_Pa, dtype=np.float64), 0.0)
            k_plume = float(getattr(pmc, "BASE_BLEED_PLUME_FACTOR", 0.45))
            beta_plume = float(getattr(pmc, "BASE_BLEED_PRESSURE_RATIO_SCALE", 0.50))
            phi_m = np.clip(M / 0.6, 0.0, 1.0)
            zeta_plume = np.clip(1.0 - phi_m * k_plume * np.tanh(beta_plume * pr), 1.0 - k_plume, 1.0)
            Cd_base = eta_base * zeta_plume * (1.0 / (1.0 / b0 + M * M / _CD_BASE_AREA_OVER_M2))
        else:
            Cd_base = eta_base * (1.0 / (1.0 / b0 + M * M / _CD_BASE_AREA_OVER_M2))
    else:
        Cd_base = 1.0 / (1.0 / b0 + M * M / _CD_BASE_AREA_OVER_M2)

    # Supersonic conical skirt flare wave drag (Hoerner 1965 / NASA SP-8061 / Stoney)
    if enable_skirt_flare and Ae is not None and D_body is not None:
        Cd_flare = getattr(pmc, "compute_skirt_flare_wave_drag", lambda *a, **k: 0.0)(
            M, Ae, D_body, flare_half_angle_deg=flare_half_angle_deg,
            k_visc=flare_visc_factor, enable_flare=True
        )
    else:
        Cd_flare = 0.0

    lin = PchipInterpolator(_CD_PRESSURE_ANCHOR_M, p0 * np.array(_CD_PRESSURE_ANCHOR_X), extrapolate=False)
    P_lin = lin(np.clip(M, 0.0, _CD_PRESSURE_ANCHOR_M[-1]))
    A_eff = _CD_NEWTON_LIMIT_X * p0 / float(_cp_max_newtonian(1.0e4))
    P_newt = _cp_max_newtonian(np.maximum(M, 1.5)) * A_eff
    u = np.clip((M - _CD_NEWTON_BLEND[0]) / (_CD_NEWTON_BLEND[1] - _CD_NEWTON_BLEND[0]), 0.0, 1.0)
    w = u * u * (3.0 - 2.0 * u)                                    # smoothstep: C1 blend of the two regimes
    Cd = Cd_fric + Cd_base + (1.0 - w) * P_lin + w * P_newt + Cd_flare
    return np.clip(Cd, 0.05, 2.5)


def build_mach_drag_table(cd_base: float = 0.32, Ae=None, D_body: Optional[float] = None,
                          Ae0: Optional[float] = None, M_flight=None, Ae_flight=None,
                          Pe_over_Pa_flight=None, is_powered: bool = True,
                          enable_plume_bleed: bool = False,
                          enable_skirt_flare: bool = False,
                          flare_half_angle_deg: float = 15.0,
                          flare_visc_factor: float = 1.12) -> list:
    """[[Mach, Cd], ...] for RocketPy's power_on/off_drag and the 1-DOF solver, Mach 0 -> 30 (~340 points): 0.02 spacing
    to Mach 0.6, 0.01 through the transonic band 0.6-1.6, 0.05 supersonic to 5, 0.1 hypersonic to 15, 0.5 to 30.
    When Ae or (M_flight, Ae_flight) is supplied, couples nozzle expansion to supersonic base drag reduction (P4).
    When enable_plume_bleed is True, couples supersonic plume recompression (NASA SP-8061 / Hoerner 1965).
    When enable_skirt_flare is True, couples supersonic conical skirt flare wave drag (Hoerner 1965)."""
    M_pts = np.unique(np.concatenate([
        np.arange(0.0, 0.6, 0.02), np.arange(0.6, 1.6, 0.01), np.arange(1.6, 5.0, 0.05),
        np.arange(5.0, 15.0, 0.1), np.arange(15.0, 30.0 + 1e-9, 0.5)]))
    if M_flight is not None and Ae_flight is not None and D_body is not None and Ae0 is not None:
        m_fl = np.asarray(M_flight, dtype=float)
        ae_fl = np.asarray(Ae_flight, dtype=float)
        sort_idx = np.argsort(m_fl)
        m_sort, ae_sort = m_fl[sort_idx], ae_fl[sort_idx]
        ae_interp = np.interp(M_pts, m_sort, ae_sort, left=float(Ae0), right=float(ae_sort[-1]))
        if enable_plume_bleed and Pe_over_Pa_flight is not None:
            pe_fl = np.asarray(Pe_over_Pa_flight, dtype=float)[sort_idx]
            pe_interp = np.interp(M_pts, m_sort, pe_fl, left=float(pe_fl[0]), right=float(pe_fl[-1]))
        else:
            pe_interp = None
        Cd_pts = compute_mach_drag(M_pts, cd_base, Ae=ae_interp, D_body=D_body, Ae0=Ae0,
                                   Pe_over_Pa=pe_interp, is_powered=is_powered,
                                   enable_plume_bleed=enable_plume_bleed,
                                   enable_skirt_flare=enable_skirt_flare,
                                   flare_half_angle_deg=flare_half_angle_deg,
                                   flare_visc_factor=flare_visc_factor)
    elif Ae is not None and D_body is not None and Ae0 is not None:
        Cd_pts = compute_mach_drag(M_pts, cd_base, Ae=Ae, D_body=D_body, Ae0=Ae0,
                                   Pe_over_Pa=Pe_over_Pa_flight, is_powered=is_powered,
                                   enable_plume_bleed=enable_plume_bleed,
                                   enable_skirt_flare=enable_skirt_flare,
                                   flare_half_angle_deg=flare_half_angle_deg,
                                   flare_visc_factor=flare_visc_factor)
    else:
        Cd_pts = compute_mach_drag(M_pts, cd_base)
    return [[float(m), float(c)] for m, c in zip(M_pts, Cd_pts, strict=True)]


def compute_instantaneous_isp(
    mdot: np.ndarray,
    Ve:   np.ndarray,
    Pe:   np.ndarray,
    Pa:   np.ndarray,
    Ae:   np.ndarray,
    mdot_max: float,
    nominal_isp: float,
    thrust_total: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pressure-coupled instantaneous specific impulse (Requirement §1):

        Isp(t) = [mdot(t)*Ve(t) + (Pe(t) - Pa(z(t)))*Ae(t)] / (mdot(t) * g0)

    Pa(z(t)) is the ambient pressure sampled from RocketPy's atmosphere model
    at the rocket's instantaneous altitude z(t) -- this is the altitude-
    synchronized thermodynamic coupling required by Requirement §3.

    Ignition clamp: when mdot(t) < MDOT_ACTIVE_FRACTION * mdot_max (engine off
    or pre-ignition transient) Isp is set to ``nominal_isp`` to avoid division
    by a near-zero denominator.  Final result clamped to [50, 2000] s.
    """
    mdot = np.asarray(mdot, dtype=np.float64)
    Ve   = np.asarray(Ve,   dtype=np.float64)
    Pe   = np.asarray(Pe,   dtype=np.float64)
    Pa   = np.asarray(Pa,   dtype=np.float64)
    Ae   = np.asarray(Ae,   dtype=np.float64)
    n    = len(mdot)
    Isp  = np.full(n, float(nominal_isp), dtype=np.float64)
    for i in range(n):
        if mdot[i] > MDOT_ACTIVE_FRACTION * mdot_max:
            # v10: if the delivered thrust (post-separation, post-friction) is given, use it; else the attached formula
            total_thrust_i = (float(thrust_total[i]) if thrust_total is not None
                              else mdot[i] * Ve[i] + (Pe[i] - Pa[i]) * Ae[i])
            Isp[i] = max(total_thrust_i / (mdot[i] * G0), 0.0)
    return np.clip(Isp, 50.0, 2000.0)
