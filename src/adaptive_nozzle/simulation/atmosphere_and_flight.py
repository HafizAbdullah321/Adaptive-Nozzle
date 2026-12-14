"""RocketPy 6-DOF builders, USSA-76/ISA atmosphere, 1-DOF ballistic solver, and trajectory gates."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="rocketpy")

import math
import os
from numbers import Real
from typing import Any, Optional, Union, cast

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

pmc: Any
try:
    import primary_mission_config as pmc
except ImportError:
    pmc = None

from adaptive_nozzle.simulation.motor_and_drag import (
    _GAMMA_AIR,
    _R_AIR,
    bates_design,
    build_mach_drag_table,
    trapz,
)
from adaptive_nozzle.simulation.nozzle_physics import NOZZLE_MODEL
from adaptive_nozzle.simulation.thermo_and_flow_core import (
    ATMOSPHERE_TABLE_TOP_M,
    EARTH_RADIUS_M,
    G0,
    MISSION_ALTITUDE_CHECKPOINT_M,
    MOTOR_MODEL,
    ODE1D_ATOL,
    ODE1D_MAX_STEP,
    ODE1D_RTOL,
    RP_ATOL,
    RP_FULL_RANGE_GRAVITY,
    RP_MAX_TIME_STEPS,
    RP_RTOL,
    SUMMERFIELD_RATIO_THRESHOLD,
    gravity_at,
    schmucker_ratio,
)

# =============================================================================
# SECTION 4 -- ROCKETPY TRAJECTORY ENGINE
# Same approach as nozzle_sim_2.py Section 5 (real Environment + GenericMotor +
# Rocket + Flight), with `elevation` now expected to be sea level and the coast
# budget widened so a flight genuinely has room to climb toward 100 km if its
# energy allows it.
# =============================================================================

try:
    from rocketpy import Environment as _RPEnvironment
    from rocketpy import Flight as _RPFlight
    from rocketpy import Function as _RPFunction
    from rocketpy import GenericMotor as _RPGenericMotor
    from rocketpy import Rocket as _RPRocket
    from rocketpy import SolidMotor as _RPSolidMotor
    ROCKETPY_AVAILABLE = True
    _ROCKETPY_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover
    _RPEnvironment = _RPGenericMotor = _RPSolidMotor = _RPRocket = _RPFlight = _RPFunction = None
    ROCKETPY_AVAILABLE = False
    _ROCKETPY_IMPORT_ERROR = _e


def _require_rocketpy() -> None:
    if not ROCKETPY_AVAILABLE:
        raise RuntimeError(
            "rocketpy is required but not importable "
            f"({_ROCKETPY_IMPORT_ERROR!r}). Install it with `pip install rocketpy`."
        )


# -- internal-only airframe-derivation constants (not user inputs; RocketPy's
# 6-DOF Rocket needs real geometry to be aerodynamically well-posed, and the
# nozzle-physics parameter set was never meant to carry nose/fin geometry) --
#
# Root cause of the original integration freeze (diagnosed via exhaustive
# solver/tolerance/event testing):
#
#   RocketPy's docs warn explicitly that a static margin that is
#   "unreasonably high" causes the simulation to fail.  The previous
#   constants produced SM(burnout) ≈ 10.2 calibers — deep in that failure
#   zone — because of two compounding errors:
#
#   1. chamber_position formula bug: the old value
#          -0.5*length + 0.5*chamber_height
#      placed the propellant CG at -1.224 m, *below the nozzle exit* and
#      completely outside the rocket body.  The correct RocketPy coordinate
#      mapping is  CG_prop_rocket = chamber_position - 0.5*length, so to
#      place propellant at a position p inside the rocket the formula must be
#          chamber_position = p + 0.5*length
#      (see CHAMBER_PROPELLANT_CG_FRACTION below).
#
#   2. Mis-sized fins / CG forward shift: the previous CG_FORWARD_SHIFT
#      and fin constants were tuned only to keep SM(ignition) > 0, ignoring
#      the burnout condition.  With a propellant-to-dry-mass ratio of ~2.07x,
#      the CG travels far forward during the burn regardless of fin choice, so
#      any fin large enough to make the rocket stable at ignition also creates
#      an extreme SM at burnout.
#
#   Fix: a grid search over (propellant CG position, dry CG fraction, fin
#   root/span) found 1 563 valid combinations that satisfy
#       1.0 ≤ SM(ignition) ≤ 2.5  AND  0.8 ≤ SM(burnout) ≤ 3.2
#   The winning configuration below scores SM(0) = 1.53, SM(burnout) = 2.00
#   and completed a full RocketPy 6-DOF flight in < 1 s wall-clock with no
#   integrator stalling at any phase.
#
# Coordinate-system note for future maintainers:
#   chamber_position (GenericMotor param) maps to rocket frame as:
#       CG_prop_rocket_frame = chamber_position - 0.5 * length
#   motor mounted at position = -0.5*length (nozzle at tail).
AIRFRAME_LENGTH_TO_DIAMETER = 12.0
NOSE_LENGTH_FRACTION = 0.15
FIN_COUNT = 3
FIN_ROOT_CHORD_TO_DIAMETER = 1.8
FIN_TIP_CHORD_TO_DIAMETER = 0.4
FIN_SPAN_TO_DIAMETER = 2.5        # was 0.9 (v6) -> 1.5 (v7) -> 2.5: an 80 km burn reaches ~Mach 10; margin must stay > 0 there (see fin study in notes)
CHAMBER_RADIUS_FRACTION = 0.6
CHAMBER_HEIGHT_TO_LENGTH = 0.3
CHAMBER_PROPELLANT_CG_FRACTION = -0.139  # propellant CM as fraction of L from rocket centre
                                          # (negative = aft); -0.139 places it at -0.200 m
                                          # for L = 1.44 m, inside the aft motor section.
                                          # chamber_position param = (frac + 0.5) * length.
CG_FORWARD_SHIFT_FRACTION = -0.080  # dry structural CG slightly aft of geometric centre;
                                     # combined with the corrected propellant CG this keeps
                                     # CG travel to ~0.48 calibers, curing the SM blowup.
RAIL_LENGTH_M = 1.5
N_TRAJECTORY_SAMPLES = 260
COAST_BUDGET_S = 900.0   # generous coast window so real apogee is found even


def build_environment(params: dict):
    """The atmosphere: RocketPy's Environment is the SINGLE source of Pa(t) for
    the whole file -- both nozzles read pressure from this, nothing computes
    its own atmosphere."""
    _require_rocketpy()
    # RocketPy's built-in standard atmosphere is a polynomial fit that goes NEGATIVE above ~85 km, and the previous
    # replacement (ICAO layers with T frozen at 186.87 K above 86 km) mis-stated density above ~100 km. RocketPy is now
    # handed the SAME US Standard Atmosphere 1976 tables the 1-DOF solver evaluates (see the USSA-76 section):
    # strictly decreasing pressure and strictly positive temperature/density from 0 to 1000 km, continued exponentially
    # to ATMOSPHERE_TABLE_TOP_M for apogees above 1000 km. The temperature column is the molecular-scale temperature
    # T_M = p/(rho R_dry), so RocketPy's own density = p/(R_dry T) and sound speed = sqrt(1.4 R_dry T) reproduce the
    # USSA-76 density and the sound speed the 1-DOF solver uses.
    grav_model = str(params.get("gravityModel", "inverse_square"))
    def _env_gravity(h):
        return gravity_at(h, model=grav_model)
    env = _RPEnvironment(elevation=params["elevation"], latitude=0.0, longitude=0.0,
                         max_expected_height=ATMOSPHERE_TABLE_TOP_M, gravity=_env_gravity)
    if RP_FULL_RANGE_GRAVITY:
        # replace RocketPy's 0-80 km tabulated copy by the exact callable (see RP_FULL_RANGE_GRAVITY)
        env.gravity = _RPFunction(_env_gravity, "Height Above Sea Level (m)", "Gravity Acceleration (m/s^2)")
    heights = np.concatenate([np.arange(0.0, 150_000.0, 100.0), np.arange(150_000.0, 1_000_000.0, 1_000.0),
                              np.arange(1_000_000.0, ATMOSPHERE_TABLE_TOP_M + 1.0, 10_000.0)])
    p_h, rho_h, _T_h = ussa76(heights)
    T_M = p_h / (rho_h * _R_AIR)
    p_tab = [[float(h), float(pv)] for h, pv in zip(heights, p_h, strict=True)]
    T_tab = [[float(h), float(tv)] for h, tv in zip(heights, T_M, strict=True)]
    env.set_atmospheric_model(type="custom_atmosphere", pressure=p_tab, temperature=T_tab,
                              wind_u=0.0, wind_v=0.0)
    return env


def _make_grain_mdot_motor_class(base):
    """Motor subclass (for `base` = RocketPy SolidMotor or GenericMotor) whose propellant mass flow AND remaining
    propellant mass come from the BATES grain's mdot(t), not from -thrust/exhaust_velocity of the DELIVERED thrust.
    total_mass_flow_rate is the grain mdot (negative); propellant_mass is the exact remaining mass
    m_p(t) = int_t^tb mdot dt (piecewise-linear on the grain time grid, identical to the 1-DOF solver), which removes
    RocketPy's own re-integration/resampling error. total_mass, CG and inertia derive from these in RocketPy.
    The thrust handed to RocketPy remains each nozzle's DELIVERED thrust."""
    from rocketpy.mathutils.function import funcify_method as _fm

    class _GrainMdotMotor(base):  # type: ignore[valid-type, misc]
        def __init__(self, *args, grain_mdot_t=None, grain_mdot=None, **kwargs):
            self._gm_t = np.asarray(grain_mdot_t, dtype=float)
            self._gm = np.maximum(np.asarray(grain_mdot, dtype=float), 0.0)
            _c = np.concatenate([[0.0], np.cumsum(0.5 * (self._gm[1:] + self._gm[:-1]) * np.diff(self._gm_t))])
            self._gm_pm = np.maximum(_c[-1] - _c, 0.0)          # remaining propellant, non-negative, 0 at burnout
            super().__init__(*args, **kwargs)

        @_fm("Time (s)", "Mass flow rate (kg/s)", extrapolation="zero")
        def total_mass_flow_rate(self):
            return np.column_stack([self._gm_t, -self._gm])

        @_fm("Time (s)", "Propellant Mass (kg)", extrapolation="constant")
        def propellant_mass(self):
            return np.column_stack([self._gm_t, self._gm_pm])

    return _GrainMdotMotor


def _make_grain_mdot_solid_motor_class():          # kept for backward compatibility
    return _make_grain_mdot_motor_class(_RPSolidMotor)


def build_rocketpy_rocket(params: dict, thrust_t, thrust_F, propellant_mass: float, At: float,
                           drag_table=None, propellant_mdot=None, power_off_drag_table=None):
    _require_rocketpy()
    diameter = params["diameter"]
    radius = diameter / 2.0
    dry_mass = float(params["dryMass"])
    cd = params["cd"]
    length = AIRFRAME_LENGTH_TO_DIAMETER * diameter
    nose_length = NOSE_LENGTH_FRACTION * length
    chamber_height = CHAMBER_HEIGHT_TO_LENGTH * length
    nozzle_radius = math.sqrt(max(At, 1e-12) / math.pi)

    # DISC-08: Ablative mass loss coupling for solid motor liner pyrolysis
    couple_ablation = bool(params.get("coupleAblationMass", False))
    m_abl = float(params.get("ablativeMassLossKg", 0.656 if couple_ablation else 0.0))
    burnout_dry_mass = dry_mass - m_abl if couple_ablation else dry_mass
    effective_prop_mass = propellant_mass + m_abl if couple_ablation else propellant_mass

    if couple_ablation and propellant_mdot is not None:
        scale_mdot = effective_prop_mass / max(propellant_mass, 1e-9)
        effective_propellant_mdot = (propellant_mdot[0], np.asarray(propellant_mdot[1], dtype=float) * scale_mdot)
    else:
        effective_propellant_mdot = propellant_mdot

    thrust_source = [[float(t), float(f)] for t, f in zip(thrust_t, thrust_F, strict=True)]
    _MIN_F = 1e-4
    thrust_source = [[t, f if (math.isfinite(f) and f > 0.0) else _MIN_F] for t, f in thrust_source]

    # Propellant mass is used exactly as passed in (impulse / (isp*g0), derived
    # once in compare_nozzles and shared by both nozzles). It is NOT padded up
    # to delivered_impulse / Ve_sizing: with a fixed Tc the delivered Isp is a
    # genuine output, so a nozzle that beats the sizing Isp must fly the same
    # propellant load and simply get a higher effective exhaust velocity.
    burn_time = float(thrust_t[-1])

    def _make_generic_motor(ts):
        _GMc = _RPGenericMotor if effective_propellant_mdot is None else _make_grain_mdot_motor_class(_RPGenericMotor)
        _gkw = {} if effective_propellant_mdot is None else {"grain_mdot_t": effective_propellant_mdot[0], "grain_mdot": effective_propellant_mdot[1]}
        return _GMc(
            thrust_source=ts, burn_time=burn_time,
            chamber_radius=radius * CHAMBER_RADIUS_FRACTION, chamber_height=chamber_height,
            chamber_position=(CHAMBER_PROPELLANT_CG_FRACTION + 0.5) * length,
            propellant_initial_mass=effective_prop_mass,
            nozzle_radius=nozzle_radius, nozzle_position=-0.5 * length,
            dry_mass=0.0, dry_inertia=(0.0, 0.0, 0.0), **_gkw,
        )

    if MOTOR_MODEL["model"] == "bates":
        # v11: physical solid motor. The grains RocketPy sees are the SAME BATES grains the internal-ballistics model
        # burned to produce mdot(t) / Pc(t): same count, outer/core radius, length and density (so its geometric
        # propellant mass equals `propellant_mass`). RocketPy still receives the DELIVERED thrust of each nozzle as
        # its thrust source (its SolidMotor regresses the grains from mass flow = thrust / exhaust velocity).
        _d = bates_design(effective_prop_mass, burn_time)
        _prop_cm = (CHAMBER_PROPELLANT_CG_FRACTION + 0.5) * length      # same tuned CG placement as before
        try:
            _SM = _RPSolidMotor if effective_propellant_mdot is None else _make_grain_mdot_solid_motor_class()
            _gm_kw = {} if effective_propellant_mdot is None else {"grain_mdot_t": effective_propellant_mdot[0], "grain_mdot": effective_propellant_mdot[1]}
            motor = _SM(
                thrust_source=thrust_source, dry_mass=0.0, dry_inertia=(0.0, 0.0, 0.0),
                nozzle_radius=nozzle_radius, grain_number=_d["N"], grain_density=MOTOR_MODEL["rho_p"],
                grain_outer_radius=_d["R"], grain_initial_inner_radius=_d["r0"], grain_initial_height=_d["L"],
                grain_separation=MOTOR_MODEL["grain_sep_m"], grains_center_of_mass_position=_prop_cm,
                center_of_dry_mass_position=_prop_cm, nozzle_position=-0.5 * length, burn_time=burn_time,
                throat_radius=math.sqrt(max(At, 1e-12) / math.pi), **_gm_kw)
        except Exception as exc:                # no silent fall-back to another motor model
            raise RuntimeError(f"RocketPy SolidMotor construction failed for the BATES design {_d['N']} x "
                               f"{_d['L']:.3f} m grains: {exc}") from exc
    else:
        motor = _make_generic_motor(thrust_source)
        try:
            _test_rocket = _RPRocket(radius=radius, mass=1.0, inertia=(1.0, 1.0, 1.0),
                                      power_off_drag=0.45, power_on_drag=0.45, center_of_mass_without_motor=0.0)
            _test_rocket.add_motor(motor, position=0.0)
            _test_rocket.add_nose(length=0.1, kind="ogive", position=0.1)
            _test_rocket.add_trapezoidal_fins(n=3, root_chord=0.1, tip_chord=0.05, span=0.1, position=0.0)
        except (ValueError, Exception):
            ts = thrust_source
            t0_, t1_ = ts[0][0], ts[-1][0]
            total_imp_ = sum(0.5 * (ts[i][1] + ts[i - 1][1]) * (ts[i][0] - ts[i - 1][0]) for i in range(1, len(ts)))
            f_peak_ = max(f for _, f in ts)
            knots_ = [0.0, 0.10, 0.20, 0.30, 0.85, 0.90, 1.0]
            f_shape_ = [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0]
            raw_ts_ = [[t0_ + r * (t1_ - t0_), f_peak_ * f] for r, f in zip(knots_, f_shape_, strict=True)]
            raw_imp_ = sum(0.5 * (raw_ts_[i][1] + raw_ts_[i - 1][1]) * (raw_ts_[i][0] - raw_ts_[i - 1][0])
                           for i in range(1, len(raw_ts_)))
            scale_ = total_imp_ / max(raw_imp_, 1e-9)
            motor = _make_generic_motor([[t, f * scale_] for t, f in raw_ts_])

    Ixx = burnout_dry_mass * (3.0 * radius ** 2 + length ** 2) / 12.0
    Izz = burnout_dry_mass * radius ** 2 / 2.0
    # Use Mach-dependent drag surfaces if provided, otherwise fall back to scalar cd.
    # Power-on drag uses plume base-bleed recompression; power-off coast uses strictly geometric base area.
    drag_on_surface = drag_table if drag_table is not None else cd
    drag_off_surface = power_off_drag_table if power_off_drag_table is not None else drag_on_surface
    rocket = _RPRocket(radius=radius, mass=burnout_dry_mass, inertia=(Ixx, Ixx, Izz),
                        power_off_drag=drag_off_surface, power_on_drag=drag_on_surface,
                        center_of_mass_without_motor=CG_FORWARD_SHIFT_FRACTION * length)
    rocket.add_motor(motor, position=-0.5 * length)
    rocket.add_nose(length=nose_length, kind="ogive", position=0.5 * length)
    rocket.add_trapezoidal_fins(n=FIN_COUNT, root_chord=FIN_ROOT_CHORD_TO_DIAMETER * diameter,
                                 tip_chord=FIN_TIP_CHORD_TO_DIAMETER * diameter,
                                 span=FIN_SPAN_TO_DIAMETER * diameter, position=-0.5 * length + 0.02)
    return rocket


# ---------------------------------------------------------------------------
# US STANDARD ATMOSPHERE 1976, 0 - 1000 km  (v15)
# ---------------------------------------------------------------------------
# Replaces the ICAO layer model that held T = 186.87 K flat above 86 km (real kinetic temperature rises to 360 K at
# 120 km, 855 K at 200 km and ~1000 K above 400 km, and the mean molecular weight falls from 28.96 to ~16 g/mol, so
# density above 100 km was wrong by large factors). The tables below are the U.S. Standard Atmosphere 1976
# (NASA-TM-X-74335) at GEOMETRIC altitude, generated with the `ussa1976` package (v0.3.4) and embedded so the script
# has no extra dependency: 421 nodes (1 km to 200 km, 2 km to 400 km, 5 km to 1000 km) of kinetic temperature T,
# pressure p and density rho. Between nodes ln p, ln rho and T are PCHIP (C1, monotone) interpolants. Above 1000 km
# (USSA-76 ends there) p and rho continue with the top-node scale heights and T stays at its ~1000 K asymptote, which
# keeps everything strictly positive for flights whose apogee exceeds 1000 km; that extrapolation is NOT part of USSA-76
# (density there is < 1e-14 kg/m^3, so it cannot affect the trajectory).
#
# Both solvers read THIS atmosphere: the 1-DOF solver calls _isa_pressure/_isa_density/isa_speed_of_sound, and
# build_environment tabulates the very same interpolants for RocketPy's custom_atmosphere. Because RocketPy derives
# density as p/(R_dry T) and sound speed as sqrt(1.4 R_dry T), it is fed the MOLECULAR-SCALE temperature
# T_M = p/(rho R_dry) (= T up to 86 km, where the mean molecular weight is constant), which makes its density and
# speed of sound equal to USSA-76's:  a(z) = sqrt(1.4 p/rho)  (a formal definition only up to 86 km; above it is used
# purely so Mach-dependent drag stays smooth). This is a mean, quiet-conditions atmosphere: no solar-activity,
# seasonal or diurnal variation (density at 300-600 km varies by more than an order of magnitude with the solar cycle,
# which MSISE-90/NRLMSIS would capture).
# ---------------------------------------------------------------------------
_USSA76_Z_KM = np.array([
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41,
    42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65,
    66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82, 83,
    84, 85, 86, 87, 88, 89,
    90, 91, 92, 93, 94, 95,
    96, 97, 98, 99, 100, 101,
    102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119,
    120, 121, 122, 123, 124, 125,
    126, 127, 128, 129, 130, 131,
    132, 133, 134, 135, 136, 137,
    138, 139, 140, 141, 142, 143,
    144, 145, 146, 147, 148, 149,
    150, 151, 152, 153, 154, 155,
    156, 157, 158, 159, 160, 161,
    162, 163, 164, 165, 166, 167,
    168, 169, 170, 171, 172, 173,
    174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185,
    186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197,
    198, 199, 200, 202, 204, 206,
    208, 210, 212, 214, 216, 218,
    220, 222, 224, 226, 228, 230,
    232, 234, 236, 238, 240, 242,
    244, 246, 248, 250, 252, 254,
    256, 258, 260, 262, 264, 266,
    268, 270, 272, 274, 276, 278,
    280, 282, 284, 286, 288, 290,
    292, 294, 296, 298, 300, 302,
    304, 306, 308, 310, 312, 314,
    316, 318, 320, 322, 324, 326,
    328, 330, 332, 334, 336, 338,
    340, 342, 344, 346, 348, 350,
    352, 354, 356, 358, 360, 362,
    364, 366, 368, 370, 372, 374,
    376, 378, 380, 382, 384, 386,
    388, 390, 392, 394, 396, 398,
    400, 405, 410, 415, 420, 425,
    430, 435, 440, 445, 450, 455,
    460, 465, 470, 475, 480, 485,
    490, 495, 500, 505, 510, 515,
    520, 525, 530, 535, 540, 545,
    550, 555, 560, 565, 570, 575,
    580, 585, 590, 595, 600, 605,
    610, 615, 620, 625, 630, 635,
    640, 645, 650, 655, 660, 665,
    670, 675, 680, 685, 690, 695,
    700, 705, 710, 715, 720, 725,
    730, 735, 740, 745, 750, 755,
    760, 765, 770, 775, 780, 785,
    790, 795, 800, 805, 810, 815,
    820, 825, 830, 835, 840, 845,
    850, 855, 860, 865, 870, 875,
    880, 885, 890, 895, 900, 905,
    910, 915, 920, 925, 930, 935,
    940, 945, 950, 955, 960, 965,
    970, 975, 980, 985, 990, 995,
    1000,
])
_USSA76_T_K = np.array([
    288.15, 281.651022, 275.154089, 268.659198, 262.16635, 255.675543,
    249.186776, 242.700049, 236.21536, 229.732708, 223.252093, 216.773513,
    216.65, 216.65, 216.65, 216.65, 216.65, 216.65,
    216.65, 216.65, 216.65, 217.580854, 218.574123, 219.567082,
    220.559729, 221.552065, 222.54409, 223.535804, 224.527208, 225.518301,
    226.509084, 227.499556, 228.489719, 230.972799, 233.743519, 236.513372,
    239.282358, 242.050479, 244.817733, 247.584122, 250.349646, 253.114306,
    255.878101, 258.641033, 261.403101, 264.164307, 266.92465, 269.684131,
    270.65, 270.65, 270.65, 270.65, 269.031382, 266.277065,
    263.523608, 260.771009, 258.019269, 255.268387, 252.518362, 249.769195,
    247.020885, 244.273431, 241.526833, 238.781091, 236.036204, 233.292172,
    230.548995, 227.806672, 225.065202, 222.324585, 219.584822, 216.845911,
    214.262751, 212.307603, 210.353063, 208.399131, 206.445806, 204.493088,
    202.540978, 200.589474, 198.638576, 196.688285, 194.738599, 192.789519,
    190.841044, 188.893174, 186.945908, 186.8673, 186.8673, 186.8673,
    186.8673, 186.8673, 186.963311, 187.252074, 187.735801, 188.418276,
    189.305007, 190.403457, 191.723389, 193.277346, 195.081344, 197.155874,
    199.527375, 202.230497, 205.311685, 208.835194, 212.893898, 217.630607,
    223.286034, 230.331167, 239.999727, 252, 264, 276,
    288, 300, 312, 324, 336, 348,
    360, 371.886382, 383.548436, 394.990465, 406.216683, 417.231225,
    428.038147, 438.641423, 449.044951, 459.252553, 469.267978, 479.094901,
    488.736926, 498.197586, 507.480347, 516.588606, 525.525697, 534.294886,
    542.899379, 551.342316, 559.626779, 567.75579, 575.732312, 583.559251,
    591.239455, 598.775721, 606.170787, 613.427341, 620.548019, 627.535404,
    634.392033, 641.12039, 647.722913, 654.201993, 660.559974, 666.799155,
    672.921792, 678.930096, 684.826236, 690.612338, 696.29049, 701.862736,
    707.331084, 712.697502, 717.96392, 723.13223, 728.20429, 733.18192,
    738.066906, 742.861001, 747.565921, 752.183353, 756.714948, 761.162328,
    765.527083, 769.810772, 774.014925, 778.141042, 782.190594, 786.165025,
    790.065751, 793.894159, 797.651613, 801.339448, 804.958975, 808.511479,
    811.99822, 815.420436, 818.77934, 822.076122, 825.311948, 828.487964,
    831.605293, 834.665037, 837.668277, 840.616072, 843.509462, 846.349468,
    849.13709, 851.87331, 854.559091, 859.783095, 864.816447, 869.666213,
    874.339195, 878.841937, 883.180739, 887.361663, 891.390544, 895.272998,
    899.014431, 902.620044, 906.094847, 909.44366, 912.671122, 915.7817,
    918.779693, 921.669241, 924.454328, 927.138791, 929.726321, 932.220474,
    934.624673, 936.942213, 939.176268, 941.329892, 943.406026, 945.407502,
    947.337049, 949.197291, 950.990757, 952.719883, 954.387012, 955.994403,
    957.54423, 959.038588, 960.479493, 961.868887, 963.208641, 964.500557,
    965.74637, 966.94775, 968.106309, 969.223597, 970.301106, 971.340276,
    972.342493, 973.309091, 974.241357, 975.14053, 976.007802, 976.844323,
    977.651202, 978.429505, 979.180261, 979.90446, 980.603056, 981.276969,
    981.927085, 982.554258, 983.15931, 983.743034, 984.306193, 984.849525,
    985.373737, 985.879515, 986.367515, 986.838374, 987.292702, 987.73109,
    988.154106, 988.562296, 988.956191, 989.336297, 989.703105, 990.057089,
    990.398703, 990.728387, 991.046563, 991.353642, 991.650014, 991.936061,
    992.212146, 992.478624, 992.735833, 992.9841, 993.223743, 993.455065,
    993.67836, 993.893911, 994.101991, 994.302863, 994.49678, 994.683988,
    994.864721, 995.039209, 995.207669, 995.370314, 995.527348, 995.678967,
    995.825361, 996.169671, 996.485137, 996.774212, 997.039137, 997.281961,
    997.504556, 997.708634, 997.895758, 998.067358, 998.224743, 998.369107,
    998.501546, 998.623058, 998.73456, 998.83689, 998.930812, 999.017029,
    999.096183, 999.168861, 999.235602, 999.296897, 999.353199, 999.40492,
    999.452438, 999.496102, 999.536227, 999.573106, 999.607005, 999.638169,
    999.666822, 999.693169, 999.717399, 999.739685, 999.760185, 999.779044,
    999.796396, 999.812364, 999.827058, 999.840584, 999.853034, 999.864496,
    999.87505, 999.884768, 999.893718, 999.901962, 999.909555, 999.916551,
    999.922997, 999.928937, 999.934411, 999.939457, 999.944108, 999.948395,
    999.952349, 999.955995, 999.959357, 999.962458, 999.965318, 999.967957,
    999.970392, 999.972639, 999.974712, 999.976626, 999.978392, 999.980023,
    999.981529, 999.982919, 999.984203, 999.985389, 999.986484, 999.987496,
    999.988431, 999.989294, 999.990093, 999.99083, 999.991512, 999.992142,
    999.992725, 999.993264, 999.993762, 999.994223, 999.994649, 999.995043,
    999.995408, 999.995745, 999.996057, 999.996346, 999.996613, 999.996861,
    999.99709, 999.997302, 999.997498, 999.99768, 999.997849, 999.998005,
    999.998149, 999.998283, 999.998407, 999.998522, 999.998628, 999.998727,
    999.998818, 999.998903, 999.998982, 999.999054, 999.999122, 999.999185,
    999.999243, 999.999297, 999.999347, 999.999393, 999.999436, 999.999476,
    999.999513, 999.999547, 999.999579, 999.999609, 999.999636, 999.999662,
    999.999686,
])
_USSA76_P_PA = np.array([
    101325, 89876.2758, 79501.4078, 70121.1397, 61660.4174, 54048.2565,
    47217.611, 41105.2434, 35651.5958, 30800.6633, 26499.8671, 22699.9311,
    19399.4205, 16579.5992, 14170.3545, 12111.8032, 10352.8112, 8849.71255,
    7565.21736, 6467.4789, 5529.29786, 4728.92964, 4047.48865, 3466.85649,
    2971.73765, 2549.2148, 2188.37014, 1879.96854, 1616.19195, 1390.41678,
    1197.027, 1031.25723, 889.060742, 767.306186, 663.410136, 574.591937,
    498.520412, 433.246396, 377.136678, 328.819952, 287.142485, 251.13168,
    219.966049, 192.950425, 169.495451, 149.100569, 131.339891, 115.850429,
    102.295018, 90.3362394, 79.7785954, 70.4575619, 62.2143453, 54.8733382,
    48.3373152, 42.5248303, 37.3619766, 32.7817537, 28.723484, 25.1322718,
    21.9585045, 19.1573921, 16.688543, 14.5155721, 12.6057412, 10.9296282,
    9.46082216, 8.17564452, 7.05289293, 6.07360656, 5.22085144, 4.47952405,
    3.83621482, 3.28018851, 2.80083144, 2.3881207, 2.03327085, 1.72859029,
    1.46735317, 1.24368535, 1.052463, 0.889222429, 0.750080089, 0.631661679,
    0.531039313, 0.445675965, 0.373376385, 0.312588375, 0.261736192, 0.219196888,
    0.183607424, 0.153826546, 0.128902115, 0.108048815, 0.090606876, 0.0760215035,
    0.0638283991, 0.0536400219, 0.0451318364, 0.0380274415, 0.0320942405, 0.0272670893,
    0.0232176955, 0.0198139022, 0.0169517427, 0.0145441108, 0.0125180899, 0.0108127381,
    0.00937730226, 0.00816990498, 0.00715709158, 0.00631187462, 0.00560279321, 0.00500277129,
    0.00449093614, 0.00405113221, 0.00367075398, 0.00333980667, 0.00305028049, 0.00279569951,
    0.00257078528, 0.00237118364, 0.00219323279, 0.0020338968, 0.00189065749, 0.00176141163,
    0.00164439122, 0.00153810116, 0.00144126992, 0.00135281042, 0.00127178855, 0.00119739788,
    0.00112893907, 0.00106580309, 0.00100745748, 0.000953434955, 0.000903324009, 0.000856761052,
    0.000813423829, 0.000773025883, 0.000735311868, 0.000700053565, 0.000667046485, 0.000636106965,
    0.000607069663, 0.000579785404, 0.000554119319, 0.00052994922, 0.000507164199, 0.000485663396,
    0.000465358278, 0.000446322672, 0.000428130941, 0.000410788668, 0.000394592578, 0.000379095149,
    0.000364312841, 0.000350443302, 0.000337156596, 0.000324459675, 0.000312511647, 0.000301053272,
    0.000290073628, 0.000279724266, 0.000269789002, 0.000260250339, 0.000251227265, 0.000242569371,
    0.000234249152, 0.000226334825, 0.00021875486, 0.000211464068, 0.000204491252, 0.000197826148,
    0.000191410028, 0.000185242602, 0.000179358106, 0.000173689089, 0.000168226912, 0.000163000105,
    0.000157972359, 0.000153124578, 0.000148460939, 0.000143986145, 0.000139668644, 0.000135502296,
    0.000131501231, 0.000127643341, 0.000123918195, 0.000120324502, 0.000116866549, 0.000113525645,
    0.00011029734, 0.000107183697, 0.000104178654, 0.000101273324, 9.84639702e-05, 9.57524673e-05,
    9.3130632e-05, 9.05941353e-05, 8.8139968e-05, 8.34717123e-05, 7.90970614e-05, 7.49956586e-05,
    7.11472641e-05, 6.75318101e-05, 6.41353096e-05, 6.09381209e-05, 5.79315227e-05, 5.50957094e-05,
    5.24267502e-05, 4.99045622e-05, 4.75283049e-05, 4.52801242e-05, 4.31588311e-05, 4.11505755e-05,
    3.92520792e-05, 3.74546438e-05, 3.57514219e-05, 3.41398364e-05, 3.26082566e-05, 3.11600153e-05,
    2.97807048e-05, 2.84746271e-05, 2.72325487e-05, 2.60522131e-05, 2.49323552e-05, 2.38635079e-05,
    2.28503586e-05, 2.18829862e-05, 2.09632475e-05, 2.00883159e-05, 1.92518427e-05, 1.84577192e-05,
    1.76978049e-05, 1.69739514e-05, 1.62849727e-05, 1.56240589e-05, 1.49957374e-05, 1.43946335e-05,
    1.3819777e-05, 1.32728e-05, 1.27470218e-05, 1.22456257e-05, 1.17675128e-05, 1.13072147e-05,
    1.08687434e-05, 1.04491835e-05, 1.00459463e-05, 9.66155271e-06, 9.29267812e-06, 8.93858529e-06,
    8.60081118e-06, 8.27595473e-06, 7.96431539e-06, 7.66685022e-06, 7.38033624e-06, 7.10547519e-06,
    6.84296056e-06, 6.58993679e-06, 6.3470238e-06, 6.11489434e-06, 5.89119571e-06, 5.67610623e-06,
    5.47045965e-06, 5.27249738e-06, 5.08169836e-06, 4.89918877e-06, 4.72385967e-06, 4.55431566e-06,
    4.39206577e-06, 4.23667761e-06, 4.0857732e-06, 3.94130166e-06, 3.80294436e-06, 3.6689871e-06,
    3.54014823e-06, 3.4167162e-06, 3.29780957e-06, 3.18274317e-06, 3.07246787e-06, 2.96675264e-06,
    2.86398087e-06, 2.76532407e-06, 2.6707178e-06, 2.57940405e-06, 2.49102481e-06, 2.40625016e-06,
    2.32491047e-06, 2.24583949e-06, 2.16977972e-06, 2.09678337e-06, 2.0264944e-06, 1.95817115e-06,
    1.8925846e-06, 1.8296087e-06, 1.76866571e-06, 1.70966899e-06, 1.65300904e-06, 1.59857965e-06,
    1.54570332e-06, 1.42184168e-06, 1.30839214e-06, 1.20492322e-06, 1.10988736e-06, 1.02292749e-06,
    9.4346633e-07, 8.70243269e-07, 8.03378839e-07, 7.4189055e-07, 6.85472307e-07, 6.33789421e-07,
    5.86112906e-07, 5.42535026e-07, 5.02239021e-07, 4.6535161e-07, 4.31321895e-07, 4.00057296e-07,
    3.71266725e-07, 3.4473856e-07, 3.20342712e-07, 2.9780295e-07, 2.77084795e-07, 2.57910818e-07,
    2.40289191e-07, 2.23961059e-07, 2.08946822e-07, 1.95026194e-07, 1.82210833e-07, 1.70328915e-07,
    1.59370622e-07, 1.49216721e-07, 1.39829021e-07, 1.31141074e-07, 1.23083484e-07, 1.15640219e-07,
    1.08710565e-07, 1.02324972e-07, 9.63530515e-08, 9.08489169e-08, 8.57092786e-08, 8.09509905e-08,
    7.65242406e-08, 7.24012798e-08, 6.85821724e-08, 6.50010858e-08, 6.16868557e-08, 5.85820306e-08,
    5.56928634e-08, 5.30013184e-08, 5.04758568e-08, 4.81306193e-08, 4.59239241e-08, 4.38655294e-08,
    4.19419652e-08, 4.01298397e-08, 3.84408087e-08, 3.68487326e-08, 3.53550246e-08, 3.39585114e-08,
    3.26331176e-08, 3.13928299e-08, 3.02247958e-08, 2.91188185e-08, 2.80810784e-08, 2.70974021e-08,
    2.61672777e-08, 2.52921501e-08, 2.44578313e-08, 2.36693049e-08, 2.29253486e-08, 2.22125631e-08,
    2.15386188e-08, 2.09004304e-08, 2.02875851e-08, 1.97068515e-08, 1.9155089e-08, 1.86241571e-08,
    1.81196746e-08, 1.76391881e-08, 1.71755215e-08, 1.67337875e-08, 1.63124314e-08, 1.59043434e-08,
    1.5514571e-08, 1.51419156e-08, 1.47807136e-08, 1.44342536e-08, 1.41022283e-08, 1.3780587e-08,
    1.3470478e-08, 1.31726335e-08, 1.28845602e-08, 1.26051759e-08, 1.23362921e-08, 1.20769114e-08,
    1.18236847e-08, 1.15795172e-08, 1.1343912e-08, 1.11140517e-08, 1.08911333e-08, 1.06756769e-08,
    1.04664864e-08, 1.02619701e-08, 1.00640052e-08, 9.87226904e-09, 9.68446264e-09, 9.50179128e-09,
    9.32464053e-09, 9.15233493e-09, 8.98312847e-09, 8.8188481e-09, 8.65927623e-09, 8.50307636e-09,
    8.35022784e-09, 8.20161605e-09, 8.05706516e-09, 7.91484499e-09, 7.77604845e-09, 7.64093385e-09,
    7.5093573e-09,
])
_USSA76_RHO = np.array([
    1.22500023, 1.11165984, 1.00655388, 0.909254442, 0.819346669, 0.73642866,
    0.660111347, 0.590018379, 0.525786003, 0.467062948, 0.413510306, 0.364801406,
    0.311937971, 0.26659593, 0.22785586, 0.194754855, 0.16647069, 0.142301229,
    0.121646858, 0.10399549, 0.088909767, 0.0757147263, 0.0645097077, 0.0550055884,
    0.0469377674, 0.0400837929, 0.0342564926, 0.0292982491, 0.0250762242, 0.0214783734,
    0.0184101151, 0.0157915454, 0.013555107, 0.0115730023, 0.00988736813, 0.00846334426,
    0.00725789105, 0.00623544126, 0.0053665364, 0.00462672356, 0.00399566117, 0.003456392,
    0.00299475097, 0.0025988816, 0.00225884011, 0.00196627087, 0.00171413945, 0.00149651279,
    0.00131669332, 0.00116276555, 0.00102687253, 0.00090689657, 0.000805611715, 0.000717903052,
    0.00063900047, 0.000568095648, 0.000504447395, 0.000447376667, 0.000396261914, 0.00035053473,
    0.000309675798, 0.000273211098, 0.000240708383, 0.000211773885, 0.00018604926, 0.000163208736,
    0.000142956473, 0.000125024101, 0.000109168444, 9.5169403e-05, 8.28280045e-05, 7.19645834e-05,
    6.23726824e-05, 5.38234381e-05, 4.63848667e-05, 3.99207369e-05, 3.43105239e-05, 2.94477159e-05,
    2.52382903e-05, 2.1599344e-05, 1.84578633e-05, 1.57496206e-05, 1.3418185e-05, 1.14140374e-05,
    9.69377801e-06, 8.2194192e-06, 6.95775388e-06, 5.82393083e-06, 4.87514066e-06, 4.0811016e-06,
    3.41644939e-06, 2.8599947e-06, 2.39286658e-06, 2.00009912e-06, 1.6703724e-06, 1.39397354e-06,
    1.16261137e-06, 9.69232857e-07, 8.07839312e-07, 6.73292014e-07, 5.61226496e-07, 4.70215116e-07,
    3.94199602e-07, 3.30637909e-07, 2.77501539e-07, 2.33076057e-07, 1.95912133e-07, 1.64780989e-07,
    1.38629901e-07, 1.16523445e-07, 9.74909432e-08, 8.14888667e-08, 6.87196541e-08, 5.84225269e-08,
    5.00377514e-08, 4.31485019e-08, 3.74409809e-08, 3.26762067e-08, 2.86701997e-08, 2.52799111e-08,
    2.23930895e-08, 1.99268101e-08, 1.7812246e-08, 1.59882498e-08, 1.44060889e-08, 1.30265931e-08,
    1.18180263e-08, 1.07544846e-08, 9.81467608e-09, 8.98098496e-09, 8.23874678e-09, 7.57568296e-09,
    6.98145639e-09, 6.4473197e-09, 5.96583497e-09, 5.53064896e-09, 5.13631167e-09, 4.77812905e-09,
    4.4520428e-09, 4.15453156e-09, 3.88252947e-09, 3.63335857e-09, 3.40467253e-09, 3.1944095e-09,
    3.00075254e-09, 2.82209624e-09, 2.65701842e-09, 2.50425611e-09, 2.3626851e-09, 2.23130238e-09,
    2.10921179e-09, 1.9963629e-09, 1.89040916e-09, 1.79107368e-09, 1.69938647e-09, 1.61308299e-09,
    1.53201297e-09, 1.45680977e-09, 1.385859e-09, 1.31902509e-09, 1.2568079e-09, 1.19798525e-09,
    1.14238923e-09, 1.09050802e-09, 1.041363e-09, 9.94791427e-10, 9.51164812e-10, 9.09813423e-10,
    8.7055892e-10, 8.33588609e-10, 7.98566882e-10, 7.6526772e-10, 7.3374254e-10, 7.03901663e-10,
    6.75486625e-10, 6.48454503e-10, 6.22884774e-10, 5.98503654e-10, 5.75248216e-10, 5.53183495e-10,
    5.32155924e-10, 5.12074234e-10, 4.92926685e-10, 4.74704025e-10, 4.57281044e-10, 4.40617591e-10,
    4.24738231e-10, 4.09554896e-10, 3.95018131e-10, 3.81107733e-10, 3.67820843e-10, 3.55087325e-10,
    3.42880697e-10, 3.31193507e-10, 3.19996288e-10, 3.09252745e-10, 2.98941712e-10, 2.89056644e-10,
    2.79566663e-10, 2.70451198e-10, 2.61693449e-10, 2.45196221e-10, 2.29943942e-10, 2.15825057e-10,
    2.02745279e-10, 1.90605373e-10, 1.79338039e-10, 1.6885392e-10, 1.59107744e-10, 1.50016186e-10,
    1.4155292e-10, 1.33639154e-10, 1.26260746e-10, 1.19350436e-10, 1.12894716e-10, 1.06842128e-10,
    1.01174467e-10, 9.5858248e-11, 9.08663307e-11, 8.61848793e-11, 8.17745691e-11, 7.7639604e-11,
    7.37344359e-11, 7.00666919e-11, 6.6606643e-11, 6.33443623e-11, 6.02729249e-11, 5.73636144e-11,
    5.46261138e-11, 5.20313404e-11, 4.95817797e-11, 4.72677119e-11, 4.50705569e-11, 4.29984601e-11,
    4.10287347e-11, 3.91645084e-11, 3.74012169e-11, 3.57203384e-11, 3.41319459e-11, 3.26214355e-11,
    3.11853337e-11, 2.98266108e-11, 2.85279803e-11, 2.7296349e-11, 2.61281982e-11, 2.5009625e-11,
    2.3949569e-11, 2.29403934e-11, 2.19753741e-11, 2.10599078e-11, 2.01856412e-11, 1.93503858e-11,
    1.85572634e-11, 1.77979588e-11, 1.70727928e-11, 1.63835903e-11, 1.57226276e-11, 1.50912075e-11,
    1.44905988e-11, 1.39140611e-11, 1.3362752e-11, 1.28379338e-11, 1.23341134e-11, 1.18514935e-11,
    1.13917272e-11, 1.09507309e-11, 1.05271954e-11, 1.01234394e-11, 9.73687266e-12, 9.36431421e-12,
    9.00892791e-12, 8.66963973e-12, 8.34119069e-12, 8.02769452e-12, 7.72835365e-12, 7.43939393e-12,
    7.16227446e-12, 6.89752509e-12, 6.64318706e-12, 6.39773788e-12, 6.1631278e-12, 5.9387978e-12,
    5.72128152e-12, 5.51299473e-12, 5.3137447e-12, 5.12189286e-12, 4.93664911e-12, 4.75936855e-12,
    4.58965291e-12, 4.42504431e-12, 4.26704959e-12, 4.11574036e-12, 3.97034788e-12, 3.82931759e-12,
    3.69420866e-12, 3.56473304e-12, 3.43968251e-12, 3.31885921e-12, 3.20303833e-12, 3.0919805e-12,
    2.98428943e-12, 2.73279598e-12, 2.50342699e-12, 2.29508972e-12, 2.10448516e-12, 1.93073699e-12,
    1.77254833e-12, 1.62729267e-12, 1.49510222e-12, 1.37394273e-12, 1.2631316e-12, 1.16193966e-12,
    1.06887961e-12, 9.84076108e-13, 9.05892942e-13, 8.34533542e-13, 7.68894473e-13, 7.08763956e-13,
    6.53552053e-13, 6.02820423e-13, 5.56297768e-13, 5.13447181e-13, 4.74179806e-13, 4.37948905e-13,
    4.04753565e-13, 3.74091368e-13, 3.45986928e-13, 3.20015316e-13, 2.96186653e-13, 2.74170595e-13,
    2.53938941e-13, 2.35262061e-13, 2.18060989e-13, 2.02205576e-13, 1.87561483e-13, 1.74092081e-13,
    1.61608261e-13, 1.50158134e-13, 1.39501738e-13, 1.29729768e-13, 1.20653012e-13, 1.12295965e-13,
    1.04565752e-13, 9.7409106e-14, 9.08211953e-14, 8.46840482e-14, 7.90427746e-14, 7.37952874e-14,
    6.89483045e-14, 6.44674897e-14, 6.02967863e-14, 5.64559344e-14, 5.28732424e-14, 4.95614356e-14,
    4.64954607e-14, 4.36351537e-14, 4.09959979e-14, 3.85342912e-14, 3.62496916e-14, 3.4137615e-14,
    3.21562963e-14, 3.0324411e-14, 2.86205052e-14, 2.70276686e-14, 2.55526993e-14, 2.41734105e-14,
    2.28873114e-14, 2.16944589e-14, 2.05738199e-14, 1.95305507e-14, 1.85612757e-14, 1.76471248e-14,
    1.67966086e-14, 1.60042864e-14, 1.52560268e-14, 1.45589379e-14, 1.39079248e-14, 1.32923539e-14,
    1.27177432e-14, 1.21801658e-14, 1.16707189e-14, 1.1194178e-14, 1.07478926e-14, 1.03235937e-14,
    9.92583226e-15, 9.55256287e-15, 9.19747334e-15, 8.86321366e-15, 8.54881542e-15, 8.24988414e-15,
    7.96700037e-15, 7.70029509e-15, 7.44704355e-15, 7.20589034e-15, 6.97797878e-15, 6.76202787e-15,
    6.55491538e-15, 6.35869634e-15, 6.1726033e-15, 5.99411723e-15, 5.82391064e-15, 5.66209519e-15,
    5.50750628e-15, 5.35875719e-15, 5.21700261e-15, 5.08178052e-15, 4.95128718e-15, 4.82619955e-15,
    4.7066022e-15, 4.59186995e-15, 4.48070956e-15, 4.37419385e-15, 4.2720385e-15, 4.17326895e-15,
    4.07777321e-15, 3.98599958e-15, 3.89773144e-15, 3.81182796e-15, 3.72887454e-15, 3.64894128e-15,
    3.57186164e-15,
])
_G0_ISA = 9.80665                       # kept for reference; the gravity model itself is gravity_at() (unchanged)
_ATM_INTERP: dict = {}


def _atm_interpolants() -> dict:
    """Lazily-built PCHIP interpolants (ln p, ln rho, T) over geometric altitude in metres."""
    if not _ATM_INTERP:
        from scipy.interpolate import PchipInterpolator
        z = _USSA76_Z_KM * 1000.0
        _ATM_INTERP["lnp"] = PchipInterpolator(z, np.log(_USSA76_P_PA))
        _ATM_INTERP["lnrho"] = PchipInterpolator(z, np.log(_USSA76_RHO))
        _ATM_INTERP["T"] = PchipInterpolator(z, _USSA76_T_K)
        _ATM_INTERP["z_top"] = float(z[-1])
        _ATM_INTERP["dlnp_top"] = float((np.log(_USSA76_P_PA[-1]) - np.log(_USSA76_P_PA[-2])) / (z[-1] - z[-2]))
        _ATM_INTERP["dlnrho_top"] = float((np.log(_USSA76_RHO[-1]) - np.log(_USSA76_RHO[-2])) / (z[-1] - z[-2]))
    return _ATM_INTERP


def ussa76(h):
    """(p [Pa], rho [kg/m^3], T_kinetic [K]) at geometric altitude h [m] (scalar or array). Clamped at h >= 0; above
    1000 km exponential continuation (see the section comment)."""
    ip = _atm_interpolants()
    h = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
    hc = np.minimum(h, ip["z_top"])
    over = h - hc
    lnp = ip["lnp"](hc) + ip["dlnp_top"] * over
    lnrho = ip["lnrho"](hc) + ip["dlnrho_top"] * over
    return np.exp(lnp), np.exp(lnrho), ip["T"](hc)


def _isa_pressure(h: float) -> float:
    """Ambient pressure [Pa] at geometric altitude h [m] (USSA-76)."""
    return float(ussa76(h)[0])


def calculate_mission_atmospheric_pressure(target_altitude_m: Union[float, Real]) -> dict:
    """Calculate the design-point ambient pressure at a target altitude.

    This is a design-layer lookup only; it does not create or modify a
    trajectory. The pressure comes directly from the simulator's existing
    USSA-76 atmosphere implementation, including its documented continuation
    above 1000 km.
    """
    if isinstance(target_altitude_m, (bool, np.bool_)) or not isinstance(target_altitude_m, Real):
        raise TypeError("target_altitude_m must be a finite real number in metres")
    target_alt_f = float(target_altitude_m)
    if not math.isfinite(target_alt_f):
        raise ValueError("target_altitude_m must be finite")
    if target_alt_f < 0.0:
        raise ValueError("target_altitude_m must be non-negative")

    target_pressure_pa = float(ussa76(target_alt_f)[0])
    return {
        "targetAltitudeM": target_alt_f,
        "targetPressurePa": target_pressure_pa,
        "atmosphericModel": "USSA-76 PCHIP with exponential continuation above 1000 km",
        "calculationType": "design-point atmospheric pressure lookup",
    }


def _isa_density(h: float) -> float:
    """Air density [kg/m^3] at geometric altitude h [m] (USSA-76)."""
    return float(ussa76(h)[1])


def isa_temperature(z):
    """USSA-76 KINETIC temperature T(z) in K at geometric altitude z (m above MSL); rises to ~1000 K, never flat."""
    T = ussa76(z)[2]
    return float(T) if np.ndim(T) == 0 else T


def isa_molecular_scale_temperature(z):
    """T_M = p / (rho R_dry) in K: equals the kinetic temperature up to 86 km and is what RocketPy must be given so its
    p/(R T) density equals the USSA-76 density."""
    p, rho, _T = ussa76(z)
    T_M = p / (rho * _R_AIR)
    return float(T_M) if np.ndim(T_M) == 0 else T_M


def isa_speed_of_sound(z_arr):
    """a(z) = sqrt(gamma_air p / rho) in m/s (z in metres above MSL; scalar or array). With USSA-76 this is exact up to
    86 km and a smooth continuation above it (the same expression RocketPy evaluates from the tabulated T_M)."""
    p, rho, _T = ussa76(z_arr)
    a = np.sqrt(_GAMMA_AIR * p / rho)
    return float(a) if np.ndim(a) == 0 else a


# ---------------------------------------------------------------------------
# _MockFlight — thin wrapper around 1-DOF arrays that exposes the same
# attribute / method interface as a RocketPy Flight object so that
# sample_pressure / sample_altitude / sample_velocity work unchanged.
# ---------------------------------------------------------------------------
class _MockFlight:
    """Minimal duck-type of rocketpy.Flight backed by 1-DOF numpy arrays."""

    def __init__(self, t_arr, h_agl_arr, v_arr, p_arr, a_arr, elevation):
        self._t  = np.asarray(t_arr,     dtype=float)
        self._h  = np.asarray(h_agl_arr, dtype=float)   # AGL
        self._v  = np.asarray(v_arr,     dtype=float)   # vertical speed (m/s)
        self._p  = np.asarray(p_arr,     dtype=float)   # ambient pressure (Pa)
        self._a  = np.asarray(a_arr,     dtype=float)   # acceleration (m/s²)
        self._elev = float(elevation)

        i_ap = int(np.argmax(self._h))
        self.apogee      = float(self._h[i_ap]) + self._elev   # absolute
        self.apogee_time = float(self._t[i_ap])
        self.max_speed   = float(np.max(np.abs(self._v)))
        self.t_final     = float(self._t[-1])

    def _interp(self, arr, t):
        t = float(np.clip(t, self._t[0], self._t[-1]))
        return float(np.interp(t, self._t, arr))

    def z(self, t):        return self._interp(self._h, t) + self._elev
    def speed(self, t):    return abs(self._interp(self._v, t))
    def acceleration(self, t): return self._interp(self._a, t)
    def pressure(self, t): return max(self._interp(self._p, t), 0.0)


# ---------------------------------------------------------------------------
# 1-DOF ISA BALLISTIC TRAJECTORY — guaranteed fallback, never stalls
# ---------------------------------------------------------------------------
def _ballistic_1dof(params: dict, thrust_t, thrust_F, propellant_mass: float, drag_table=None,
                    propellant_mdot=None, power_off_drag_table=None) -> dict:
    """Vertical 1-DOF trajectory: USSA-76 atmosphere (exponential continuation above 1000 km), Mach-dependent Cd (if
    `drag_table` is given, else the scalar `cd`), inverse-square gravity, and propellant burned at the BATES grain's mdot(t)
    when `propellant_mdot` is given (v2; None restores the legacy rule of burning in proportion to delivered thrust). Used as the fast backend for sweeps/sizing and as the fallback whenever
    RocketPy stalls; it returns arrays with the same shape and meaning as rocketpy_trajectory.

        m(t) dv/dt = F(t) - 1/2 rho(h) v|v| Cd(M) A - m(t) g(h)
        dh/dt      = v
        m(t)       = m_dry + m_prop * (1 - I(t)/I_total),   I(t) = integral of F dt

    The integration runs until the apogee EVENT (v crosses zero after burnout), not for a fixed window, so
    burn-time changes can never truncate the flight.
    """
    from scipy.integrate import solve_ivp as _solve_ivp

    elevation  = float(params["elevation"])
    dry_mass   = float(params["dryMass"])
    diameter   = float(params["diameter"])
    cd         = float(params["cd"])
    A_ref      = math.pi * (diameter / 2.0) ** 2
    burn_time  = float(thrust_t[-1])

    # DISC-08: Ablative mass loss coupling for solid motor liner pyrolysis
    couple_ablation = bool(params.get("coupleAblationMass", False))
    m_abl      = float(params.get("ablativeMassLossKg", 0.656 if couple_ablation else 0.0))
    burnout_dry_mass = dry_mass - m_abl if couple_ablation else dry_mass

    thrust_arr = np.maximum(np.asarray(thrust_F, dtype=float), 0.0)
    thrust_t   = np.asarray(thrust_t, dtype=float)
    cum_imp    = np.concatenate([[0.0], np.cumsum(0.5 * (thrust_arr[1:] + thrust_arr[:-1]) * np.diff(thrust_t))])
    total_imp  = max(float(cum_imp[-1]), 1e-9)

    _burn_cutoff_t = float(np.asarray(thrust_t, dtype=float)[-1]) if len(thrust_t) > 0 else 0.0
    if drag_table is not None:
        _dm = np.array([row[0] for row in drag_table], dtype=float)
        _dc = np.array([row[1] for row in drag_table], dtype=float)
        def _cd_on(M): return float(np.interp(M, _dm, _dc))
    else:
        # CRIT-02 PARITY FIX: Default to the physics-based Mach drag table rather than flat subsonic cd,
        # ensuring 1DOF and 6DOF share identical transonic wave drag and hypersonic Newtonian drag.
        _dt = build_mach_drag_table(cd)
        _dm = np.array([row[0] for row in _dt], dtype=float)
        _dc = np.array([row[1] for row in _dt], dtype=float)
        def _cd_on(M): return float(np.interp(M, _dm, _dc))

    if power_off_drag_table is not None:
        _dm_off = np.array([row[0] for row in power_off_drag_table], dtype=float)
        _dc_off = np.array([row[1] for row in power_off_drag_table], dtype=float)
        def _cd_off(M): return float(np.interp(M, _dm_off, _dc_off))
    else:
        _cd_off = _cd_on
    def _cd(M, t_now=0.0): return _cd_on(M) if t_now <= _burn_cutoff_t else _cd_off(M)

    def _thrust(t):
        return float(np.interp(t, thrust_t, thrust_arr, left=0.0, right=0.0))

    # MASS-DEPLETION FIX: when `propellant_mdot=(t_grid, mdot_grain)` is supplied, propellant is consumed at the BATES
    # grain's own mass-generation rate (identical for both nozzles); delivered thrust no longer drives depletion.
    # propellant_mdot=None keeps the legacy thrust-proportional rule (other callers unchanged).
    if propellant_mdot is not None:
        _gt = np.asarray(propellant_mdot[0], dtype=float)
        _gm = np.maximum(np.asarray(propellant_mdot[1], dtype=float), 0.0)
        _gcum = np.concatenate([[0.0], np.cumsum(0.5 * (_gm[1:] + _gm[:-1]) * np.diff(_gt))])

    def _mass(t):
        if t >= burn_time:
            return burnout_dry_mass
        if propellant_mdot is not None:
            consumed = float(np.interp(t, _gt, _gcum))
            frac_burned = consumed / max(float(_gcum[-1]), 1e-9)
            current_dry = dry_mass - m_abl * frac_burned if couple_ablation else dry_mass
            return current_dry + max(propellant_mass - consumed, 0.0)
        frac = 1.0 - float(np.interp(t, thrust_t, cum_imp)) / total_imp
        frac_burned = 1.0 - max(frac, 0.0)
        current_dry = dry_mass - m_abl * frac_burned if couple_ablation else dry_mass
        return current_dry + propellant_mass * max(frac, 0.0)

    grav_model = str(params.get("gravityModel", "inverse_square"))
    def _grav(h):
        return gravity_at(h, model=grav_model)

    def _odes(t, y):
        h, v = y
        h_abs = h + elevation
        rho   = _isa_density(h_abs)
        M     = abs(v) / max(isa_speed_of_sound(h_abs), 1.0)
        F_d   = 0.5 * rho * v * abs(v) * _cd(M, t) * A_ref   # v|v| gives signed drag
        a     = (_thrust(t) - F_d) / _mass(t) - _grav(h_abs)
        return [v, a]

    def _apogee_event(t: float, y: Any) -> float:        # terminal: vertical speed crosses zero going down, after burnout
        return float(y[1]) if t > burn_time else 1.0
    cast(Any, _apogee_event).terminal = True
    cast(Any, _apogee_event).direction = -1

    max_time = burn_time + 5000.0
    sol = _solve_ivp(_odes, [0.0, max_time], [0.0, 0.0], method="RK45",
                     max_step=ODE1D_MAX_STEP, rtol=ODE1D_RTOL, atol=ODE1D_ATOL,
                     dense_output=True, events=_apogee_event)

    t_end  = float(sol.t[-1])
    t_plot = np.linspace(0.0, t_end, N_TRAJECTORY_SAMPLES)
    # make sure the burnout instant is represented exactly on the plot grid
    t_plot = np.unique(np.concatenate([t_plot, [min(burn_time, t_end)]]))
    h_plot = np.maximum(sol.sol(t_plot)[0], 0.0)
    v_plot = sol.sol(t_plot)[1]
    p_plot = np.array([_isa_pressure(hi + elevation) for hi in h_plot])
    a_plot = np.array([_odes(t, [h, v])[1] for t, h, v in zip(t_plot, h_plot, v_plot, strict=True)])

    mock = _MockFlight(t_plot, h_plot, v_plot, p_plot, a_plot, elevation)

    # CRIT-02: Energy & state metrics at burnout for cross-backend parity
    tb = min(burn_time, t_end)
    h_b = float(sol.sol(tb)[0])
    v_b = float(sol.sol(tb)[1])
    vz_burnout = v_b  # 1-DOF is vertical by construction (vz == v)
    apogee_1dof = mock.apogee - elevation
    mu_earth = G0 * (EARTH_RADIUS_M ** 2)
    r_b = EARTH_RADIUS_M + elevation + h_b
    E_b = 0.5 * (v_b ** 2) - mu_earth / r_b
    keplerian_apogee = (-mu_earth / E_b - EARTH_RADIUS_M - elevation) if E_b < 0.0 else float("inf")

    return {
        "t": t_plot, "altitude": h_plot, "velocity": np.abs(v_plot),
        "acceleration": a_plot, "pressure": p_plot,
        "apogee":      apogee_1dof,
        "equivalentVerticalApogee": apogee_1dof,
        "keplerianApogee": keplerian_apogee,
        "crossRangeDriftVelocityBurnout": 0.0,
        "crossRangeDeficitM": 0.0,
        "burnoutAltitude": h_b,
        "burnoutVelocity": v_b,
        "burnoutVz": vz_burnout,
        "vz_burnout": vz_burnout,
        "vz_burn": vz_burnout,
        "burnout_vz": vz_burnout,
        "burnoutDryMassKg": burnout_dry_mass,
        "ablativeMassExpelledKg": m_abl if couple_ablation else 0.0,
        "coupleAblationMass": couple_ablation,
        "apogeeTime":  mock.apogee_time,
        "maxVelocity": mock.max_speed,
        "flightTime":  t_end,
        "_flight":     mock,
        "_backend":    "1dof_isa",
    }


# ---------------------------------------------------------------------------
# THREAD-BASED TIMEOUT HELPER — works on Linux, macOS AND Windows
# (unlike SIGALRM which is Unix-only and cannot interrupt C extensions)
# ---------------------------------------------------------------------------
def _run_with_timeout(fn, args=(), kwargs=None, timeout_s=40.0):
    """Run fn(*args, **kwargs) in a daemon thread; return its result or raise
    TimeoutError if it has not completed within timeout_s seconds.
    Note: the thread is NOT killed on timeout (Python cannot kill threads mid-
    C-extension), but it is daemonised so it dies with the process.  The
    caller should treat a TimeoutError as "this call is not coming back" and
    move on.
    """
    import threading
    kwargs = kwargs or {}
    result_box: list[Any] = [None]
    exc_box: list[Optional[Exception]] = [None]

    def _worker():
        try:
            result_box[0] = fn(*args, **kwargs)
        except Exception as exc:
            exc_box[0] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        raise TimeoutError(
            f"_run_with_timeout: call did not finish within {timeout_s:.0f}s"
        )
    if exc_box[0] is not None:
        raise exc_box[0]
    return result_box[0]


# ---------------------------------------------------------------------------
# PRIMARY TRAJECTORY FUNCTION
# ---------------------------------------------------------------------------
def rocketpy_trajectory(params: dict, env, thrust_t, thrust_F, propellant_mass: float, At: float,
                         rail_length: float = RAIL_LENGTH_M, drag_table=None,
                         force_1dof: bool = False, propellant_mdot=None,
                         power_off_drag_table=None) -> dict:
    """Run one trajectory and return a result dict.

    Strategy
    --------
    1. If force_1dof=True (used by the parameter sweep for speed), skip
       directly to the 1-DOF ISA ballistic solver — always < 0.1 s, never
       stalls, consistent across environments.
    2. Otherwise try RocketPy 6-DOF at max_time_step = 0.2 s (needed to
       resolve the ~0.35 s aerodynamic oscillation period at SM ≈ 1.5 cal).
    3. If that stalls (thread timeout after 8 s), retry at 0.1 s.
    4. If both stall, fall back to 1-DOF.

    The thread-based timeout works on Linux, macOS, and Windows (unlike SIGALRM
    which is Unix-only and cannot interrupt SciPy's C-extension ODE loops).
    8 s is generous: a healthy flight completes in < 1 s.
    """
    if force_1dof:
        result = _ballistic_1dof(params, thrust_t, thrust_F, propellant_mass, drag_table=drag_table,
                                 propellant_mdot=propellant_mdot, power_off_drag_table=power_off_drag_table)
        result["_backend"] = "1dof_isa_sweep"
        return result

    burn_time = float(thrust_t[-1])
    elevation = float(params["elevation"])
    TIMEOUT_S = float(params.get("rocketpyTimeoutS", 90.0))   # was a hard 8 s: larger/longer-burning rockets legitimately need more and silently fell back to 1-DOF

    # DISC-08: Ablative mass loss coupling for solid motor liner pyrolysis
    couple_ablation = bool(params.get("coupleAblationMass", False))
    m_abl = float(params.get("ablativeMassLossKg", 0.656 if couple_ablation else 0.0))
    burnout_dry_mass = float(params["dryMass"]) - (m_abl if couple_ablation else 0.0)

    def _attempt_rocketpy(mts):
        _require_rocketpy()
        r = build_rocketpy_rocket(params, thrust_t, thrust_F, propellant_mass, At,
                                   drag_table=drag_table, propellant_mdot=propellant_mdot,
                                   power_off_drag_table=power_off_drag_table)
        fl = _RPFlight(rocket=r, environment=env, rail_length=rail_length,
                       inclination=params["incl"], heading=0.0, terminate_on_apogee=True,
                       max_time=burn_time + COAST_BUDGET_S, verbose=False,
                       rtol=RP_RTOL, atol=RP_ATOL, max_time_step=mts)
        t_final = max(float(fl.t_final), 1e-6)
        t_plot  = np.linspace(0.0, t_final, N_TRAJECTORY_SAMPLES)
        altitude     = np.array([fl.z(ti) - elevation        for ti in t_plot])
        velocity     = np.array([fl.speed(ti)                for ti in t_plot])
        acceleration = np.array([fl.acceleration(ti)         for ti in t_plot])
        pressure     = np.array([max(fl.pressure(ti), 0.0)   for ti in t_plot])

        # CRIT-02: Kinetic energy vector partitioning at burnout
        tb = min(burn_time, t_final)
        alt_burn = float(fl.z(tb)) - elevation
        vtot_burn = float(fl.speed(tb))
        try:
            vx_burn = float(fl.vx(tb))
            vy_burn = float(fl.vy(tb))
            vz_burn = float(fl.vz(tb))
            vxy_burn = math.hypot(vx_burn, vy_burn)
        except Exception:
            vx_burn, vy_burn, vz_burn, vxy_burn = 0.0, 0.0, vtot_burn, 0.0
        vz_burnout = vz_burn
        g_burn = gravity_at(alt_burn + elevation)
        delta_h_disp = (vxy_burn ** 2) / (2.0 * max(g_burn, 1e-3))
        apogee_6dof = float(fl.apogee) - elevation
        equiv_vertical_apogee = apogee_6dof + delta_h_disp

        mu_earth = G0 * (EARTH_RADIUS_M ** 2)
        r_burn = EARTH_RADIUS_M + elevation + alt_burn
        E_burn = 0.5 * (vtot_burn ** 2) - mu_earth / r_burn
        keplerian_apogee = (-mu_earth / E_burn - EARTH_RADIUS_M - elevation) if E_burn < 0.0 else float("inf")

        return {
            "t": t_plot, "altitude": altitude, "velocity": velocity,
            "acceleration": acceleration, "pressure": pressure,
            "apogee":      apogee_6dof,
            "equivalentVerticalApogee": equiv_vertical_apogee,
            "keplerianApogee": keplerian_apogee,
            "crossRangeDriftVelocityBurnout": vxy_burn,
            "crossRangeDeficitM": delta_h_disp,
            "burnoutAltitude": alt_burn,
            "burnoutVelocity": vtot_burn,
            "burnoutVz": vz_burn,
            "vz_burnout": vz_burnout,
            "vz_burn": vz_burn,
            "burnout_vz": vz_burnout,
            "burnoutDryMassKg": burnout_dry_mass,
            "ablativeMassExpelledKg": m_abl if couple_ablation else 0.0,
            "coupleAblationMass": couple_ablation,
            "apogeeTime":  float(fl.apogee_time),
            "maxVelocity": float(fl.max_speed),
            "flightTime":  t_final,
            "_flight":     fl,
            "_backend":    "rocketpy_6dof",
        }

    for mts in RP_MAX_TIME_STEPS:
        try:
            return _run_with_timeout(_attempt_rocketpy, args=(mts,), timeout_s=TIMEOUT_S)
        except TimeoutError:
            continue   # try finer step, then fall through to 1-DOF
        except Exception:
            raise      # real errors propagate immediately

    # ---- guaranteed fallback ------------------------------------------------
    result = _ballistic_1dof(params, thrust_t, thrust_F, propellant_mass, drag_table=drag_table,
                             propellant_mdot=propellant_mdot, power_off_drag_table=power_off_drag_table)
    result["_backend"] = "1dof_isa_fallback"
    return result


def sample_pressure(traj: dict, t_query) -> np.ndarray:
    flight, t_final = traj["_flight"], traj["flightTime"]
    return np.array([max(flight.pressure(min(max(float(t), 0.0), t_final)), 0.0) for t in t_query])


def sample_altitude(traj: dict, t_query, elevation: float) -> np.ndarray:
    flight, t_final = traj["_flight"], traj["flightTime"]
    return np.array([flight.z(min(max(float(t), 0.0), t_final)) - elevation for t in t_query])


def sample_velocity(traj: dict, t_query) -> np.ndarray:
    flight, t_final = traj["_flight"], traj["flightTime"]
    return np.array([flight.speed(min(max(float(t), 0.0), t_final)) for t in t_query])


# =============================================================================
# SECTION 4b -- FLOW-SEPARATION (SCHMUCKER; legacy SUMMERFIELD) + STRUCTURAL MAX-Q DIAGNOSTICS
# =============================================================================

# Summerfield criterion: a nozzle undergoes spontaneous, asymmetric flow
# separation when it is badly overexpanded -- i.e. when the exit pressure
# falls too far below the local ambient pressure. The commonly-cited
# threshold band is Pe/Pa in [0.25, 0.4]; 0.35 is used here as the working
# (mid-to-upper-band) trigger ratio.
SUMMERFIELD_BAND = (0.25, 0.40)


def compute_flow_separation_status(Pe_arr, Pa_arr, threshold: float = SUMMERFIELD_RATIO_THRESHOLD,
                                   Me_arr=None) -> dict:
    """Flags every timestep where the attached-flow exit pressure is below the separation criterion.
    Default (`Me_arr` given and separationModel != "summerfield"): the dynamic Schmucker criterion
    Pe/Pa < (1.88 Me - 1)^(-0.64) evaluated at each step's exit Mach number Me. Without `Me_arr`, or for the legacy
    "summerfield" model, the static `threshold` is used (backward-compatible call). Returns ratio, separated flags
    and the threshold actually applied per step."""
    Pe_arr = np.asarray(Pe_arr, dtype=np.float64)
    Pa_arr = np.asarray(Pa_arr, dtype=np.float64)
    pa_safe = np.maximum(Pa_arr, 1e-9)
    ratio = Pe_arr / pa_safe
    if Me_arr is not None and NOZZLE_MODEL["separation"] != "summerfield":
        thr = schmucker_ratio(Me_arr)
    else:
        thr = np.full_like(ratio, threshold)
    separated = ratio < thr
    return {"ratio": ratio, "separated": separated, "threshold": thr}


def fraction_of_burn_separated(t_arr, separated_flags) -> float:
    """Time-weighted percentage of the burn spent under Summerfield
    separation (trapezoidal integral of the boolean flag over time,
    normalised by total burn duration)."""
    t_arr = np.asarray(t_arr, dtype=np.float64)
    flags = np.asarray(separated_flags, dtype=np.float64)
    if len(t_arr) < 2:
        return 0.0
    total_time = t_arr[-1] - t_arr[0]
    if total_time <= 0:
        return 0.0
    return 100.0 * trapz(flags, t_arr) / total_time


# Structural / aeroelastic Max-Q guardrail. During the high dynamic-pressure
# phase of a sea-level ascent (typically low troposphere), aggressive bell
# expansion loads the actuator linkage with bending moments it was not
# necessarily sized for, and a large, rapidly-moving bell is also more prone
# to flutter. This is an OPTIONAL gate (enabled by default, toggled via
# params["enableMaxQGate"]) that shrinks the *ceiling* the ideal-area target
# is allowed to reach -- smoothly, from Amax down to Amin -- as dynamic
# pressure rises through [gateStartPa, gateFullPa]. It never affects the
# hardware Amin/Amax envelope itself, only how much of that envelope the
# governing law is allowed to command while q(t) is high.
MAXQ_GATE_START_PA_DEFAULT = 75_000.0  # Pa: fallback ONLY (used before any q(t) trajectory exists yet, e.g. by
MAXQ_GATE_FULL_PA_DEFAULT = 85_000.0   # Pa: unit checks in isolation). Real flights auto-derive their own gate --
                                        # see derive_maxq_gate_from_trajectory() and its use in compare_nozzles().

# v17: AUTO-SCALED MAX-Q GATE. A gate range hand-tuned for one vehicle's peak q silently mistunes on a different
# vehicle: if the new vehicle's peak q is much higher, the gate factor collapses to ~0 for most of the burn and
# pins the adaptive nozzle at Ae0 (identical to the fixed nozzle) -- not a structural limit, just a stale constant
# left over from a different airframe. derive_maxq_gate_from_trajectory() instead sizes the gate off THIS vehicle's
# own simulated q(t) (from the fixed-nozzle Picard pass, already available before the adaptive loop needs it), so
# the gate still does its real job -- protecting the deployed skirt from bending/flutter loads near max-Q --
# without needing to be manually re-tuned per vehicle. An explicit maxQGateStartPa/maxQGateFullPa in params always
# overrides this (see compare_nozzles): auto-derivation only fires when the caller leaves them as None/"auto".
MAXQ_GATE_START_FRACTION_DEFAULT = 0.75  # gate begins tightening at this fraction of THIS flight's peak q
MAXQ_GATE_FULL_FRACTION_DEFAULT = 0.98   # gate is fully closed at this fraction of THIS flight's peak q


def derive_maxq_gate_from_trajectory(q_arr, start_frac: float = MAXQ_GATE_START_FRACTION_DEFAULT,
                                      full_frac: float = MAXQ_GATE_FULL_FRACTION_DEFAULT) -> tuple:
    """Derives (gateStartPa, gateFullPa) from an actual simulated q(t) array instead of a hand-picked constant.

    Sized as fractions of THIS flight's own peak dynamic pressure, so the gate tightens only in the genuine
    high-q neighbourhood of max-Q for whatever vehicle is being flown, rather than at whatever absolute pressure
    happened to be max-Q for a different, previously-tuned vehicle. Falls back to the module defaults if q_arr is
    empty, non-finite, or its peak is not a sane positive number (e.g. a degenerate/failed trajectory guess)."""
    q_arr = np.asarray(q_arr, dtype=np.float64)
    finite = q_arr[np.isfinite(q_arr)]
    q_peak = float(np.max(finite)) if finite.size else 0.0
    if not math.isfinite(q_peak) or q_peak <= 0.0:
        return MAXQ_GATE_START_PA_DEFAULT, MAXQ_GATE_FULL_PA_DEFAULT
    gate_start = start_frac * q_peak
    gate_full = max(full_frac * q_peak, gate_start + 1.0)   # keep span >= 1 Pa so smootherstep never divides by ~0
    return gate_start, gate_full


def compute_dynamic_pressure(pa_arr, vel_arr, alt_agl_arr, elevation: float) -> np.ndarray:
    """q(t) = 0.5 * rho(z(t)) * v(t)^2, with rho derived from the actual
    (RocketPy-sampled) local atmospheric pressure and the USSA-76 molecular-scale
    temperature at the same altitude -- rho = Pa / (R_air * T_M(z_MSL))."""
    pa_arr = np.asarray(pa_arr, dtype=np.float64)
    vel_arr = np.asarray(vel_arr, dtype=np.float64)
    alt_agl_arr = np.asarray(alt_agl_arr, dtype=np.float64)
    z_msl = np.maximum(alt_agl_arr, 0.0) + elevation
    T_M = np.asarray(isa_molecular_scale_temperature(z_msl), dtype=np.float64)   # v15: USSA-76 (molecular-scale T above 86 km)
    rho = pa_arr / (_R_AIR * np.maximum(T_M, 1.0))
    return 0.5 * rho * vel_arr ** 2


def smootherstep(x: np.ndarray) -> np.ndarray:
    """C2-continuous smootherstep: 6x^5 - 15x^4 + 10x^3.
    Zero first and second derivatives at endpoints avoid gradient jumps in the ODE solver."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def maxq_gate_factor(q_arr, gate_start_pa: float = MAXQ_GATE_START_PA_DEFAULT,
                      gate_full_pa: float = MAXQ_GATE_FULL_PA_DEFAULT) -> np.ndarray:
    """Returns a [0, 1] array via C2-continuous smootherstep: 1.0 = full mechanical envelope available,
    0.0 = area ceiling fully restricted down to Amin (protecting the
    actuator linkage during peak dynamic pressure)."""
    q_arr = np.asarray(q_arr, dtype=np.float64)
    span = max(gate_full_pa - gate_start_pa, 1e-9)
    x = np.clip((q_arr - gate_start_pa) / span, 0.0, 1.0)
    return 1.0 - smootherstep(x)


# =============================================================================
# SECTION 7 -- MISSION-ALTITUDE (75 KM TARGET) REPORT
# =============================================================================

def _time_of_altitude_crossing(t, alt, target):
    """First time `alt` crosses `target` on the way up, via linear interpolation
    on the sampled altitude(t). Returns None if the target was never reached."""
    for i in range(1, len(alt)):
        if alt[i - 1] < target <= alt[i]:
            frac = (target - alt[i - 1]) / (alt[i] - alt[i - 1]) if alt[i] != alt[i - 1] else 0.0
            return float(t[i - 1] + frac * (t[i] - t[i - 1]))
    return None


def pressure_at_key_altitudes(env, elevation: float) -> dict:
    altitudes_agl = [0, 1000, 5000, 10000, 20000, 30000, 50000, 70000, 85000, 100000]
    rows = []
    for h_agl in altitudes_agl:
        p = env.pressure(elevation + h_agl)
        rows.append({"altitudeAGL": h_agl, "pressurePa": max(p, 0.0), "rawModelValue": p})
    return {"rows": rows}


def _flight_burnout_exact(flight: dict, burn_time: float, elevation: float):
    fl = flight.get("_flight")
    tf = float(flight.get("flightTime", burn_time))
    tb = min(burn_time, tf)
    if fl is not None:
        return float(fl.z(tb) - elevation), float(fl.speed(tb))
    return float(np.interp(burn_time, flight["t"], flight["altitude"])), float(np.interp(burn_time, flight["t"], flight["velocity"]))


def mission_altitude_report(result: dict, params: dict) -> dict:
    """v20: three altitudes are reported separately -- the mission-altitude CHECKPOINT crossing (75 km; not a target the flight stops at),
    the powered-burnout altitude/velocity, and the apogee. Burnout values are evaluated exactly on the flight object (the stored flight
    arrays are a coarse grid; the old np.interp values are kept as *CoarseInterp for transparency). Legacy keys are preserved."""
    out = {}
    burn_time = float(params["burnTime"])
    elev = float(params["elevation"])
    for label in ("fixed", "adaptive"):
        flight = result[label]["flight"]
        t, alt, vel = flight["t"], flight["altitude"], flight["velocity"]
        fl = flight.get("_flight")
        tf = float(flight.get("flightTime", t[-1]))
        t_fine = np.linspace(0.0, min(tf, burn_time + 60.0), 4001)
        alt_fine = (np.array([fl.z(x) - elev for x in t_fine]) if fl is not None else np.interp(t_fine, t, alt))
        t_cross = _time_of_altitude_crossing(t_fine, alt_fine, MISSION_ALTITUDE_CHECKPOINT_M)
        b_alt, b_vel = _flight_burnout_exact(flight, burn_time, elev)
        out[label] = {
            "missionAltitudeCheckpointM": MISSION_ALTITUDE_CHECKPOINT_M,
            "checkpointReached": t_cross is not None, "timeToCheckpointS": t_cross,
            "reachedTargetAltitude": t_cross is not None, "timeToTargetAltitude": t_cross,          # legacy keys
            "apogee": result[label]["apogee"], "maxAltitude": float(np.max(alt)),
            "burnoutAltitude": b_alt, "burnoutVelocity": b_vel,
            "burnoutAltitudeCoarseInterp": float(np.interp(burn_time, t, alt)),
            "burnoutVelocityCoarseInterp": float(np.interp(burn_time, t, vel)),
            "maxVelocity": result[label]["maxVelocity"],
        }
    return out


def print_mission_altitude_checkpoint(mission: dict) -> None:
    print("\nMission reference altitude (75 km) / powered burnout / apogee (three different quantities):")
    for label in ("fixed", "adaptive"):
        k = mission[label]
        cp = (f"crossed at t = {k['timeToCheckpointS']:.2f} s" if k["checkpointReached"] else "NOT crossed")
        print(f"  {label.upper():<9} {k['missionAltitudeCheckpointM'] / 1000:.0f} km reference altitude: {cp}; powered burnout: altitude {k['burnoutAltitude'] / 1000:.2f} km, "
              f"velocity {k['burnoutVelocity']:.1f} m/s; max velocity {k['maxVelocity']:.1f} m/s; simulated apogee {k['apogee'] / 1e6:.3f} Mm (model output)")
        print(f"            (old coarse-grid interpolation gave burnout {k['burnoutAltitudeCoarseInterp'] / 1000:.2f} km / {k['burnoutVelocityCoarseInterp']:.1f} m/s)")


def _burnout_vertical_state(flight: dict, burn_time: float):
    """(vertical velocity, horizontal speed, total speed) at powered burnout, exact on the flight object. The 1-DOF backend is vertical by construction."""
    fl = flight.get("_flight")
    tf = float(flight.get("flightTime", burn_time))
    tb = min(burn_time, tf)
    sp = float(fl.speed(tb)) if fl is not None else float(np.interp(burn_time, flight["t"], flight["velocity"]))
    try:
        if fl is None:
            raise AttributeError("No RocketPy flight object")
        vz = float(fl.vz(tb))
        vh = math.hypot(float(fl.vx(tb)), float(fl.vy(tb)))
    except Exception:
        vz = float(flight.get("burnoutVz", flight.get("vz_burnout", flight.get("vz_burn", sp))))
        vh = float(flight.get("crossRangeDriftVelocityBurnout", 0.0))
    return vz, vh, sp


def _vertical_ballistic_apogee(alt_b: float, vz_b: float, elevation: float) -> float:
    """Drag-free, vertical-only apogee reached from a burnout state under the simulator's inverse-square gravity (energy equation). An ANALYSIS
    of a backend's own burnout state, not a model of the flight: it shows how much of an apogee difference is already fixed at burnout."""
    mu = G0 * EARTH_RADIUS_M ** 2
    r_b = EARTH_RADIUS_M + elevation + alt_b
    inv = 1.0 / r_b - max(vz_b, 0.0) ** 2 / (2.0 * mu)
    return (1.0 / inv - EARTH_RADIUS_M - elevation) if inv > 0 else float("inf")
