"""primary_mission_config.py

Backward-compatible single-source facade re-exporting all authoritative constants,
physics models, remediation trades, and mission presets from ``src/adaptive_nozzle/``.

This Strangler-Fig facade preserves 100% API compatibility for all downstream modules
and test suites while organizing domain logic cleanly inside layered packages.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from adaptive_nozzle.config.constants import *  # noqa: F401, F403, E402
from adaptive_nozzle.physics.internal_flow import *  # noqa: F401, F403, E402
from adaptive_nozzle.physics.aerodynamics_and_gravity import *  # noqa: F401, F403, E402
from adaptive_nozzle.physics.propulsion_and_thermal import *  # noqa: F401, F403, E402
from adaptive_nozzle.subsystems.remediation_architectures import *  # noqa: F401, F403, E402
from adaptive_nozzle.config.presets import *  # noqa: F401, F403, E402
