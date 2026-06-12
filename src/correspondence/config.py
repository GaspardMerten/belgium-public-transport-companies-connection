"""Static configuration: the two supported operator pairs and their valid windows.

The pairs live in different data "eras" because punctuality joinability differs by
operator (see README): TEC has usable realtime only in 2025, De Lijn only in 2026.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class PairConfig:
    operator: str  # the bus operator code used in API paths
    label: str
    min_day: date
    max_day: date
    default_day: date
    note: str


PAIRS: dict[str, PairConfig] = {
    "tec": PairConfig(
        operator="tec",
        label="TEC ↔ SNCB",
        min_day=date(2024, 8, 22),
        max_day=date(2025, 8, 16),
        default_day=date(2025, 5, 12),
        note=(
            "TEC realtime is event-joinable to its schedule only in 2025. "
            "Punctuality is delay-only, so schedules come from GTFS."
        ),
    ),
    "de-lijn": PairConfig(
        operator="de-lijn",
        label="De Lijn ↔ SNCB",
        min_day=date(2026, 2, 1),
        max_day=date(2026, 4, 28),
        default_day=date(2026, 4, 28),
        note=(
            "De Lijn realtime carries absolute times and joins to its schedule only "
            "from 2026 up to ~28 Apr 2026."
        ),
    ),
}

# Analysis defaults.
DEFAULT_RADIUS_M = 500.0
DEFAULT_WALK_SPEED_MPS = 1.33
DEFAULT_MAX_CORR_MIN = 30
DEFAULT_MIN_CORR_MIN = 2
