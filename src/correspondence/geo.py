"""Geographic helpers: crow-flies distance, Manhattan distance and walk time.

All distances are in metres. Coordinates are WGS84 latitude/longitude in degrees.

We deliberately use two different distance notions:

* **Crow-flies (haversine)** distance gates whether a bus stop is "near" a train
  station (the 500 m rule). It is the natural reading of *"a stop less than 500 m
  from the station"*.
* **Manhattan** distance estimates the *walking* time. Pedestrians follow a street
  grid, not a straight line, so the L1 (city-block) distance is a better proxy for
  the real walking path than the straight-line distance.
"""

from __future__ import annotations

import math

import polars as pl

# Mean metres per degree of latitude (WGS84). Longitude is scaled by cos(latitude).
_M_PER_DEG_LAT = 111_320.0

# Default pedestrian speed. 1.33 m/s ~= 4.8 km/h, a common planning value for
# transfer walking (slightly slower than open-street walking to account for
# crossings, stairs and platform navigation).
DEFAULT_WALK_SPEED_MPS = 1.33


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle (crow-flies) distance between two points, in metres."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def manhattan_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """L1 (city-block) distance between two points, in metres.

    Uses a local equirectangular projection centred on the mean latitude, which is
    accurate to well under a metre at the 500 m scale relevant here.
    """
    mean_lat = math.radians((lat1 + lat2) / 2.0)
    dy = (lat2 - lat1) * _M_PER_DEG_LAT
    dx = (lon2 - lon1) * _M_PER_DEG_LAT * math.cos(mean_lat)
    return abs(dx) + abs(dy)


def walk_seconds(distance_m: float, speed_mps: float = DEFAULT_WALK_SPEED_MPS) -> float:
    """Walking time in seconds to cover ``distance_m`` at ``speed_mps``."""
    if speed_mps <= 0:
        raise ValueError("speed_mps must be positive")
    return distance_m / speed_mps


# --- Polars expression versions (vectorised, for joining stop/station frames) ---


def haversine_expr(
    lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr
) -> pl.Expr:
    """Vectorised crow-flies distance in metres as a Polars expression."""
    r = 6_371_000.0
    p1 = lat1.radians()
    p2 = lat2.radians()
    dphi = (lat2 - lat1).radians()
    dlmb = (lon2 - lon1).radians()
    a = (dphi / 2).sin() ** 2 + p1.cos() * p2.cos() * (dlmb / 2).sin() ** 2
    return 2 * r * a.sqrt().clip(upper_bound=1.0).arcsin()


def manhattan_expr(
    lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr
) -> pl.Expr:
    """Vectorised Manhattan distance in metres as a Polars expression."""
    mean_lat = ((lat1 + lat2) / 2.0).radians()
    dy = (lat2 - lat1) * _M_PER_DEG_LAT
    dx = (lon2 - lon1) * _M_PER_DEG_LAT * mean_lat.cos()
    return dx.abs() + dy.abs()
