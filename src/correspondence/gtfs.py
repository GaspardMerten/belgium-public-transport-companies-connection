"""Load GTFS geography: SNCB stations and bus stops, and the 500 m spatial join.

Handles both GTFS "eras" exposed by the API:

* **old** (<= ~2025): bare ids -- SNCB stop ``8841319``, station ``S8841319``.
* **new** (2026): namespaced ids -- SNCB stop ``gs:nmbssncb:8824224_1`` (with a
  platform suffix), station rows with ``location_type == 1``.

SNCB stops/stations are collapsed to their bare UIC code (the first run of >= 7
digits) so platforms map to one station, and that code matches the bare ``stop_id``
used in the punctuality feed.

Bus-stop keying matches each operator's punctuality ``stop_id``:

* **TEC**  -- punctuality ``stop_id`` == GTFS ``stop_id``.
* **De Lijn** -- punctuality ``stop_id`` == GTFS ``stop_code``.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from . import geo

# 500 m in degrees is well under one 0.01-degree cell (~1.1 km lat), so a 3x3 cell
# neighbourhood always covers the search radius.
_GRID_DEG = 0.01


def _uic_expr(col: str) -> pl.Expr:
    """Extract the bare UIC code (first run of >= 7 digits) from an SNCB stop id."""
    return pl.col(col).str.extract(r"(\d{7,})", 1)


def load_sncb_stations(gtfs_dir: str | Path) -> pl.DataFrame:
    """Return one row per SNCB station: ``station_id`` (UIC), ``name``, ``lat``, ``lon``.

    A station's coordinate is its ``location_type == 1`` row when present, else the
    mean of its platform coordinates.
    """
    stops = pl.read_parquet(Path(gtfs_dir) / "stops.parquet")
    stops = stops.with_columns(uic=_uic_expr("stop_id")).filter(
        pl.col("uic").is_not_null()
    )

    # Prefer station-level rows (location_type == 1) for the canonical point/name.
    has_loc = "location_type" in stops.columns
    stations = None
    if has_loc:
        st = stops.filter(pl.col("location_type") == 1)
        if st.height:
            stations = st.group_by("uic").agg(
                name=pl.col("stop_name").first(),
                lat=pl.col("stop_lat").mean(),
                lon=pl.col("stop_lon").mean(),
            )

    # Fallback / fill from platform aggregates.
    plat = stops.group_by("uic").agg(
        name=pl.col("stop_name").first(),
        lat=pl.col("stop_lat").mean(),
        lon=pl.col("stop_lon").mean(),
    )
    if stations is None:
        stations = plat
    else:
        missing = plat.join(stations.select("uic"), on="uic", how="anti")
        stations = pl.concat([stations, missing], how="vertical_relaxed")

    return stations.rename({"uic": "station_id"}).with_columns(
        pl.col("lat").cast(pl.Float64), pl.col("lon").cast(pl.Float64)
    )


def load_bus_stops(operator: str, gtfs_dir: str | Path) -> pl.DataFrame:
    """Return bus stops keyed to match the operator's punctuality ``stop_id``.

    Columns: ``stop_key``, ``name``, ``lat``, ``lon``.
    """
    stops = pl.read_parquet(Path(gtfs_dir) / "stops.parquet")
    if operator == "de-lijn":
        if "stop_code" not in stops.columns:
            raise ValueError("De Lijn GTFS lacks stop_code needed to join punctuality")
        key = pl.col("stop_code")
    else:  # tec (and any operator whose RT stop_id equals GTFS stop_id)
        key = pl.col("stop_id")

    out = (
        stops.with_columns(stop_key=key)
        .filter(
            pl.col("stop_key").is_not_null()
            & pl.col("stop_lat").is_not_null()
            & pl.col("stop_lon").is_not_null()
        )
        .group_by("stop_key")
        .agg(
            name=pl.col("stop_name").first(),
            lat=pl.col("stop_lat").mean().cast(pl.Float64),
            lon=pl.col("stop_lon").mean().cast(pl.Float64),
        )
    )
    return out


def stops_near_stations(
    bus_stops: pl.DataFrame,
    stations: pl.DataFrame,
    *,
    radius_m: float = 500.0,
) -> pl.DataFrame:
    """Spatial join: every (station, bus stop) pair within ``radius_m`` crow-flies.

    Returns columns ``station_id``, ``station_name``, ``stop_key``, ``stop_name``,
    ``lat``, ``lon``, ``crow_m``, ``manhattan_m``. A bus stop near two stations
    appears once per station.
    """
    st = stations.with_columns(
        cx=(pl.col("lon") / _GRID_DEG).floor().cast(pl.Int64),
        cy=(pl.col("lat") / _GRID_DEG).floor().cast(pl.Int64),
    )
    bs = bus_stops.with_columns(
        cx=(pl.col("lon") / _GRID_DEG).floor().cast(pl.Int64),
        cy=(pl.col("lat") / _GRID_DEG).floor().cast(pl.Int64),
    )

    # Expand each station to its 3x3 cell neighbourhood, then join stops by cell.
    neigh = pl.DataFrame(
        {"dx": [-1, 0, 1], "dy": [-1, 0, 1]}
    )
    offsets = neigh.select("dx").join(neigh.select("dy"), how="cross")
    st_cells = st.join(offsets, how="cross").with_columns(
        jcx=pl.col("cx") + pl.col("dx"),
        jcy=pl.col("cy") + pl.col("dy"),
    )

    joined = st_cells.join(
        bs.rename({"cx": "jcx", "cy": "jcy", "lat": "blat", "lon": "blon"}),
        on=["jcx", "jcy"],
        how="inner",
        suffix="_bus",
    )
    if joined.height == 0:
        return _empty_near()

    joined = joined.with_columns(
        crow_m=geo.haversine_expr(
            pl.col("lat"), pl.col("lon"), pl.col("blat"), pl.col("blon")
        ),
        manhattan_m=geo.manhattan_expr(
            pl.col("lat"), pl.col("lon"), pl.col("blat"), pl.col("blon")
        ),
    ).filter(pl.col("crow_m") <= radius_m)

    return joined.select(
        "station_id",
        pl.col("name").alias("station_name"),
        "stop_key",
        pl.col("name_bus").alias("stop_name"),
        pl.col("blat").alias("lat"),
        pl.col("blon").alias("lon"),
        "crow_m",
        "manhattan_m",
    ).unique(subset=["station_id", "stop_key"])


def _empty_near() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "station_id": pl.String,
            "station_name": pl.String,
            "stop_key": pl.String,
            "stop_name": pl.String,
            "lat": pl.Float64,
            "lon": pl.Float64,
            "crow_m": pl.Float64,
            "manhattan_m": pl.Float64,
        }
    )
