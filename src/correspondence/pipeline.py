"""End-to-end analysis: from a day + operator to candidate pairs and summaries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl

from . import connections, events, gtfs
from .api import MobilityTwinClient


@dataclass
class AnalysisResult:
    operator: str
    day: date
    radius_m: float
    walk_speed_mps: float
    max_corr_min: int
    train_method: str
    bus_method: str
    candidates: pl.DataFrame
    stations: pl.DataFrame  # per-station summary
    n_train_arrivals: int
    n_bus_departures: int


def run_analysis(
    client: MobilityTwinClient,
    operator: str,
    day: date,
    *,
    radius_m: float = 500.0,
    walk_speed_mps: float = 1.33,
    max_corr_min: int = 30,
) -> AnalysisResult:
    sncb_gtfs = client.gtfs("sncb", day)
    bus_gtfs = client.gtfs(operator, day)

    stations = gtfs.load_sncb_stations(sncb_gtfs)
    bus_stops = gtfs.load_bus_stops(operator, bus_gtfs)
    near = gtfs.stops_near_stations(bus_stops, stations, radius_m=radius_m)

    # --- train arrivals at SNCB stations ---
    sncb_punc = client.punctuality("sncb", day)
    train_method = events.detect_method(sncb_punc, day=day, kind="arrival")
    train_ev = events.load_events(
        sncb_punc, day=day, kind="arrival", gtfs_dir=sncb_gtfs
    )
    train_arrivals = (
        train_ev.with_columns(
            station_id=pl.col("stop_id").str.extract(r"(\d{7,})", 1)
        )
        .filter(pl.col("station_id").is_not_null())
        .rename({"sched": "sched_arr", "actual": "actual_arr"})
        .select("station_id", "trip_id", "sched_arr", "actual_arr", "cancelled")
    )

    # --- bus departures near stations ---
    bus_punc = client.punctuality(operator, day)
    bus_method = events.detect_method(bus_punc, day=day, kind="departure")
    bus_ev = events.load_events(
        bus_punc, day=day, kind="departure", gtfs_dir=bus_gtfs
    )
    bus_departures = (
        bus_ev.join(near, left_on="stop_id", right_on="stop_key", how="inner")
        .rename({"sched": "sched_dep", "actual": "actual_dep"})
        .select(
            "station_id",
            "stop_id",
            "trip_id",
            "sched_dep",
            "actual_dep",
            "cancelled",
            "crow_m",
            "manhattan_m",
        )
    )

    cand = connections.build_candidates(
        train_arrivals,
        bus_departures,
        walk_speed_mps=walk_speed_mps,
        max_corr_s=max_corr_min * 60,
    )

    station_summary = _station_summary(cand, stations, near)

    return AnalysisResult(
        operator=operator,
        day=day,
        radius_m=radius_m,
        walk_speed_mps=walk_speed_mps,
        max_corr_min=max_corr_min,
        train_method=train_method,
        bus_method=bus_method,
        candidates=cand,
        stations=station_summary,
        n_train_arrivals=train_arrivals.height,
        n_bus_departures=bus_departures.height,
    )


def _station_summary(
    cand: pl.DataFrame, stations: pl.DataFrame, near: pl.DataFrame
) -> pl.DataFrame:
    if cand.height == 0:
        return pl.DataFrame(
            schema={
                "station_id": pl.String,
                "station_name": pl.String,
                "n_candidates": pl.Int64,
                "n_realized": pl.Int64,
            }
        )
    names = (
        near.select("station_id", "station_name").unique(subset=["station_id"])
    )
    summ = cand.group_by("station_id").agg(
        n_candidates=pl.len(),
        n_realized=pl.col("realized").sum(),
        n_trains=pl.col("train_trip").n_unique(),
        n_buses=pl.col("bus_trip").n_unique(),
        med_walk_s=pl.col("walk_s").median(),
    )
    return summ.join(names, on="station_id", how="left").sort(
        "n_candidates", descending=True
    )
