"""Turn raw punctuality into a unified (scheduled, actual) stop-event table.

Two timing methods are auto-selected from the data:

* **absolute** -- the punctuality feed carries absolute ``arrival_time`` /
  ``departure_time`` (SNCB both eras, De Lijn 2026). Then ``scheduled = actual -
  delay`` and ``actual = time`` directly. No GTFS join needed.
* **delay-only** -- the feed carries only delays, no absolute times (TEC 2025). Then
  the schedule comes from GTFS ``stop_times`` (joined on ``trip_id`` +
  ``stop_sequence``, a 100% join for TEC) and ``actual = scheduled + delay``.

All datetimes are naive local Brussels wall-clock, matching both the punctuality
timestamps and the GTFS durations-from-midnight, so gaps subtract correctly.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import polars as pl

# If at least this fraction of rows have an absolute time, use the absolute method.
_ABS_THRESHOLD = 0.2


def _cancelled_expr() -> pl.Expr:
    base = pl.col("cancelled").fill_null(False)
    if True:  # trip_schedule_relationship == 3 (CANCELED) is the GTFS-RT convention
        base = base | (pl.col("trip_schedule_relationship") == 3)
    return base


def load_events(
    punctuality_path: str | Path,
    *,
    day: date,
    kind: str,
    gtfs_dir: str | Path | None = None,
) -> pl.DataFrame:
    """Return events with ``stop_id``, ``trip_id``, ``sched``, ``actual``, ``cancelled``.

    ``kind`` is ``"arrival"`` or ``"departure"`` and selects which time/delay pair to
    use. For the delay-only method ``gtfs_dir`` is required.
    """
    if kind not in ("arrival", "departure"):
        raise ValueError(kind)
    time_col = f"{kind}_time"
    delay_col = f"{kind}_delay"

    punc = pl.read_parquet(punctuality_path)
    day_str = day.strftime("%Y%m%d")
    punc = punc.filter(pl.col("start_date") == day_str)
    if punc.height == 0:
        return _empty_events()

    nn = punc.filter(pl.col(time_col).is_not_null()).height
    use_absolute = (nn / punc.height) >= _ABS_THRESHOLD

    punc = punc.with_columns(_cancelled_expr().alias("cancelled"))

    if use_absolute:
        ev = (
            punc.filter(pl.col(time_col).is_not_null())
            .with_columns(
                actual=pl.col(time_col),
                sched=pl.col(time_col)
                - pl.duration(seconds=pl.col(delay_col).fill_null(0)),
            )
            .select("stop_id", "trip_id", "sched", "actual", "cancelled")
        )
    else:
        if gtfs_dir is None:
            raise ValueError(
                "delay-only punctuality requires gtfs_dir to recover the schedule"
            )
        ev = _delay_only_events(punc, day=day, kind=kind, gtfs_dir=gtfs_dir)

    # One observation per (trip, stop); trains/buses rarely revisit a stop.
    return ev.unique(subset=["trip_id", "stop_id"], keep="first")


def _delay_only_events(
    punc: pl.DataFrame, *, day: date, kind: str, gtfs_dir: str | Path
) -> pl.DataFrame:
    time_col = f"{kind}_time"
    delay_col = f"{kind}_delay"
    midnight = datetime(day.year, day.month, day.day)

    st = pl.read_parquet(Path(gtfs_dir) / "stop_times.parquet").select(
        "trip_id", "stop_sequence", pl.col(time_col).alias("sched_dur")
    )
    # Join on (trip_id, stop_sequence); both sides carry it for TEC. We alias the
    # GTFS duration so it doesn't collide with punctuality's (null) datetime column.
    ev = punc.join(st, on=["trip_id", "stop_sequence"], how="inner")
    ev = ev.with_columns(
        sched=pl.lit(midnight) + pl.col("sched_dur"),  # sched_dur is a Duration
    ).with_columns(
        actual=pl.col("sched") + pl.duration(seconds=pl.col(delay_col).fill_null(0))
    )
    return ev.select("stop_id", "trip_id", "sched", "actual", "cancelled")


def _empty_events() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "stop_id": pl.String,
            "trip_id": pl.String,
            "sched": pl.Datetime,
            "actual": pl.Datetime,
            "cancelled": pl.Boolean,
        }
    )


def detect_method(punctuality_path: str | Path, *, day: date, kind: str) -> str:
    """Report which timing method would be used (for diagnostics/UI)."""
    time_col = f"{kind}_time"
    punc = pl.read_parquet(punctuality_path, columns=["start_date", time_col])
    punc = punc.filter(pl.col("start_date") == day.strftime("%Y%m%d"))
    if punc.height == 0:
        return "empty"
    nn = punc.filter(pl.col(time_col).is_not_null()).height
    return "absolute" if (nn / punc.height) >= _ABS_THRESHOLD else "delay-only"
