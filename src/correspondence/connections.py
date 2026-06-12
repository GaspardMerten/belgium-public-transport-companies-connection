"""Train -> bus correspondence model.

The whole analysis is built on **candidate pairs**. A candidate pair couples one
*train arrival* at an SNCB station with one *bus departure* from a stop near that
station. Everything downstream (theoretical vs realtime counts, the optimal
minimum-correspondence sweep, the Pareto bus-wait analysis) is a function of the
candidate table produced by :func:`build_candidates`.

Definitions (all times in seconds)
----------------------------------
For a candidate pair *(train a, bus b)* at station *S* with bus stop within the
crow-flies radius of *S*:

* ``walk_s``      -- Manhattan walking time from the bus stop to the station.
* ``sched_gap``   -- scheduled bus departure minus scheduled train arrival.
* ``real_gap``    -- actual bus departure minus actual train arrival.
* ``sched_slack`` -- ``sched_gap - walk_s`` : scheduled spare time after walking.
* ``real_slack``  -- ``real_gap  - walk_s`` : actual spare time after walking.
* ``broken``      -- either leg was cancelled.

A *minimum correspondence* ``m`` (the planner's safety buffer beyond walking) and a
*maximum correspondence* ``M`` (the longest wait still considered a connection)
parametrise the counts:

* **Theoretical(m)** -- pairs the *schedule* offers with buffer >= ``m``:
  ``sched_slack >= m`` (with ``sched_gap <= M`` already enforced when building
  candidates). These are the connections a journey planner would advertise.
* **Realtime/Realized(m)** -- theoretical pairs that are *actually catchable* given
  observed delays and cancellations: not ``broken`` and ``real_slack >= 0``.

``Realized(m) <= Theoretical(m)`` always, and the gap is the number of advertised
connections broken by delay. ``Reliability(m) = Realized(m) / Theoretical(m)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

# Columns a train-arrival frame must provide.
TRAIN_COLS = ["station_id", "trip_id", "sched_arr", "actual_arr", "cancelled"]
# Columns a bus-departure frame must provide (already spatially joined to a station,
# hence carrying that station's id and the stop->station distances).
BUS_COLS = [
    "station_id",
    "stop_id",
    "trip_id",
    "sched_dep",
    "actual_dep",
    "cancelled",
    "crow_m",
    "manhattan_m",
]


def build_candidates(
    train_arrivals: pl.DataFrame,
    bus_departures: pl.DataFrame,
    *,
    walk_speed_mps: float,
    max_corr_s: float,
    min_gap_s: float = 0.0,
) -> pl.DataFrame:
    """Join train arrivals to nearby bus departures into candidate pairs.

    Only pairs where the bus departs after the train arrives (``sched_gap >=
    min_gap_s``) and within ``max_corr_s`` are kept. ``min_gap_s`` may be set
    negative to keep pairs where the scheduled bus leaves slightly before the
    train (useful for inspecting near-misses), but defaults to 0.
    """
    t = train_arrivals.select(
        pl.col("station_id"),
        pl.col("trip_id").alias("train_trip"),
        pl.col("sched_arr"),
        pl.col("actual_arr"),
        pl.col("cancelled").alias("train_cancelled"),
    )
    b = bus_departures.select(
        pl.col("station_id"),
        pl.col("stop_id"),
        pl.col("trip_id").alias("bus_trip"),
        pl.col("sched_dep"),
        pl.col("actual_dep"),
        pl.col("cancelled").alias("bus_cancelled"),
        pl.col("crow_m"),
        pl.col("manhattan_m"),
    )

    cand = t.join(b, on="station_id", how="inner")
    if cand.height == 0:
        return _empty_candidates()

    cand = cand.with_columns(
        sched_gap=(pl.col("sched_dep") - pl.col("sched_arr")).dt.total_seconds(),
        real_gap=(pl.col("actual_dep") - pl.col("actual_arr")).dt.total_seconds(),
        walk_s=pl.col("manhattan_m") / walk_speed_mps,
    ).filter(
        (pl.col("sched_gap") >= min_gap_s) & (pl.col("sched_gap") <= max_corr_s)
    )

    cand = cand.with_columns(
        sched_slack=pl.col("sched_gap") - pl.col("walk_s"),
        real_slack=pl.col("real_gap") - pl.col("walk_s"),
        broken=pl.col("train_cancelled") | pl.col("bus_cancelled"),
    ).with_columns(
        # A pair is realized when both legs run and the passenger physically makes
        # it: actual bus departs at least the walk time after actual train arrival.
        realized=(~pl.col("broken")) & (pl.col("real_slack") >= 0)
    )
    return cand


def _empty_candidates() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "station_id": pl.String,
            "train_trip": pl.String,
            "sched_arr": pl.Datetime,
            "actual_arr": pl.Datetime,
            "train_cancelled": pl.Boolean,
            "stop_id": pl.String,
            "bus_trip": pl.String,
            "sched_dep": pl.Datetime,
            "actual_dep": pl.Datetime,
            "bus_cancelled": pl.Boolean,
            "crow_m": pl.Float64,
            "manhattan_m": pl.Float64,
            "sched_gap": pl.Float64,
            "real_gap": pl.Float64,
            "walk_s": pl.Float64,
            "sched_slack": pl.Float64,
            "real_slack": pl.Float64,
            "broken": pl.Boolean,
            "realized": pl.Boolean,
        }
    )


def sweep_min_correspondence(
    cand: pl.DataFrame,
    *,
    max_minutes: int,
    by_station: bool = False,
) -> pl.DataFrame:
    """Theoretical and realized connection counts for each minimum correspondence.

    Returns a tidy frame with one row per minute ``m`` in ``0..max_minutes`` (and per
    station when ``by_station``) and columns ``theoretical``, ``realized``,
    ``missed`` and ``reliability``.

    Implementation note: ``Theoretical(m) = #{sched_slack >= m*60}`` is the reverse
    cumulative histogram of ``floor(sched_slack/60)``. We compute it that way (O(n +
    max_minutes)) rather than re-filtering for every ``m``; :mod:`tests` cross-check
    this against a brute-force reference.
    """
    minutes_df = pl.DataFrame({"min_corr_min": list(range(max_minutes + 1))}).with_columns(
        pl.col("min_corr_min").cast(pl.Int64)
    )
    group_keys = ["station_id"] if by_station else []

    if cand.height == 0:
        grid = minutes_df.with_columns(
            theoretical=pl.lit(0, dtype=pl.Int64),
            realized=pl.lit(0, dtype=pl.Int64),
        )
        return _finalize_sweep(grid, by_station=False)

    # Minute bucket each candidate's scheduled slack falls into. A candidate counts
    # toward Theoretical(m) for every integer m <= slack_idx. Negative slack is never
    # counted at m >= 0. We cap at max_minutes so all remaining mass lands at the top.
    work = cand.with_columns(
        slack_idx=(pl.col("sched_slack") // 60)
        .cast(pl.Int64)
        .clip(lower_bound=-1, upper_bound=max_minutes)
    )

    # Build the (optional station x) minute grid.
    if by_station:
        grid = work.select("station_id").unique().join(minutes_df, how="cross")
    else:
        grid = minutes_df

    for label, flt in (("theoretical", pl.lit(True)), ("realized", pl.col("realized"))):
        counts = _reverse_cumcount(
            work.filter(flt & (pl.col("slack_idx") >= 0)),
            max_minutes=max_minutes,
            group_keys=group_keys,
            label=label,
        )
        grid = grid.join(counts, on=group_keys + ["min_corr_min"], how="left").with_columns(
            pl.col(label).fill_null(0)
        )

    return _finalize_sweep(grid, by_station=by_station)


def _reverse_cumcount(
    sub: pl.DataFrame,
    *,
    max_minutes: int,
    group_keys: list[str],
    label: str,
) -> pl.DataFrame:
    """Per group and minute ``m``, return ``count(slack_idx >= m)`` for ``sub`` rows.

    ``sub`` already contains an integer ``slack_idx`` column (>= 0). The result has
    columns ``group_keys + ['min_corr_min', label]``.
    """
    minutes_df = pl.DataFrame(
        {"min_corr_min": list(range(max_minutes + 1))}
    ).with_columns(pl.col("min_corr_min").cast(pl.Int64))

    if sub.height == 0:
        if group_keys:
            return pl.DataFrame(
                schema={k: sub.schema[k] for k in group_keys}
                | {"min_corr_min": pl.Int64, label: pl.Int64}
            )
        return minutes_df.with_columns(pl.lit(0, dtype=pl.Int64).alias(label))

    hist = sub.group_by(group_keys + ["slack_idx"]).agg(pl.len().alias("n"))

    if group_keys:
        groups = hist.select(group_keys).unique()
        full = groups.join(minutes_df, how="cross")
    else:
        full = minutes_df

    full = full.join(
        hist.rename({"slack_idx": "min_corr_min"}),
        on=group_keys + ["min_corr_min"],
        how="left",
    ).with_columns(pl.col("n").fill_null(0))

    # count(slack_idx >= m) = reverse cumulative sum of the histogram over minutes.
    full = full.sort(group_keys + ["min_corr_min"], descending=[False] * len(group_keys) + [True])
    if group_keys:
        full = full.with_columns(pl.col("n").cum_sum().over(group_keys).alias(label))
    else:
        full = full.with_columns(pl.col("n").cum_sum().alias(label))
    return full.select(group_keys + ["min_corr_min", label])


def _finalize_sweep(grid: pl.DataFrame, *, by_station: bool) -> pl.DataFrame:
    grid = grid.with_columns(
        missed=(pl.col("theoretical") - pl.col("realized")),
        reliability=pl.when(pl.col("theoretical") > 0)
        .then(pl.col("realized") / pl.col("theoretical"))
        .otherwise(None),
    )
    sort_keys = (["station_id"] if by_station else []) + ["min_corr_min"]
    return grid.sort(sort_keys)


@dataclass
class OptimalResult:
    """Suggested optimal minimum correspondence under two criteria."""

    reliability_target: float
    m_reliable: int | None  # smallest m reaching the reliability target
    lam: float
    m_net_benefit: int  # argmax of realized - lam * missed
    net_benefit: float


def suggest_optimal(
    sweep: pl.DataFrame,
    *,
    reliability_target: float = 0.9,
    lam: float = 1.0,
) -> OptimalResult:
    """Suggest an optimal minimum correspondence from a (non per-station) sweep.

    Two complementary criteria:

    * **Reliability target** -- the smallest ``m`` whose realized/theoretical ratio
      reaches ``reliability_target`` (the classic "minimum connection time chosen so
      transfers are reliable" rule). ``None`` if never reached.
    * **Net benefit** -- the ``m`` maximising ``realized - lam * missed``: each
      realized connection is a win, each advertised-but-broken one a penalty of
      ``lam``. With ``lam=1`` this is ``argmax(2*realized - theoretical)``.
    """
    s = sweep.sort("min_corr_min")
    reliable = s.filter(pl.col("reliability") >= reliability_target)
    m_reliable = int(reliable["min_corr_min"][0]) if reliable.height else None

    s = s.with_columns(
        net=pl.col("realized") - lam * pl.col("missed")
    )
    best = s.sort(["net", "min_corr_min"], descending=[True, False]).head(1)
    return OptimalResult(
        reliability_target=reliability_target,
        m_reliable=m_reliable,
        lam=lam,
        m_net_benefit=int(best["min_corr_min"][0]),
        net_benefit=float(best["net"][0]),
    )


def overall_stats(cand: pl.DataFrame, *, min_corr_min: int) -> dict:
    """Headline numbers at a chosen minimum correspondence ``m`` (minutes)."""
    m = min_corr_min * 60
    theo = cand.filter(pl.col("sched_slack") >= m)
    theo_n = theo.height
    real_n = int(theo["realized"].sum()) if theo_n else 0
    broken_n = int(theo["broken"].sum()) if theo_n else 0
    # delay-only misses: not cancelled but the passenger missed the bus.
    delay_miss = (
        theo.filter((~pl.col("broken")) & (pl.col("real_slack") < 0)).height
        if theo_n
        else 0
    )
    return {
        "min_corr_min": min_corr_min,
        "theoretical": theo_n,
        "realized": real_n,
        "missed": theo_n - real_n,
        "cancelled_breaks": broken_n,
        "delay_misses": delay_miss,
        "reliability": (real_n / theo_n) if theo_n else None,
        "n_stations": cand["station_id"].n_unique(),
    }
