"""How long should a bus wait for a delayed train? A Pareto analysis.

When a connecting train is late, a bus that departs on time leaves its
transferring passengers behind. The bus *could* hold a few extra minutes to catch
them -- but that delays everyone already on board. This module quantifies that
trade-off.

Setup
-----
Fix a minimum correspondence ``m`` (defining which pairs are *advertised*
connections). Among advertised connections, the ones **broken purely by delay**
(not cancellations) are the recoverable ones: the bus left too early relative to
the delayed train. For such a pair the bus would need to hold

    ``deficit = walk_s - real_gap``   (= -real_slack, > 0)

extra seconds for the passenger to make it.

Policy
------
"A bus departure may hold up to ``Delta`` extra seconds for connecting passengers."
A single bus departure can serve several connecting trains, so under cap ``Delta``
it holds by the largest savable deficit at that departure (capped at ``Delta``);
that one hold rescues every connection at the departure whose deficit is <= the
hold.

* ``saved(Delta)``   -- number of broken connections rescued.
* ``cost(Delta)``    -- total imposed bus delay (bus-seconds), summed over held
  departures. This is the passenger-agnostic cost proxy (we have no load data);
  see :func:`pareto_curve` notes.

Sweeping ``Delta`` traces a Pareto front of ``saved`` vs ``cost``; its knee is the
recommended hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


def recoverable_pairs(cand: pl.DataFrame, *, min_corr_min: int) -> pl.DataFrame:
    """Advertised-at-``m`` connections broken by delay alone, with their deficit.

    One row per (bus departure, broken connection): columns ``station_id``,
    ``bus_trip``, ``stop_id``, ``deficit_s`` (>0).
    """
    m = min_corr_min * 60
    rec = cand.filter(
        (pl.col("sched_slack") >= m)
        & (~pl.col("broken"))
        & (pl.col("real_slack") < 0)
    ).with_columns(deficit_s=-pl.col("real_slack"))
    return rec.select(["station_id", "bus_trip", "stop_id", "deficit_s"])


def pareto_curve(
    cand: pl.DataFrame,
    *,
    min_corr_min: int,
    max_hold_min: int,
    step_min: int = 1,
    by_station: bool = False,
) -> pl.DataFrame:
    """Trace ``saved`` vs imposed ``cost`` as the maximum hold ``Delta`` grows.

    Returns a tidy frame (optionally per station) with one row per hold value and
    columns ``hold_min``, ``saved`` (connections rescued) and ``cost_bus_min``
    (total imposed bus delay, in minutes).

    Cost model: under hold cap ``Delta`` a bus departure holds by
    ``min(Delta, max deficit of its savable connections <= Delta)``. Because a hold
    of ``h`` rescues every connection at that departure with ``deficit <= h``, the
    departure's hold equals the largest rescued deficit, and that single hold is the
    cost charged for the departure (not summed per passenger).
    """
    rec = recoverable_pairs(cand, min_corr_min=min_corr_min)
    holds = [h for h in range(0, max_hold_min + 1, step_min)]
    group_keys = ["station_id"] if by_station else []

    if rec.height == 0:
        if by_station:
            stations = cand.select("station_id").unique()
            grid = stations.join(pl.DataFrame({"hold_min": holds}), how="cross")
        else:
            grid = pl.DataFrame({"hold_min": holds})
        return grid.with_columns(
            saved=pl.lit(0, dtype=pl.Int64),
            cost_bus_min=pl.lit(0.0, dtype=pl.Float64),
        ).sort(group_keys + ["hold_min"])

    rows = []
    for h in holds:
        cap = h * 60
        savable = rec.filter(pl.col("deficit_s") <= cap)
        # connections rescued
        saved = (
            savable.group_by(group_keys).agg(pl.len().alias("saved"))
            if group_keys
            else pl.DataFrame({"saved": [savable.height]})
        )
        # one hold per bus departure = max rescued deficit at that departure
        per_dep = savable.group_by(group_keys + ["bus_trip", "stop_id"]).agg(
            pl.col("deficit_s").max().alias("hold_s")
        )
        cost = (
            per_dep.group_by(group_keys).agg(
                (pl.col("hold_s").sum() / 60.0).alias("cost_bus_min")
            )
            if group_keys
            else pl.DataFrame({"cost_bus_min": [per_dep["hold_s"].sum() / 60.0]})
        )
        row = (
            saved.join(cost, on=group_keys, how="full", coalesce=True)
            if group_keys
            else pl.concat([saved, cost], how="horizontal")
        )
        row = row.with_columns(hold_min=pl.lit(h, dtype=pl.Int64))
        rows.append(row)

    out = pl.concat(rows, how="vertical_relaxed")
    if by_station:
        # ensure every station present for every hold even with no savable pairs
        stations = cand.select("station_id").unique()
        grid = stations.join(pl.DataFrame({"hold_min": holds}), how="cross")
        out = grid.join(out, on=group_keys + ["hold_min"], how="left")
    out = out.with_columns(
        pl.col("saved").fill_null(0).cast(pl.Int64),
        pl.col("cost_bus_min").fill_null(0.0),
    )
    return out.sort(group_keys + ["hold_min"])


@dataclass
class KneePoint:
    hold_min: int
    saved: int
    cost_bus_min: float


def knee_point(curve: pl.DataFrame) -> KneePoint:
    """Pareto knee of a (non per-station) ``saved`` vs ``cost`` curve.

    Uses the classic maximum-distance-to-chord method on the (cost, saved) points.
    The knee is the hold beyond which extra bus delay buys little extra rescue.
    """
    c = curve.sort("hold_min")
    xs = c["cost_bus_min"].to_list()
    ys = c["saved"].to_list()
    holds = c["hold_min"].to_list()
    n = len(xs)
    if n <= 2 or (xs[-1] == xs[0] and ys[-1] == ys[0]):
        # no trade-off to speak of; recommend the smallest hold reaching max saved.
        max_saved = max(ys) if ys else 0
        for h, y in zip(holds, ys):
            if y >= max_saved:
                idx = holds.index(h)
                return KneePoint(int(h), int(ys[idx]), float(xs[idx]))
        return KneePoint(int(holds[0]), int(ys[0]), float(xs[0]))

    x0, y0 = xs[0], ys[0]
    x1, y1 = xs[-1], ys[-1]
    dx, dy = x1 - x0, y1 - y0
    norm = (dx * dx + dy * dy) ** 0.5 or 1.0
    best_i, best_d = 0, -1.0
    for i in range(n):
        # perpendicular distance from point i to the chord (start..end)
        d = abs(dy * (xs[i] - x0) - dx * (ys[i] - y0)) / norm
        if d > best_d:
            best_d, best_i = d, i
    return KneePoint(int(holds[best_i]), int(ys[best_i]), float(xs[best_i]))
