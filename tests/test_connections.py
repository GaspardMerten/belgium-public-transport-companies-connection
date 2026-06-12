"""Correctness tests for the candidate/sweep model.

The scenario is hand-built so every count is known by inspection, and the
vectorised sweep is additionally cross-checked against an independent brute-force
reference implementation.
"""

from datetime import datetime

import polars as pl
import pytest

from correspondence import connections as C

WALK_SPEED = 1.0  # m/s  -> walk_s == manhattan_m (keeps the arithmetic transparent)
MAX_CORR_S = 1800  # 30 min window


def _train(station, trip, arr, delay_s=0, cancelled=False):
    return {
        "station_id": station,
        "trip_id": trip,
        "sched_arr": arr,
        "actual_arr": arr if delay_s == 0 else _shift(arr, delay_s),
        "cancelled": cancelled,
    }


def _bus(station, trip, dep, actual_dep=None, cancelled=False, manhattan_m=100.0):
    return {
        "station_id": station,
        "stop_id": f"stop_{trip}",
        "trip_id": trip,
        "sched_dep": dep,
        "actual_dep": actual_dep if actual_dep is not None else dep,
        "cancelled": cancelled,
        "crow_m": manhattan_m * 0.8,
        "manhattan_m": manhattan_m,
    }


def _shift(dt, seconds):
    from datetime import timedelta

    return dt + timedelta(seconds=seconds)


@pytest.fixture
def scenario():
    d = lambda h, m, s=0: datetime(2025, 5, 12, h, m, s)
    trains = pl.DataFrame(
        [
            _train("S1", "T1", d(10, 0)),  # on time
            _train("S1", "T2", d(11, 0), delay_s=240),  # +4 min
            _train("S1", "T3", d(12, 0)),  # on time
        ]
    )
    buses = pl.DataFrame(
        [
            _bus("S1", "U1", d(10, 3)),  # gap 180  slack 80   realized
            _bus("S1", "U2", d(10, 5)),  # gap 300  slack 200  realized
            _bus("S1", "U3", d(10, 1, 30)),  # gap 90 slack -10 not theoretical
            _bus("S1", "U4", d(10, 10), actual_dep=d(10, 8)),  # gap 600 slack 500 realized
            _bus("S1", "V1", d(11, 3)),  # train+4 -> real_gap -60 -> delay MISS
            _bus("S1", "V2", d(11, 6)),  # train+4 -> real_gap 120 -> realized
            _bus("S1", "W1", d(12, 5), cancelled=True),  # cancelled -> broken
        ]
    )
    return trains, buses


def _brute_sweep(cand: pl.DataFrame, max_minutes: int):
    """Independent O(n*m) reference for the vectorised sweep."""
    rows = cand.to_dicts()
    out = []
    for m in range(max_minutes + 1):
        thr = m * 60
        theo = [r for r in rows if r["sched_slack"] >= thr]
        real = [r for r in theo if r["realized"]]
        out.append((m, len(theo), len(real)))
    return out


def test_build_candidates_filters_window(scenario):
    trains, buses = scenario
    cand = C.build_candidates(
        trains, buses, walk_speed_mps=WALK_SPEED, max_corr_s=MAX_CORR_S
    )
    # 7 intended pairs survive; all cross pairs are outside the 30-min window.
    assert cand.height == 7
    assert set(cand["bus_trip"]) == {"U1", "U2", "U3", "U4", "V1", "V2", "W1"}


def test_slacks_and_realized(scenario):
    trains, buses = scenario
    cand = C.build_candidates(
        trains, buses, walk_speed_mps=WALK_SPEED, max_corr_s=MAX_CORR_S
    )
    by = {r["bus_trip"]: r for r in cand.to_dicts()}
    assert by["U1"]["sched_slack"] == 80 and by["U1"]["realized"]
    assert by["U3"]["sched_slack"] == -10 and not by["U3"]["realized"]
    assert by["U4"]["real_slack"] == 380 and by["U4"]["realized"]
    # V1: train +240s, bus on time at 11:03 -> real_gap = -60 -> miss by delay
    assert by["V1"]["real_gap"] == -60 and not by["V1"]["realized"]
    assert by["V1"]["broken"] is False
    # W1: cancelled bus -> broken, not realized
    assert by["W1"]["broken"] and not by["W1"]["realized"]


def test_sweep_known_values(scenario):
    trains, buses = scenario
    cand = C.build_candidates(
        trains, buses, walk_speed_mps=WALK_SPEED, max_corr_s=MAX_CORR_S
    )
    sweep = C.sweep_min_correspondence(cand, max_minutes=10)
    g = {r["min_corr_min"]: r for r in sweep.to_dicts()}
    # Theoretical: slacks [80,200,-10,500,80,260,200]
    assert (g[0]["theoretical"], g[0]["realized"]) == (6, 4)
    assert (g[2]["theoretical"], g[2]["realized"]) == (4, 3)
    assert (g[4]["theoretical"], g[4]["realized"]) == (2, 2)
    assert (g[5]["theoretical"], g[5]["realized"]) == (1, 1)
    assert (g[9]["theoretical"], g[9]["realized"]) == (0, 0)
    assert g[0]["missed"] == 2
    assert g[4]["reliability"] == pytest.approx(1.0)


def test_sweep_matches_bruteforce(scenario):
    trains, buses = scenario
    cand = C.build_candidates(
        trains, buses, walk_speed_mps=WALK_SPEED, max_corr_s=MAX_CORR_S
    )
    sweep = C.sweep_min_correspondence(cand, max_minutes=40)
    ref = _brute_sweep(cand, 40)
    got = [
        (r["min_corr_min"], r["theoretical"], r["realized"]) for r in sweep.to_dicts()
    ]
    assert got == ref


def test_sweep_by_station_sums_to_global():
    d = lambda h, m: datetime(2025, 5, 12, h, m)
    trains = pl.DataFrame(
        [_train("S1", "T1", d(10, 0)), _train("S2", "T9", d(10, 0))]
    )
    buses = pl.DataFrame(
        [
            _bus("S1", "U1", d(10, 5)),
            _bus("S2", "Z1", d(10, 4)),
            _bus("S2", "Z2", d(10, 7)),
        ]
    )
    cand = C.build_candidates(
        trains, buses, walk_speed_mps=WALK_SPEED, max_corr_s=MAX_CORR_S
    )
    glob = C.sweep_min_correspondence(cand, max_minutes=10)
    per = C.sweep_min_correspondence(cand, max_minutes=10, by_station=True)
    per_sum = (
        per.group_by("min_corr_min")
        .agg(pl.col("theoretical").sum(), pl.col("realized").sum())
        .sort("min_corr_min")
    )
    merged = glob.join(per_sum, on="min_corr_min", suffix="_per")
    assert (merged["theoretical"] == merged["theoretical_per"]).all()
    assert (merged["realized"] == merged["realized_per"]).all()


def test_suggest_optimal(scenario):
    trains, buses = scenario
    cand = C.build_candidates(
        trains, buses, walk_speed_mps=WALK_SPEED, max_corr_s=MAX_CORR_S
    )
    sweep = C.sweep_min_correspondence(cand, max_minutes=10)
    opt = C.suggest_optimal(sweep, reliability_target=0.9)
    # reliability first reaches >=0.9 at m=4 (2/2 = 1.0); m=2 is only 0.75.
    assert opt.m_reliable == 4


def test_empty_candidates_safe():
    empty = C._empty_candidates()
    sweep = C.sweep_min_correspondence(empty, max_minutes=5)
    assert sweep.height == 6
    assert sweep["theoretical"].sum() == 0


def test_overall_stats(scenario):
    trains, buses = scenario
    cand = C.build_candidates(
        trains, buses, walk_speed_mps=WALK_SPEED, max_corr_s=MAX_CORR_S
    )
    st = C.overall_stats(cand, min_corr_min=0)
    assert st["theoretical"] == 6
    assert st["realized"] == 4
    assert st["cancelled_breaks"] == 1  # W1
    assert st["delay_misses"] == 1  # V1
    assert st["n_stations"] == 1
