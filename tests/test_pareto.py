"""Correctness tests for the bus-wait Pareto analysis."""

import polars as pl
import pytest

from correspondence import pareto


def _cand_frame(rows):
    """Build a minimal candidate frame carrying just the columns pareto needs."""
    return pl.DataFrame(
        rows,
        schema_overrides={
            "sched_slack": pl.Float64,
            "real_slack": pl.Float64,
        },
    )


@pytest.fixture
def cand():
    # All advertised at m=0 (sched_slack large). Deficits = -real_slack.
    return _cand_frame(
        [
            # bus X at station A serves two delayed trains: deficits 100 and 200
            dict(station_id="A", bus_trip="X", stop_id="sx", sched_slack=600.0,
                 real_slack=-100.0, broken=False),
            dict(station_id="A", bus_trip="X", stop_id="sx", sched_slack=600.0,
                 real_slack=-200.0, broken=False),
            # bus Y at station B: deficit 60
            dict(station_id="B", bus_trip="Y", stop_id="sy", sched_slack=600.0,
                 real_slack=-60.0, broken=False),
            # a cancelled break (not recoverable by waiting)
            dict(station_id="B", bus_trip="Z", stop_id="sz", sched_slack=600.0,
                 real_slack=-30.0, broken=True),
            # a realized pair (no deficit)
            dict(station_id="A", bus_trip="W", stop_id="sw", sched_slack=600.0,
                 real_slack=120.0, broken=False),
        ]
    )


def test_recoverable_pairs(cand):
    rec = pareto.recoverable_pairs(cand, min_corr_min=0)
    # 3 delay-broken pairs (cancelled Z excluded, realized W excluded)
    assert rec.height == 3
    assert sorted(rec["deficit_s"].to_list()) == [60.0, 100.0, 200.0]


def test_recoverable_excludes_unadvertised():
    # sched_slack below the buffer -> not advertised -> not recoverable
    c = _cand_frame(
        [
            dict(station_id="A", bus_trip="X", stop_id="sx", sched_slack=60.0,
                 real_slack=-100.0, broken=False),
        ]
    )
    assert pareto.recoverable_pairs(c, min_corr_min=2).height == 0  # needs slack>=120


def test_pareto_curve_values(cand):
    curve = pareto.pareto_curve(cand, min_corr_min=0, max_hold_min=4)
    g = {r["hold_min"]: r for r in curve.to_dicts()}
    # h=0: nothing savable
    assert (g[0]["saved"], g[0]["cost_bus_min"]) == (0, pytest.approx(0.0))
    # h=1 (<=60s): only Y(60). one bus held 60s -> 1 min
    assert g[1]["saved"] == 1 and g[1]["cost_bus_min"] == pytest.approx(1.0)
    # h=2 (<=120s): Y(60) + X-train(100). holds: Y=60, X=100 -> 160s = 2.667 min
    assert g[2]["saved"] == 2 and g[2]["cost_bus_min"] == pytest.approx(160 / 60)
    # h=3 (<=180s): same set (200 not yet savable)
    assert g[3]["saved"] == 2 and g[3]["cost_bus_min"] == pytest.approx(160 / 60)
    # h=4 (<=240s): all three. X holds max(100,200)=200, Y=60 -> 260s
    assert g[4]["saved"] == 3 and g[4]["cost_bus_min"] == pytest.approx(260 / 60)


def test_pareto_monotonic(cand):
    curve = pareto.pareto_curve(cand, min_corr_min=0, max_hold_min=6).sort("hold_min")
    saved = curve["saved"].to_list()
    cost = curve["cost_bus_min"].to_list()
    assert saved == sorted(saved)  # non-decreasing
    assert cost == sorted(cost)


def test_pareto_by_station(cand):
    curve = pareto.pareto_curve(
        cand, min_corr_min=0, max_hold_min=4, by_station=True
    )
    a = {r["hold_min"]: r for r in curve.filter(pl.col("station_id") == "A").to_dicts()}
    b = {r["hold_min"]: r for r in curve.filter(pl.col("station_id") == "B").to_dicts()}
    # Station A: X deficits 100,200 (same departure). At h=4 both savable -> 1 saved? No:
    # 'saved' counts connections, not departures -> 2 connections rescued.
    assert a[4]["saved"] == 2 and a[4]["cost_bus_min"] == pytest.approx(200 / 60)
    # Station B: only Y(60)
    assert b[1]["saved"] == 1 and b[1]["cost_bus_min"] == pytest.approx(1.0)


def test_knee_point(cand):
    curve = pareto.pareto_curve(cand, min_corr_min=0, max_hold_min=6)
    knee = pareto.knee_point(curve)
    assert 0 <= knee.hold_min <= 6
    assert knee.saved >= 0


def test_pareto_empty():
    c = _cand_frame(
        [
            dict(station_id="A", bus_trip="W", stop_id="sw", sched_slack=600.0,
                 real_slack=120.0, broken=False),
        ]
    )
    curve = pareto.pareto_curve(c, min_corr_min=0, max_hold_min=3)
    assert curve["saved"].sum() == 0
    assert curve["cost_bus_min"].sum() == pytest.approx(0.0)
