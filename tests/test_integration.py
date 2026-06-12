"""Integration tests against cached real API data.

Skipped automatically when no MOBILITYTWIN_TOKEN is available (e.g. offline CI).
These validate the real-data plumbing and model invariants, not exact counts.
"""

import os
from datetime import date

import polars as pl
import pytest

from correspondence import connections, pareto

pytestmark = pytest.mark.integration

TOKEN = os.environ.get("MOBILITYTWIN_TOKEN")


@pytest.fixture(scope="module")
def client():
    if not TOKEN:
        pytest.skip("MOBILITYTWIN_TOKEN not set")
    from correspondence.api import MobilityTwinClient

    return MobilityTwinClient()


@pytest.fixture(scope="module")
def tec_result(client):
    from correspondence import pipeline

    return pipeline.run_analysis(client, "tec", date(2025, 5, 12), max_corr_min=30)


def test_methods_detected(tec_result):
    # SNCB carries absolute times; TEC 2025 is delay-only.
    assert tec_result.train_method == "absolute"
    assert tec_result.bus_method == "delay-only"


def test_candidate_invariants(tec_result):
    cand = tec_result.candidates
    assert cand.height > 1000
    # gaps within the configured window, slacks consistent
    assert cand["sched_gap"].min() >= 0
    assert cand["sched_gap"].max() <= 30 * 60
    # realized iff not broken and real_slack >= 0
    expect = (~cand["broken"]) & (cand["real_slack"] >= 0)
    assert (cand["realized"] == expect).all()


def test_sweep_matches_bruteforce_on_real_data(tec_result):
    cand = tec_result.candidates
    sweep = connections.sweep_min_correspondence(cand, max_minutes=30)
    g = {r["min_corr_min"]: r for r in sweep.to_dicts()}
    for m in (0, 3, 7, 12, 25):
        thr = m * 60
        theo = cand.filter(pl.col("sched_slack") >= thr).height
        real = cand.filter(
            (pl.col("sched_slack") >= thr) & pl.col("realized")
        ).height
        assert g[m]["theoretical"] == theo
        assert g[m]["realized"] == real
        assert g[m]["realized"] <= g[m]["theoretical"]


def test_reliability_increases_with_buffer(tec_result):
    sweep = connections.sweep_min_correspondence(tec_result.candidates, max_minutes=25)
    rel = sweep.drop_nulls("reliability")
    lo = rel.filter(pl.col("min_corr_min") == 0)["reliability"][0]
    hi = rel.filter(pl.col("min_corr_min") == 20)["reliability"][0]
    assert hi >= lo  # bigger scheduled buffer -> more robust to delay


def test_per_station_sweep_sums_to_global(tec_result):
    cand = tec_result.candidates
    glob = connections.sweep_min_correspondence(cand, max_minutes=15)
    per = connections.sweep_min_correspondence(cand, max_minutes=15, by_station=True)
    per_sum = (
        per.group_by("min_corr_min")
        .agg(pl.col("theoretical").sum(), pl.col("realized").sum())
        .sort("min_corr_min")
    )
    m = glob.join(per_sum, on="min_corr_min", suffix="_p")
    assert (m["theoretical"] == m["theoretical_p"]).all()
    assert (m["realized"] == m["realized_p"]).all()


def test_pareto_monotonic_real(tec_result):
    curve = pareto.pareto_curve(tec_result.candidates, min_corr_min=2, max_hold_min=15)
    saved = curve.sort("hold_min")["saved"].to_list()
    cost = curve.sort("hold_min")["cost_bus_min"].to_list()
    assert saved == sorted(saved)
    assert cost == sorted(cost)
    knee = pareto.knee_point(curve)
    assert 0 <= knee.hold_min <= 15
