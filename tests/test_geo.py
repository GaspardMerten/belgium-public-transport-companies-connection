import math

import polars as pl
import pytest

from correspondence import geo


def test_haversine_known_distance():
    # Brussels-Midi (50.8358, 4.3361) to Antwerp-Central (51.2172, 4.4210): ~42.6 km
    d = geo.haversine_m(50.8358, 4.3361, 51.2172, 4.4210)
    assert 41_000 < d < 44_000


def test_manhattan_ge_haversine():
    # L1 distance is always >= L2 (crow) distance for the same displacement.
    pts = [(50.83, 4.33, 50.84, 4.35), (51.0, 4.0, 51.005, 4.002)]
    for a, b, c, d in pts:
        assert geo.manhattan_m(a, b, c, d) >= geo.haversine_m(a, b, c, d) - 1e-6


def test_manhattan_axis_aligned_equals_haversine():
    # Pure north-south move: Manhattan == crow distance.
    # The two use slightly different earth models (flat m/deg vs sphere), so they
    # agree to ~0.2%, not exactly.
    d_man = geo.manhattan_m(50.0, 4.0, 50.01, 4.0)
    d_hav = geo.haversine_m(50.0, 4.0, 50.01, 4.0)
    assert d_man == pytest.approx(d_hav, rel=2e-3)


def test_manhattan_components():
    # 0.001 deg lat north + 0.001 deg lon east at lat~50.
    d = geo.manhattan_m(50.0, 4.0, 50.001, 4.001)
    exp_lat = 0.001 * 111_320
    exp_lon = 0.001 * 111_320 * math.cos(math.radians(50.0005))
    assert d == pytest.approx(exp_lat + exp_lon, rel=1e-3)


def test_walk_seconds():
    assert geo.walk_seconds(133.0, 1.33) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        geo.walk_seconds(100.0, 0.0)


def test_expr_versions_match_scalars():
    df = pl.DataFrame(
        {
            "lat1": [50.0, 51.0],
            "lon1": [4.0, 4.2],
            "lat2": [50.01, 51.02],
            "lon2": [4.01, 4.18],
        }
    )
    out = df.with_columns(
        hav=geo.haversine_expr(
            pl.col("lat1"), pl.col("lon1"), pl.col("lat2"), pl.col("lon2")
        ),
        man=geo.manhattan_expr(
            pl.col("lat1"), pl.col("lon1"), pl.col("lat2"), pl.col("lon2")
        ),
    )
    for r in out.iter_rows(named=True):
        assert r["hav"] == pytest.approx(
            geo.haversine_m(r["lat1"], r["lon1"], r["lat2"], r["lon2"]), rel=1e-6
        )
        assert r["man"] == pytest.approx(
            geo.manhattan_m(r["lat1"], r["lon1"], r["lat2"], r["lon2"]), rel=1e-6
        )
