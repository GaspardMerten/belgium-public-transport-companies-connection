"""SNCB <-> bus correspondence explorer (De Lijn / TEC).

Run with:  streamlit run app/streamlit_app.py
Needs a MobilityTwin API token (MOBILITYTWIN_TOKEN env var or the sidebar field).
"""

from __future__ import annotations

import os
from datetime import date

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from correspondence import connections, pareto, pipeline
from correspondence.api import MobilityTwinClient, MobilityTwinError
from correspondence.config import (
    DEFAULT_MAX_CORR_MIN,
    DEFAULT_MIN_CORR_MIN,
    DEFAULT_RADIUS_M,
    DEFAULT_WALK_SPEED_MPS,
    PAIRS,
)

st.set_page_config(page_title="SNCB ↔ Bus correspondences", layout="wide")

ALL_STATIONS = "— All stations —"


# --------------------------------------------------------------------------- #
# Cached data access
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_client(token: str) -> MobilityTwinClient:
    return MobilityTwinClient(token=token)


@st.cache_data(show_spinner="Downloading & computing correspondences…", ttl=3600)
def analyse(token: str, operator: str, day: date, radius_m: float, walk_speed: float,
            max_corr_min: int):
    client = get_client(token)
    res = pipeline.run_analysis(
        client, operator, day,
        radius_m=radius_m, walk_speed_mps=walk_speed, max_corr_min=max_corr_min,
    )
    # Return plain frames + scalars so they cache cleanly.
    return {
        "candidates": res.candidates,
        "stations": res.stations,
        "train_method": res.train_method,
        "bus_method": res.bus_method,
        "n_train_arrivals": res.n_train_arrivals,
        "n_bus_departures": res.n_bus_departures,
    }


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
st.sidebar.title("⚙️ Parameters")

token = os.environ.get("MOBILITYTWIN_TOKEN", "")
token = st.sidebar.text_input("API token", value=token, type="password")

pair_key = st.sidebar.selectbox(
    "Operator pair", options=list(PAIRS.keys()),
    format_func=lambda k: PAIRS[k].label,
)
cfg = PAIRS[pair_key]
st.sidebar.caption(cfg.note)

day = st.sidebar.date_input(
    "Service day",
    value=cfg.default_day, min_value=cfg.min_day, max_value=cfg.max_day,
    format="YYYY-MM-DD",
)

st.sidebar.markdown("---")
radius_m = st.sidebar.slider("Max stop distance (m, crow-flies)", 100, 1000,
                             int(DEFAULT_RADIUS_M), step=50)
walk_speed = st.sidebar.slider("Walk speed (m/s)", 0.8, 2.0, DEFAULT_WALK_SPEED_MPS,
                               step=0.01)
max_corr_min = st.sidebar.slider("Max correspondence (min)", 5, 60,
                                 DEFAULT_MAX_CORR_MIN, step=5)
min_corr_min = st.sidebar.slider("Chosen min correspondence (min)", 0, max_corr_min,
                                 min(DEFAULT_MIN_CORR_MIN, max_corr_min))
rel_target = st.sidebar.slider("Reliability target", 0.5, 1.0, 0.9, step=0.05)

st.title("🚆↔🚌 SNCB correspondences with " + cfg.label.split("↔")[0].strip())
st.caption(
    "Theoretical = connections the **schedule** offers with at least the chosen "
    "buffer beyond walking. Realtime = those **actually catchable** given observed "
    "delays and cancellations. Walking time uses Manhattan distance; a stop counts "
    "only within the crow-flies radius of the station."
)

if not token:
    st.info("Enter your MobilityTwin API token in the sidebar to begin.")
    st.stop()

try:
    data = analyse(token, cfg.operator, day, float(radius_m), float(walk_speed),
                   int(max_corr_min))
except MobilityTwinError as e:
    st.error(f"Data error: {e}")
    st.stop()
except Exception as e:  # noqa: BLE001
    st.exception(e)
    st.stop()

cand: pl.DataFrame = data["candidates"]
stations: pl.DataFrame = data["stations"]

if cand.height == 0:
    st.warning("No candidate correspondences found for these settings.")
    st.stop()

# Station selector
station_names = (
    stations.select("station_id", "station_name").drop_nulls().to_dicts()
)
name_by_id = {r["station_id"]: (r["station_name"] or r["station_id"]) for r in station_names}
options = [ALL_STATIONS] + [
    f'{name_by_id[r["station_id"]]}  ({r["station_id"]})'
    for r in stations.to_dicts() if r["station_id"] in name_by_id
]
sel = st.selectbox("Focus station", options=options)
if sel == ALL_STATIONS:
    view = cand
    scope_label = "all stations"
else:
    sid = sel.split("(")[-1].rstrip(")").strip()
    view = cand.filter(pl.col("station_id") == sid)
    scope_label = sel

st.caption(
    f"Methods — train: **{data['train_method']}**, bus: **{data['bus_method']}** · "
    f"{data['n_train_arrivals']:,} train arrivals · "
    f"{data['n_bus_departures']:,} nearby bus departures · "
    f"{cand['station_id'].n_unique()} stations with candidates"
)

# --------------------------------------------------------------------------- #
# Headline metrics at the chosen minimum correspondence
# --------------------------------------------------------------------------- #
stat = connections.overall_stats(view, min_corr_min=min_corr_min)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Theoretical", f"{stat['theoretical']:,}")
c2.metric("Realtime (realized)", f"{stat['realized']:,}")
c3.metric("Missed", f"{stat['missed']:,}")
c4.metric("Reliability",
          f"{stat['reliability']*100:.1f}%" if stat["reliability"] is not None else "—")
c5.metric("Cancelled / delay-missed", f"{stat['cancelled_breaks']:,} / {stat['delay_misses']:,}")

# --------------------------------------------------------------------------- #
# The min-correspondence sweep
# --------------------------------------------------------------------------- #
sweep = connections.sweep_min_correspondence(view, max_minutes=max_corr_min)
opt = connections.suggest_optimal(sweep, reliability_target=rel_target)

st.subheader("Connections vs minimum correspondence")
sdf = sweep.to_pandas()
fig = go.Figure()
fig.add_trace(go.Scatter(x=sdf["min_corr_min"], y=sdf["theoretical"],
                         name="Theoretical (schedule)", mode="lines",
                         line=dict(color="#1f77b4")))
fig.add_trace(go.Scatter(x=sdf["min_corr_min"], y=sdf["realized"],
                         name="Realtime (actually done)", mode="lines",
                         line=dict(color="#2ca02c")))
fig.add_trace(go.Scatter(x=sdf["min_corr_min"], y=sdf["missed"],
                         name="Missed", mode="lines",
                         line=dict(color="#d62728", dash="dot")))
fig.add_vline(x=min_corr_min, line_dash="dash", line_color="gray",
              annotation_text="chosen")
if opt.m_reliable is not None:
    fig.add_vline(x=opt.m_reliable, line_dash="dot", line_color="#2ca02c",
                  annotation_text=f"≥{int(rel_target*100)}% reliable")
fig.update_layout(xaxis_title="Minimum correspondence buffer beyond walking (min)",
                  yaxis_title="Number of correspondences",
                  legend=dict(orientation="h"), height=420, margin=dict(t=30))
st.plotly_chart(fig, width='stretch')

cleft, cright = st.columns(2)
with cleft:
    rfig = go.Figure()
    rfig.add_trace(go.Scatter(x=sdf["min_corr_min"], y=sdf["reliability"],
                              mode="lines", line=dict(color="#9467bd")))
    rfig.add_hline(y=rel_target, line_dash="dot", line_color="gray")
    rfig.update_layout(title="Reliability (realized / theoretical)",
                       xaxis_title="Min correspondence (min)",
                       yaxis_title="Reliability", yaxis_range=[0, 1],
                       height=320, margin=dict(t=40))
    st.plotly_chart(rfig, width='stretch')
with cright:
    st.markdown("#### Suggested optimal minimum correspondence")
    if opt.m_reliable is not None:
        st.success(
            f"**{opt.m_reliable} min** — smallest buffer reaching "
            f"{int(rel_target*100)}% reliability for {scope_label}."
        )
    else:
        st.warning(
            f"Reliability never reaches {int(rel_target*100)}% within "
            f"{max_corr_min} min for {scope_label}. Best is "
            f"{sweep['reliability'].max()*100:.1f}%."
        )
    st.info(
        f"Net-benefit optimum (realized − missed): **{opt.m_net_benefit} min**."
    )
    st.caption(
        "Larger buffers drop fragile connections, raising reliability but cutting "
        "the total number served — the optimum trades the two off."
    )

# --------------------------------------------------------------------------- #
# Pareto: how long should a bus wait for a delayed train?
# --------------------------------------------------------------------------- #
st.subheader("How long should a bus wait for a delayed train? (Pareto)")
st.caption(
    "Among connections advertised at the chosen minimum correspondence that are "
    "broken purely by delay, how many are rescued if buses may hold up to Δ extra "
    "minutes — versus the total bus-delay that imposes."
)
curve = pareto.pareto_curve(view, min_corr_min=min_corr_min,
                            max_hold_min=min(15, max_corr_min))
knee = pareto.knee_point(curve)
cdf = curve.to_pandas()

pcol1, pcol2 = st.columns([3, 2])
with pcol1:
    pfig = go.Figure()
    pfig.add_trace(go.Scatter(x=cdf["cost_bus_min"], y=cdf["saved"],
                              mode="lines+markers", text=cdf["hold_min"],
                              hovertemplate="hold=%{text} min<br>cost=%{x:.0f} bus-min"
                                            "<br>saved=%{y}",
                              line=dict(color="#ff7f0e")))
    if knee.cost_bus_min or knee.saved:
        pfig.add_trace(go.Scatter(x=[knee.cost_bus_min], y=[knee.saved],
                                  mode="markers", name="knee",
                                  marker=dict(size=14, color="#d62728", symbol="star")))
    pfig.update_layout(title="Pareto front: connections rescued vs imposed bus delay",
                       xaxis_title="Imposed bus delay (bus-minutes)",
                       yaxis_title="Connections rescued",
                       height=380, margin=dict(t=40), showlegend=False)
    st.plotly_chart(pfig, width='stretch')
with pcol2:
    st.metric("Recommended extra wait (knee)", f"{knee.hold_min} min")
    st.write(
        f"At a **{knee.hold_min}-minute** maximum hold, buses rescue "
        f"**{knee.saved:,}** delay-broken connections for **{knee.cost_bus_min:,.0f}** "
        f"bus-minutes of imposed delay."
    )
    hfig = go.Figure()
    hfig.add_trace(go.Scatter(x=cdf["hold_min"], y=cdf["saved"], mode="lines",
                              name="rescued"))
    hfig.add_vline(x=knee.hold_min, line_dash="dot", line_color="#d62728")
    hfig.update_layout(title="Rescued vs max hold", xaxis_title="Max hold (min)",
                       yaxis_title="Rescued", height=240, margin=dict(t=40),
                       showlegend=False)
    st.plotly_chart(hfig, width='stretch')

# --------------------------------------------------------------------------- #
# Per-station table & optimal-per-station
# --------------------------------------------------------------------------- #
st.subheader("Per-station breakdown")
per = connections.sweep_min_correspondence(cand, max_minutes=max_corr_min,
                                           by_station=True)
# optimal min-corr per station at the reliability target
opt_per = (
    per.filter(pl.col("reliability") >= rel_target)
    .group_by("station_id")
    .agg(opt_min_corr=pl.col("min_corr_min").min())
)
at_chosen = (
    per.filter(pl.col("min_corr_min") == min_corr_min)
    .select("station_id", "theoretical", "realized", "missed", "reliability")
)
table = (
    stations.join(at_chosen, on="station_id", how="left")
    .join(opt_per, on="station_id", how="left")
    .select(
        pl.col("station_name").alias("station"),
        "station_id",
        pl.col("theoretical").alias("theo@chosen"),
        pl.col("realized").alias("real@chosen"),
        pl.col("reliability").alias("reliability@chosen"),
        "opt_min_corr",
        "n_trains", "n_buses",
        pl.col("med_walk_s").round(0).alias("med_walk_s"),
    )
    .sort("theo@chosen", descending=True, nulls_last=True)
)
st.caption(
    "`opt_min_corr` = smallest buffer reaching the reliability target at that "
    "station (blank = never reached)."
)
st.dataframe(table.to_pandas(), width='stretch', height=420)

st.download_button(
    "⬇️ Download per-station table (CSV)",
    table.write_csv(),
    file_name=f"per_station_{cfg.operator}_{day}.csv",
    mime="text/csv",
)
