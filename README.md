# SNCB ↔ bus correspondences (De Lijn / TEC)

A Streamlit app + tested analysis library that measures how well buses connect with
trains at Belgian railway stations, using **GTFS schedules** and **realtime
punctuality** from the [MobilityTwin.Brussels](https://mobilitytwin.brussels) API.

For a chosen day it answers:

* How many train→bus correspondences does the **schedule** offer (theoretical)?
* How many are **actually catchable** once you account for real delays and
  cancellations (realtime)?
* What is the **optimal minimum correspondence** (transfer buffer) — overall and per
  station?
* **How long should a bus wait** for a delayed train? (a Pareto / cost–benefit front)

Scope is **SNCB ↔ buses** only (train↔bus transfers), for the pairs **TEC ↔ SNCB**
and **De Lijn ↔ SNCB**.

---

## What a "correspondence" is

A candidate correspondence couples a **train arrival** at an SNCB station with a
**bus departure** from a stop near that station:

* the bus stop is within **500 m crow-flies** of the station (configurable);
* walking time is estimated from the **Manhattan distance** (a street-grid proxy,
  always ≥ straight-line) divided by a walk speed (default 1.33 m/s);
* the scheduled gap is within a **maximum correspondence** window (default 30 min).

For each pair we track, in seconds:

| quantity | meaning |
|---|---|
| `walk_s` | Manhattan walking time stop → station |
| `sched_gap` / `real_gap` | scheduled / actual (bus departure − train arrival) |
| `sched_slack` / `real_slack` | gap − `walk_s` (spare time after walking) |
| `broken` | either leg cancelled |
| `realized` | not broken **and** `real_slack ≥ 0` (passenger actually makes it) |

The **minimum correspondence `m`** is the safety buffer *beyond walking* the planner
guarantees. At buffer `m`:

* **Theoretical(m)** = pairs the schedule offers: `sched_slack ≥ m`.
* **Realtime/Realized(m)** = theoretical pairs that are actually catchable given
  observed delays/cancellations.
* **Reliability(m)** = Realized(m) / Theoretical(m).

Larger `m` drops fragile connections — raising reliability but cutting the number
served. The **optimal `m`** trades these off; the app reports two criteria:

* the smallest `m` reaching a **reliability target** (e.g. 90 %), the classic
  minimum-connection-time rule; and
* the **net-benefit** argmax of `realized − missed`.

This is the *slack-time optimization* problem from the transit literature
([Lee & Schonfeld 1991](https://onlinelibrary.wiley.com/doi/10.1002/atr.5670250304);
[Zhao & Dessouky, *Optimal Slack Time for Schedule-Based Transit Operations*, Transportation Science](https://pubsonline.informs.org/doi/10.1287/trsc.1060.0170)):
slack reduces missed transfers but adds in-vehicle/operating cost.

### How long should a bus wait for a delayed train? (Pareto)

Among advertised connections **broken purely by delay** (not cancellation), a bus
that left too early would need to hold `deficit = walk_s − real_gap` extra seconds
for the passenger to make it. Under a policy "a bus may hold up to **Δ** extra
minutes":

* `saved(Δ)` = connections rescued (deficit ≤ Δ);
* `cost(Δ)` = total imposed bus delay in bus-minutes (each held departure waits as
  long as its largest rescued deficit).

Sweeping Δ traces a **Pareto front** of rescued vs imposed delay; its **knee**
(max-distance-to-chord) is the recommended extra wait. This is the
**vehicle-holding** control strategy; cost here is passenger-agnostic (no load data),
so it is a lower bound on the real onboard-delay cost.

---

## Data reality (important)

The API exposes per-operator GTFS and a daily punctuality table
(`scheduled = actual − delay`). Joinability of punctuality to the schedule differs by
operator and **era**, which is why the two pairs use different date windows:

| operator | usable window | punctuality timing | how schedule is recovered |
|---|---|---|---|
| **SNCB** | both eras (2024-08 →, 2026) | absolute times + delays | `scheduled = actual − delay` |
| **TEC** | **2025** (≈ 2024-08 → 2025-08) | **delays only, no absolute times** | join GTFS `stop_times` (100 % on `trip_id`+`stop_sequence`), `actual = scheduled + delay` |
| **De Lijn** | **2026** up to ≈ **2026-04-28** | absolute times + delays | `scheduled = actual − delay` |

There is **no single day where all three operators have joinable realtime data**, so
the app is pair-aware: **TEC ↔ SNCB uses a 2025 day**, **De Lijn ↔ SNCB a 2026 day**.
Older De Lijn and 2026 TEC realtime are not event-joinable to their schedules
(different ID namespaces / missing absolute times) and are intentionally excluded.

ID normalization handled automatically: SNCB stops/stations collapse to their bare
UIC code; De Lijn punctuality `stop_id` maps to GTFS `stop_code`; TEC `stop_id`
matches directly.

The `events` module auto-detects which timing method to use per operator/day, so the
pipeline is uniform across both eras.

---

## Layout

```
src/correspondence/
  geo.py          crow-flies / Manhattan distance, walk time
  api.py          cached MobilityTwin client (downloads to .cache/data)
  gtfs.py         SNCB stations, bus stops, 500 m spatial join
  events.py       punctuality -> unified (scheduled, actual) events (auto method)
  connections.py  candidate pairs, min-correspondence sweep, optimal
  pareto.py       bus-wait rescued-vs-cost Pareto front + knee
  pipeline.py     day + operator -> candidates + per-station summary
  config.py       the two pairs and their valid windows
app/streamlit_app.py
tests/            unit tests (synthetic, exact answers) + integration (cached data)
```

## Running

```bash
pip install -e .            # or: pip install -r requirements.txt
export MOBILITYTWIN_TOKEN=<your token>
streamlit run app/streamlit_app.py
```

The token can also be pasted into the sidebar. Downloads are cached under `.cache/`.

## Tests

```bash
pip install pytest
pytest                      # unit tests always run; integration runs only if
                            # MOBILITYTWIN_TOKEN is set (otherwise skipped)
```

The core math is validated against hand-computed scenarios **and** an independent
brute-force reference for the sweep; integration tests check real-data invariants
(`realized ≤ theoretical`, reliability rising with buffer, per-station sums ==
global, Pareto monotonicity).

## Caveats

* "Theoretical" is taken over **observed** trip-stop events (~90 %+ of trips appear
  in the realtime feed); fully unobserved trips are excluded, keeping theory and
  realtime on the same event set.
* Each correspondence counts as one passenger-unit; we have no boarding/transfer
  volumes, so the Pareto cost is bus-delay-minutes, not passenger-minutes.
* Walking time is a Manhattan estimate, not routed on the street network.
