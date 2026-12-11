# Predictive Fleet Dispatch Simulator

> **Documentation & Reports:** The full technical documentation ([`DOCUMENTATION.md`](docs/DOCUMENTATION.md)), the market readiness analysis report ([`MARKET_READINESS_REPORT.md`](docs/MARKET_READINESS_REPORT.md)), and the project proposals ([`Project Proposal Predictive Fleet Dispatch & Routing Optimization.pdf`](docs/Project%20Proposal%20Predictive%20Fleet%20Dispatch%20%26%20Routing%20Optimization.pdf)) are located in the [`docs/`](docs/) directory.

An interactive demonstrator that compares two courier-dispatch policies on the **real street network and real
restaurants of Mansoura, Egypt**:

| Policy | Rule |
|---|---|
| **Nearest-driver baseline** | When an order arrives, send the nearest idle courier immediately. Kitchen delays are invisible, so couriers often wait at busy restaurants. |
| **Predictive dispatch** | Forecast when each order will be ready and jointly match couriers just in time, minimizing deadhead driving, courier idle wait, food waiting time, and total delivery time. |

Both policies run on an **identical world** (same orders, kitchens, couriers and random events). The only difference is
*how and when* couriers are matched and dispatched, so any difference in results is attributable to the policy.

This is the application layer of the project *Predictive Fleet Dispatch & Routing Optimization*. The ML component
(prep-time/friction regression on the DoorDash ETA dataset) runs live via `backend/model/friction_model.pkl`; see [Machine learning pipeline](#machine-learning-pipeline).

---

## Features

- Real street network from OpenStreetMap: couriers follow actual roads, respect one-way streets, and travel times come from road class speeds.
- Real restaurants (OSM `amenity=restaurant|fast_food`) sampled for each scenario. Hover a restaurant to see its name.
- Scenario panel with presets and sliders for demand, fleet size, overloaded kitchens and traffic.
- Map view toggle between the two policies, at the same simulated moment.
- Playback speed from **1× (real time) to 500×**, a scrubber, and a simulated clock.
- Results panel: headline summary, final KPI table, live counters and over-time charts.

## Architecture

```
┌────────────────────────┐   POST /simulate (JSON)    ┌─────────────────────────────┐
│ Next.js frontend       │ ─────────────────────────► │ FastAPI backend             │
│  • Leaflet + OSM tiles │                            │  main.py  API               │
│  • scenario controls   │ ◄───────────────────────── │  sim.py   world + policies  │
│  • animation & charts  │  per-driver street paths   │  city.py  OSM graph+routing │
└────────────────────────┘  + timestamps + KPIs       └──────────────┬──────────────┘
                                                                     │ first run only
                                                          Overpass API (OpenStreetMap)
                                                          → backend/data/city_cache.json
```

The backend returns, for each policy, every courier's timeline as segments `[t0, t1, state, street polyline]`.
The frontend interpolates along those polylines, so animation is smooth at any speed and the payload stays small.

### Routing

Roads are downloaded once from the Overpass API and cached. Routing is a local Dijkstra search over that graph
(`city.py`), which gives street-accurate paths and travel times with no per-request API calls, no rate limits and
no API key. Free-flow speeds by road class (e.g. primary 40 km/h, residential 25 km/h) are multiplied by the
scenario's **traffic multiplier**.

Google Maps Routes API (or OSRM) can replace this: only `dijkstra()` and `path()` in `city.py` and the two lines
that read from `routes` in `sim.py` need to change.

### Friction model

All sources of friction are identical for both policies, so the comparison stays fair.

| Friction | How it is modelled | Visible to the predictor? |
|---|---|---|
| Real order friction | Drawn from held-out DoorDash orders; true ready time and model prediction come directly from the dataset and trained model | Predicted via `friction_model.pkl` |
| Overloaded kitchens | Selected restaurants get a rush (12% of demand per overloaded kitchen) drawn from the most congested 10% of real orders | Yes (via order load features) |
| Traffic | Global multiplier on free-flow travel times, plus ±15% log-normal noise per leg | Expected value only |
| Courier acceptance | 10–60 s before the courier starts moving | Mean (35 s) |
| Parking and handover | 1–4 min at the restaurant, 1–3 min at the customer | No |
| Demand shape | Orders follow a dinner-peak (triangular) profile over one simulated hour | n/a |

### Dispatch logic (`sim.py → simulate`)

Every 10 simulated seconds:

- **Baseline:** iterates over waiting orders in arrival (FIFO) order and immediately dispatches the nearest idle courier.
- **Predictive:** uses rolling-horizon global minimum-cost bipartite matching (`scipy.optimize.linear_sum_assignment`) combined with ML ready-time just-in-time gating.

### Predictive policy details

The predictive policy is *anticipatory* and *jointly optimized*, using only information a real dispatcher has:

- **Just-in-time ML gating:** orders whose predicted ready time is still too far ahead are held back so couriers stay free for ready or soon-ready orders instead of waiting at slow kitchens.
- **Global spatial–temporal matching:** solves a 1-to-1 minimum-cost assignment across available couriers and eligible orders, jointly minimizing deadhead drive time to the restaurant, predicted driver idle wait, and food waiting time.
- **Shadow bidding (3-minute lookahead):** couriers finishing a drop-off within 3 minutes participate in the assignment matrix so a distant idle courier does not steal an order from a courier finishing right next door, without prematurely locking busy couriers.
- **Tail-latency aging:** waiting ready orders accumulate priority over time (with a steeper slope past 40 minutes) so far-away orders never starve and 90th-percentile delivery times also improve.

The baseline is deliberately the status-quo rule from the proposal (nearest idle courier, immediate dispatch). A stronger baseline, for example with order batching, would narrow the gap.

### When does predictive dispatch win?

By eliminating both wasted restaurant idle wait and cross-city deadhead driving, predictive dispatch raises effective fleet capacity and clears queues faster—reducing **driver idle time**, **food waiting time**, and **average / P90 delivery time** together:

- Large gains: tight fleets (many orders per courier), overloaded kitchens, high traffic, and accurate ready-time predictions.
- Moderate gains: plentiful couriers or light demand (Off-peak), where idle wait and food waiting time still drop meaningfully.

Use **Test across 10 random scenarios** to measure this honestly: it reruns the current settings on 10 random seeds and shows every
result (delivery time, driver idle, food wait, and throughput), including any losses. The `POST /evidence?runs=10` endpoint returns the same data.

### Metrics

| Metric | Definition |
|---|---|
| Average / 90th-percentile delivery time | order created → delivered |
| Driver idle wait per order | minutes the courier stands at the restaurant before the food is ready |
| Food waiting per order | minutes the food sits ready before the courier arrives (cold-food proxy) |
| Delivered within 45 min | share of orders delivered within 45 minutes |
| Orders per driver-hour | fleet throughput over the time needed to finish all orders |

---

## Requirements

| Tool | Version | Check |
|---|---|---|
| Python | 3.9 or newer | `python --version` |
| Node.js | 18 or newer (with npm) | `node --version` |
| Internet | needed for the first run (map data) and for map tiles | |

## Installation and running

Use two terminals: one for the backend, one for the frontend.

### 1. Backend

```bash
cd backend

# create an isolated environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows (PowerShell / cmd)

pip install -r requirements.txt

# start the API
uvicorn main:app --reload --port 8000
```

Check it at <http://localhost:8000/health> (should return `{"status":"ok"}`) and the interactive API docs at <http://localhost:8000/docs>.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000>. A simulation starts automatically.

### 3. Using the demonstrator

1. Pick a scenario preset (Off-peak, Dinner rush, Kitchen overload, City congestion) or adjust the sliders, then press **Run simulation**.
2. Use **Nearest-driver baseline / Predictive dispatch** above the map to switch views. The simulated moment is kept, so you can flip between them mid-rush.
3. Control playback with Play/Pause, the scrubber and the speed selector (1× real time up to 500×).
4. Read the **Results** panel. The charts show the policies diverging over time; **New random scenario** changes the random seed (orders, restaurants, couriers).

What to try: *Off-peak* shows moderate gains (plenty of couriers), while *Dinner rush*, *Kitchen overload*, and *City congestion* show the largest reductions in delivery time, driver idle wait, and food waiting time.

## Configuration

| Setting | Where | Default | Purpose |
|---|---|---|---|
| `CITY_CENTER` | backend env var | `31.0409,31.3785` (Mansoura) | `lat,lng` of the simulated area |
| `CITY_RADIUS_M` | backend env var | `2500` | radius of the area in metres |
| `NEXT_PUBLIC_API` | frontend env var | `http://localhost:8000` | backend URL |
| `START_HOUR` | `frontend/app/page.js` | `19` | cosmetic start of the simulated clock |

To simulate another city, delete `backend/data/city_cache.json`, set `CITY_CENTER`, and rerun `python prefetch.py`.
The map's initial view in `frontend/app/Map.js` is overridden by the backend's `center` once a simulation loads.

## API

`POST /simulate` with JSON (all fields optional; defaults shown):

```json
{ "drivers": 10, "restaurants": 8, "orders": 100, "hot": 0, "traffic": 1.3, "seed": 1 }
```

Response (abbreviated): `center`, `horizon` (seconds), `restaurants[]` (name, lat, lng, hot), `orders[]` (restaurant index, creation time, true ready time, predicted ready time, customer location) and, per policy under `algos.baseline` / `algos.predictive`: `drivers[]` (start point and street-path segments), `res[]` (arrive, pickup and delivery times per order) and `kpi`.
Times are seconds from the start of the simulated hour. `GET /health` is a liveness check.

## Project structure

```
backend/
  main.py          API endpoints (/health, /model, /simulate, /evidence)
  sim.py           world generation, friction model, baseline + predictive dispatch policies, KPIs
  ml.py            pickle model loader and live inference wrapper
  city.py          OSM download + cache, road graph, Dijkstra routing
  prefetch.py      one-time data download
  data/            city_cache.json (created on first run)
  model/           friction_model.pkl, order_bank.npz, metrics.json
ml/
  train.py         offline training pipeline on the DoorDash ETA dataset
frontend/app/
  page.js          controls, results, charts, playback clock, 10-scenario robustness test
  Map.js           Leaflet map and animation
  globals.css, layout.js
```

## Machine learning pipeline

The model is trained offline on the DoorDash ETA dataset and served by the backend for live inference.

```
DoorDash CSV ──► ml/train.py ──► backend/model/  friction_model.pkl      (pickled XGBoost / gradient boosting)
 (Kaggle)        time-split,                      order_bank.npz          (held-out real orders)
                 evaluated                        metrics.json            (honest test metrics)
                                                         │
                          backend/ml.py loads ───────────┘
                          sim.py: for every simulated order → model.predict(features) → predicted ready time
                          the predictive policy uses it; the baseline ignores it
```

### Train it

1. Download `historical_data.csv` from <https://www.kaggle.com/datasets/dharun4772/doordash-eta-prediction>.
2. In the backend virtual environment (`pip install -r backend/requirements.txt`), from the project root:
   ```bash
   python ml/train.py path/to/historical_data.csv
   ```
3. It prints the held-out metrics (MAE/RMSE/R² vs a constant guess) and writes the three files into `backend/model/`.
4. Restart the backend. The Results panel now says "Predictor: XGBoost trained on DoorDash data".

Without these files the app falls back to an internal synthetic kitchen queue.

### How it works

- **Target:** friction = delivery time − driving estimate (the non-driving time: kitchen, waiting, handover).
- **Features (38):** cyclic time-of-day and weekend indicators, basket size/pricing ratios (`total_items`, `subtotal`, `avg_item_price`, `price_range`, `items_per_distinct`), live fleet supply/demand ratios (`free_dashers`, `orders_per_dasher`, `orders_per_free`, `busy_ratio`, `supply_gap`), order protocol & market metadata, train-only smoothed target encodings (out-of-fold on train for `store_id`), and strictly causal rolling friction computed only from orders already delivered before each order's creation timestamp.
- **Validation:** chronological 70/15/15 split with a 3 h gap; the model never sees later orders or the held-out bank.
- **Model export:** serialized via Python's standard `pickle` (`backend/model/friction_model.pkl`).
- **Simulation link:** each simulated order is matched to a real held-out DoorDash order. That order supplies the features
  and the true friction; the model predicts the friction from the features. The demo's prediction error is therefore the
  model's real held-out error. Overloaded kitchens draw orders from the most congested 10% of real orders.
- **Predicted ready time** = order time + `READY_FRACTION` × predicted friction (default 0.6, env var `READY_FRACTION`).
  The same factor is applied to the truth.
- Predictions are computed with `model.predict` when each scenario is generated; the dispatcher only reads them when the order arrives.

### Assumptions to state when presenting

- `READY_FRACTION` is an assumption: the dataset does not say how much of the friction is kitchen readiness versus dispatch and courier travel.
- Travel on the map uses OSM street routing, but the model's driving-estimate feature comes from the dataset order (a real deployment would feed it the routing ETA).
- The data is US 2015; the map is Mansoura. The demo shows the mechanism, not a Mansoura forecast.
- Use **Test across 10 random scenarios** to report gains honestly across varying random seeds.

## Limitations

- **Simulation, not deployment.** Orders, kitchens and courier behaviour are synthetic; restaurants and streets are real.
- **Single-order assignment.** Rolling-horizon bipartite matching optimizes courier–order pairing and timing, without multi-order batching/stacking per courier.
- **Simplified traffic.** A global multiplier plus noise, not time-of-day traffic or live Google traffic.
- **Positions are interpolated** at constant speed along each leg's street path.
- Results are illustrative of one random scenario; use several seeds before drawing conclusions.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Simulation failed … backend running?" | Start the backend; check <http://localhost:8000/health>; confirm `NEXT_PUBLIC_API`. |
| `City data unavailable: Overpass API unreachable` | No internet, or the Overpass servers are busy. Retry in a minute; the code tries two mirrors. |
| `Too few restaurants found` | Increase `CITY_RADIUS_M` or check the coordinates in `CITY_CENTER`. |
| Blank grey map | Map tiles need internet access. |
| Port already in use | Use `--port 8001` and set `NEXT_PUBLIC_API=http://localhost:8001`. |
| Slow first simulation | One-time map download; run `python prefetch.py` beforehand. |
| Slow simulations with 40 drivers / 250 orders | Reduce orders or drivers; routing is computed in pure Python. |

## Data and attribution

Road network and restaurant data © OpenStreetMap contributors, available under the Open Database Licence (ODbL).
Map tiles are served by the OpenStreetMap Foundation under its tile usage policy, which is suited to demos; use your own
tile provider for production traffic.
