# Predictive Fleet Dispatch Simulator — Technical Documentation

**Project:** Predictive Fleet Dispatch & Routing Optimization  
**Version:** 2.0  
**Target Geography (Default):** Mansoura, Egypt (`31.0409, 31.3785`, 2.5 km radius)  
**Stack:** Python 3.12 · FastAPI · SciPy · XGBoost · OpenStreetMap (Overpass) · Next.js 14 · React 18 · Leaflet

---

## 1. System Overview

The **Predictive Fleet Dispatch Simulator** is a full-stack dispatch optimization engine and interactive demonstrator that benchmarks two courier-assignment policies on a real city street network and real restaurant locations:

1. **Nearest-Driver Baseline (FIFO):** Immediately dispatches the nearest idle courier whenever an order arrives, without visibility into kitchen readiness or global fleet positioning.
2. **Predictive Dispatch Engine:** Combines live machine-learning prep-time/friction forecasting (`XGBoost`) with rolling-horizon global minimum-cost bipartite matching (`scipy.optimize.linear_sum_assignment`), slack-adaptive just-in-time (JIT) gating, 3-minute shadow bidding, and tail-latency aging.

Both policies execute against the **exact same world**—identical order timestamps, restaurants, customer drop-off nodes, kitchen ready times, courier starting positions, acceptance delays, handover durations, and per-leg travel noise—ensuring an apples-to-apples, reproducible comparison driven solely by dispatch logic.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline ML Training Pipeline (ml/)"]
        CSV["historical_data.csv\n(DoorDash ETA Dataset)"] --> Train["ml/train.py\n38 Causal Features + XGBoost"]
        Train --> PKL["backend/model/friction_model.pkl"]
        Train --> BANK["backend/model/order_bank.npz"]
        Train --> MET["backend/model/metrics.json"]
    end

    subgraph Backend["FastAPI Dispatch Backend (backend/)"]
        OSM["OpenStreetMap\nOverpass API"] -->|One-time cache| CACHE["data/city_cache.json"]
        CACHE --> CITY["city.py\nRoad Graph + Dijkstra"]
        PKL --> ML["ml.py\nLive Predictor"]
        BANK --> ML
        MET --> ML
        CITY --> SIM["sim.py\nWorld + Matching Optimizer"]
        ML --> SIM
        SIM --> API["main.py\nREST API (/simulate, /evidence, /model, /health)"]
    end

    subgraph Frontend["Next.js Interactive UI (frontend/)"]
        API <-->|JSON over HTTP| UI["app/page.js\nControls, KPIs, SVG Charts, 10-Run Robustness"]
        UI --> MAP["app/Map.js\nLeaflet Map + Smooth Polyline Playback (1x–500x)"]
    end
```

### Runtime Execution Flow

1. **Startup / Lazy Initialization:** On the first simulation request (or via `prefetch.py`), `City()` loads the cached road graph from `backend/data/city_cache.json` and builds forward (`adj`) and reverse (`radj`) adjacency lists for the strongly connected core. `get_predictor()` loads `friction_model.pkl`, `order_bank.npz`, and `metrics.json` once per process.
2. **Scenario Generation (`make_world`):** Samples restaurants and courier starting positions using the scenario `seed`, generates a 1-hour dinner-peak demand profile, draws held-out real DoorDash orders (sampling the top 10% most congested orders for overloaded kitchens), and runs live `model.predict()` inference to produce each order's predicted ready time.
3. **Street-Graph Routing (`plan_routes`):** Runs reverse and forward Dijkstra searches from each sampled restaurant node to compute exact street-level travel times and shortest-path predecessor trees to and from every reachable node in the city.
4. **Paired Policy Simulation (`simulate`):** Steps through simulated time in 10-second ticks (up to an 8-hour drain horizon) for both `baseline` and `predictive`, recording courier polyline segments, pickup/delivery timestamps, and aggregate KPIs.
5. **Client Playback:** The Next.js frontend receives compact polyline segments `[t0, t1, state, coords]` and interpolates courier motion smoothly at any playback speed from `1×` real time up to `500×`.

---

## 3. Repository Structure

| Path | Role | Key Responsibilities |
|---|---|---|
| `backend/main.py` | REST API layer | FastAPI app, CORS middleware, `/health`, `/model`, `/simulate`, `/evidence` endpoints |
| `backend/sim.py` | Dispatch engine & simulator | `Params` validation, `make_world`, `plan_routes`, baseline & predictive `simulate`, `kpis` |
| `backend/ml.py` | ML inference wrapper | Loads `friction_model.pkl`, `order_bank.npz`, `metrics.json`; exposes `Predictor.predict()` |
| `backend/city.py` | Geospatial routing layer | Overpass API downloader, strongly connected core extraction, Dijkstra shortest paths |
| `backend/prefetch.py` | Data bootstrap script | Pre-downloads and caches `backend/data/city_cache.json` |
| `backend/requirements.txt` | Python dependencies | `fastapi`, `uvicorn`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost` |
| `backend/data/city_cache.json` | Cached OSM network | `14,873` mutually reachable road nodes, `32,891` directed edges, `44` real restaurants |
| `backend/model/friction_model.pkl` | Trained ML artifact | Pickled `XGBRegressor` + feature schema (`4.61 MB`) |
| `backend/model/order_bank.npz` | Held-out order bank | `20,000` unseen test-split orders (`X`, `y`) for realistic live inference (`1.24 MB`) |
| `backend/model/metrics.json` | Evaluation report | Honest out-of-time MAE, RMSE, R², train/test counts |
| `ml/train.py` | Offline training script | Data cleaning, 38-feature engineering, chronological split, XGBoost training, `.pkl` export |
| `ml/historical_data.csv` | Raw training dataset | DoorDash ETA dataset (`197,428` raw rows; `196,745` valid after cleaning) |
| `frontend/app/page.js` | Main application UI | Scenario presets, sliders, KPI tables, green/red SVG charts, 10-scenario evidence runner |
| `frontend/app/Map.js` | Map visualization | Leaflet + OSM tiles, live courier markers & route polylines, restaurant cooking counters |
| `frontend/app/globals.css` | Stylesheet | 3-column responsive grid layout, KPI winner highlights, kitchen marker badges |
| `frontend/app/layout.js` | Root layout | Next.js document wrapper & page metadata |

---

## 4. Module-by-Module Technical Specification

### 4.1 Geospatial Routing (`backend/city.py`)

- **Data Source:** Queries the OpenStreetMap Overpass API (with automatic mirror fallback across `overpass-api.de` and `overpass.kumi.systems`) for drivable highways and `amenity=restaurant|fast_food` POIs within `CITY_RADIUS_M` (default `2500 m`) of `CITY_CENTER` (default `31.0409,31.3785`).
- **One-Way & Road-Class Speeds:** Respects `oneway=yes|true|1|-1` and `junction=roundabout`. Edge travel times are derived from Euclidean metre approximations divided by free-flow speeds by OSM road class:

| Road Class | Free-Flow Speed |
|---|---|
| `motorway` | 60 km/h |
| `trunk` | 50 km/h |
| `primary` | 40 km/h |
| `secondary` | 35 km/h |
| `tertiary` | 30 km/h |
| `unclassified` / `residential` | 25 km/h |
| `living_street` | 12 km/h |

- **Graph Integrity:** Computes the intersection of forward-reachable and reverse-reachable BFS sets from the central hub node so every customer, courier, and restaurant is guaranteed mutually reachable by car. Only restaurants within `120 m` of a drivable core node are retained (`44` restaurants in Mansoura).
- **Routing:** `dijkstra(graph, src)` computes shortest travel times and predecessor maps in pure Python using `heapq`; `path(prev, node, src)` reconstructs street-by-street coordinate polylines on demand.

### 4.2 Machine Learning Pipeline (`ml/train.py` & `backend/ml.py`)

#### Problem Formulation
- **Target Variable:** `friction_s = max(actual_delivery_time - created_at - estimated_store_to_consumer_driving_duration, 60)` — capturing all non-driving delay (kitchen prep, backlog queuing, courier wait, parking, and handover).
- **Plausibility Filter:** Retains deliveries between `300 s` (5 min) and `10,800 s` (3 h) with positive driving estimates (`196,745` rows). Negative dasher/order counts are treated as `NaN` and handled natively by gradient-boosted trees.
- **Temporal Validation:** Strict chronological **70% / 15% / 15%** split (`137,721` train / validation / `28,000` test) with a **3-hour embargo gap** between splits so no future information leaks into training or validation.

#### Feature Set (38 Features)

| Feature Group | Features |
|---|---|
| **Cyclic & Calendar Time (6)** | `hour`, `time_of_day`, `dow`, `is_weekend`, `hour_sin`, `hour_cos` |
| **Order Basket & Pricing (8)** | `total_items`, `subtotal`, `num_distinct_items`, `min_item_price`, `max_item_price`, `avg_item_price`, `price_range`, `items_per_distinct` |
| **Live Fleet Supply & Demand (8)** | `total_onshift_dashers`, `total_busy_dashers`, `total_outstanding_orders`, `free_dashers`, `orders_per_free`, `supply_gap`, `orders_per_dasher`, `busy_ratio` |
| **Platform Estimates & Metadata (5)** | `estimated_order_place_duration`, `estimated_store_to_consumer_driving_duration`, `est_total_base`, `order_protocol`, `market_id` |
| **Train-Only Smoothed Target Encodings (4)** | `store_primary_category_te`, `order_protocol_te`, `market_id_te` (Bayesian smoothing `m=30`); `store_id_te` (5-fold out-of-fold on train, `m=20`) |
| **Strictly Causal Rolling History (7)** | `store_recent_friction` (last 25 completed), `market_recent_friction` (last 100 completed), `cat_recent_friction` (last 50 completed), `store_cnt_past`, `store_prev_gap_s`, `store_prev2_gap_s`, `market_prev_gap_s` |

> **Zero-Leakage Guarantee:** `causal_completed_mean()` sorts each entity's historical orders by `actual_delivery_time` and uses `np.searchsorted(td_s, tc, side="right")` so rolling averages include **only** orders already delivered before the current order's `created_at`.

#### Model & Held-Out Performance (`backend/model/metrics.json`)
- **Algorithm:** `XGBRegressor` (`n_estimators=2500`, `learning_rate=0.025`, `max_depth=7`, `min_child_weight=25`, `subsample=0.8`, `colsample_bytree=0.75`, `reg_lambda=8`, `reg_alpha=1.0`, `tree_method="hist"`, `early_stopping_rounds=100`, `eval_metric="mae"`), with `HistGradientBoostingRegressor` fallback if `xgboost` is unavailable.
- **Serialization:** Exported with Python's `pickle` (`HIGHEST_PROTOCOL`) to `backend/model/friction_model.pkl`.

| Metric | Constant Median Baseline | Trained XGBoost Model | Improvement |
|---|---|---|---|
| **Test MAE** | `13.60 min` | **`10.57 min`** | **-22.3%** |
| **Test RMSE** | — | **`14.75 min`** | — |
| **Test R²** | `0.000` | **`0.354`** | **+0.354** |
| **Held-out Residual σ** | — | **`884.3 s`** (`530.6 s` ready-time σ) | — |

#### Live Simulation Coupling (`backend/ml.py`)
- Samples from `order_bank.npz` (`20,000` unseen test-split orders). Overloaded kitchens draw from the top 10% (`>= 90th` percentile of `orders_per_dasher`); normal kitchens draw from the remaining 90%.
- Ready time mapping applies `READY_FRACTION` (default `0.6`, configurable via environment variable) identically to both truth and prediction:
  - `ready = t + READY_FRACTION * max(true_friction, 120)`
  - `pred  = t + READY_FRACTION * max(predicted_friction, 120)`

### 4.3 Dispatch Optimization Engine (`backend/sim.py`)

#### World & Real-World Friction Parameters
Every order experiences identical stochastic friction under both policies:
- **Order arrival profile:** Triangular dinner-peak distribution across `[0, 3600 s]` (mode at `2000 s`); rush orders concentrated in `[600, 2100 s]`.
- **Courier acceptance delay:** `Uniform(10, 60 s)` (predictive policy plans using mean `35 s`).
- **Leg travel noise:** Independent log-normal multipliers (`σ = 0.15`) on both pickup and drop-off legs, scaled by the scenario `traffic` multiplier.
- **Parking & handovers:** `Uniform(60, 240 s)` at the restaurant and `Uniform(60, 180 s)` at the customer.

#### Predictive Dispatch Algorithm
At every 10-second dispatch tick `t`:

1. **Candidate Pool & Shadow Bidding:**
   - If at least one courier is currently idle (`free_at[d] <= t`), build candidate set `cands = {d : free_at[d] <= t + LOOKAHEAD}` where `LOOKAHEAD = 180 s`.
   - Soon-free couriers (`t < free_at[d] <= t + 180 s`) act as **shadow bidders**: they compete in the assignment matrix so a distant idle courier is prevented from stealing an order from a courier finishing right next to that restaurant within 3 minutes, without prematurely committing the busy courier.
2. **Slack-Adaptive Just-in-Time (JIT) Gate:**
   - When the fleet is busy (`|pending| > |idle_now|`), a tight JIT buffer `busy_jit_buf = clamp(0.15 * sigma, 60, 180)` prevents idle couriers from waiting at slow kitchens while ready orders exist.
   - When the fleet has spare idle capacity (`|pending| <= |idle_now|`), a relaxed buffer `slack_jit_buf = clamp(0.45 * sigma, 120, 270)` protects against ML overestimation tail latency.
   - Only `(driver d, order i)` pairs where `pred_idle = max(0, pred_i - arr_{d,i}) <= jit_buf` are eligible.
3. **Global Minimum-Cost Bipartite Matching:**
   For every eligible pair `(d, i)`:
   $$\text{cost}(d, i) = \text{wait\_free}_d + W_{\text{drive}} \cdot \text{drive}_{d,i} + W_{\text{idle}} \cdot \text{pred\_idle}_{d,i} + W_{\text{drop}} \cdot \text{drop}_i - \text{age\_bonus}_i$$
   with:
   - `W_DRIVE = 2.2` (minimizes deadhead travel time)
   - `W_IDLE = 1.8` (minimizes predicted courier restaurant wait)
   - `W_DROP = 0.2` (mild shortest-job tie-breaker to clear backlogs faster)
   - Two-stage aging credit: `age = max(0, t - pred_i)`, `age_bonus = 0.25 * min(age, 2400) + 0.55 * max(0, age - 2400)` to prevent starvation and reduce P90 delivery times.
   - Matrix is padded with `n_d` dummy unmatched columns (`UNMATCHED = 1e6`, ineligible edges `BIG = 1e9`) and solved to global optimality via `scipy.optimize.linear_sum_assignment`.
4. **Execution:** Only assignments belonging to currently idle couriers (`free_at[d] <= t`) are dispatched; shadow assignments are re-evaluated on subsequent ticks with fresh state.

#### KPI Definitions (`kpis()`)

| KPI Key | Display Label | Formula | Direction |
|---|---|---|---|
| `avg_delivery` | Average delivery time (min) | Mean of `(delivered - created) / 60` | Lower is better |
| `p90_delivery` | 90th-percentile delivery time (min) | 90th percentile of `(delivered - created) / 60` | Lower is better |
| `avg_driver_idle` | Driver idle wait per order (min) | Mean of `max(ready - arrive, 0) / 60` | Lower is better |
| `avg_food_cold` | Food waiting for driver per order (min) | Mean of `max(arrive - ready, 0) / 60` | Lower is better |
| `on_time` | Delivered within 45 min (%) | `%` of orders with `delivery <= 2700 s` | Higher is better |
| `throughput` | Orders per driver-hour | `n_delivered / (n_drivers * makespan_hours)` | Higher is better |

---

## 5. REST API Reference (`backend/main.py`)

Base URL (default): `http://localhost:8000` (OpenAPI docs available at `/docs`). CORS is enabled for all origins/methods/headers.

### `GET /health`
Liveness check.
```json
{ "status": "ok" }
```

### `GET /model`
Returns ML model load status and held-out evaluation metrics.
```json
{
  "trained": true,
  "info": {
    "model": "XGBoost",
    "trained_on": "DoorDash ETA dataset",
    "target": "friction = delivery time - driving estimate",
    "n_train": 137721,
    "n_test": 28000,
    "test_mae_min": 10.57,
    "baseline_mae_min": 13.6,
    "test_rmse_min": 14.75,
    "test_r2": 0.354
  }
}
```

### `POST /simulate`
Runs both dispatch policies on the identical scenario and returns full animation timelines and KPIs.

**Request Body (`Params`):**
| Field | Type | Default | Constraints | Description |
|---|---|---|---|---|
| `drivers` | `int` | `10` | `1–40` | Fleet size |
| `restaurants` | `int` | `8` | `3–20` | Active restaurants sampled from OSM |
| `orders` | `int` | `100` | `5–250` | Orders created over the simulated hour |
| `hot` | `int` | `0` | `0–3` | Overloaded kitchens receiving congestion rush |
| `traffic` | `float` | `1.3` | `1.0–2.5` | Global travel-time multiplier |
| `seed` | `int` | `1` | any int | RNG seed for deterministic reproducibility |

**Response Body:**
```json
{
  "center": [31.0409, 31.3785],
  "ml": { "...": "metrics.json payload or null" },
  "horizon": 10860,
  "restaurants": [{ "name": "...", "lat": 31.04, "lng": 31.37, "hot": true }],
  "orders": [{ "r": 0, "t": 120, "ready": 1420, "pred": 1385, "cust": [31.04, 31.38] }],
  "algos": {
    "baseline": {
      "drivers": [{ "start": [31.04, 31.37], "segs": [[t0, t1, state, [[lat, lng], ...]]] }],
      "res": [[arrive_s, pick_s, end_s, driver_idx]],
      "kpi": { "avg_delivery": 126.2, "p90_delivery": 197.6, "avg_driver_idle": 2.2, "avg_food_cold": 86.1, "on_time": 8.0, "throughput": 2.3 }
    },
    "predictive": { "...": "same schema" }
  }
}
```
Segment states: `0` = idle, `1` = driving to restaurant, `2` = waiting/handover at restaurant, `3` = delivering to customer.

### `POST /evidence?runs=10`
Executes paired baseline vs. predictive simulations across `runs` consecutive seeds (`2 <= runs <= 20`, default `10`) with polyline reconstruction disabled (`paths=False`) for speed.

**Response Body:**
```json
{
  "runs": [
    { "seed": 1, "delivery": 11.5, "idle": 59.1, "food_cold": 16.8, "throughput": 0.0 }
  ],
  "wins": 10,
  "mean": { "delivery": 12.6, "idle": 63.9, "food_cold": 18.6, "throughput": 8.5 },
  "min": 4.9,
  "max": 19.4
}
```
Positive percentages indicate improvement over the baseline across every metric.

---

## 6. Frontend Architecture (`frontend/app/`)

- **Scenario Controls (`page.js`):** Four one-click presets (`Off-peak`, `Dinner rush`, `Kitchen overload`, `City congestion`) plus interactive sliders for Drivers (`1–30`), Restaurants (`3–15`), Orders/hour (`10–200`), Overloaded kitchens (`0–3`), and Traffic multiplier (`1.0–2.5×`). Request sequence guarding (`reqRef`) prevents out-of-order updates on rapid clicks.
- **Playback Engine (`page.js` & `Map.js`):** 40 ms timer loop (`25 fps`) supporting `1×, 2×, 5×, 10×, 25×, 50×, 100×, 250×, 500×` playback speeds, a timeline scrubber, and synchronized policy toggling (`Nearest-driver baseline` vs. `Predictive dispatch`).
- **Map Layer (`Map.js`):** Renders OpenStreetMap tiles with color-coded courier markers (`#16a34a` idle, `#2563eb` to restaurant, `#dc2626` at restaurant, `#7c3aed` delivering), active street route polylines, and live restaurant badges displaying active cooking counts (amber normal, red overloaded).
- **Analytics & Robustness Panel (`page.js`):** Displays the trained model summary, percentage-delta headline, 6-metric comparison table with winning-cell highlights, three synchronized SVG cumulative over-time charts (**green** `#16a34a` for Predictive vs. **red** `#dc2626` for Baseline), live counters at the current timestamp, and the 10-scenario robustness table.

---

## 7. Configuration, Setup & Operations

### Environment Variables

| Variable | Component | Default | Description |
|---|---|---|---|
| `CITY_CENTER` | Backend | `31.0409,31.3785` | Latitude,longitude center of simulated city |
| `CITY_RADIUS_M` | Backend | `2500` | Road network download radius in metres |
| `READY_FRACTION` | Backend | `0.6` | Share of DoorDash friction mapped to kitchen readiness |
| `NEXT_PUBLIC_API` | Frontend | `http://localhost:8000` | Backend REST API base URL |

### Local Setup & Execution

```bash
# 1. Backend setup
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python prefetch.py                           # One-time OSM road graph cache

# 2. (Optional) Retrain ML model from DoorDash CSV
cd ..
python ml/train.py ml/historical_data.csv    # Exports backend/model/friction_model.pkl

# 3. Start backend API
cd backend
uvicorn main:app --reload --port 8000

# 4. Start frontend UI (second terminal)
cd frontend
npm install
npm run dev                                  # http://localhost:3000
```

### Runtime Performance Benchmarks

Measured on local hardware against the full Mansoura road graph (`14,873` nodes, `32,891` edges) with live XGBoost inference:

| Operation | Average Runtime |
|---|---|
| Full paired simulation (`baseline` + `predictive`, 50–100 orders) | **296–364 ms** |
| 10-scenario paired evidence suite (`POST /evidence?runs=10`, 20 total sims) | **3.20–3.66 s** |
| Offline XGBoost training (`196,745` DoorDash rows, 38 features) | **~16 s** |
| Next.js production build (`npm run build`) | **~14 s** |
