"""REST API. Run:  uvicorn main:app --reload --port 8000"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from city import City, LAT, LNG
from ml import get_predictor, READY_FRACTION
from sim import Params, make_world, plan_routes, simulate, kpis

app = FastAPI(title="Predictive Dispatch Simulator", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_city = None


def get_city():
    """Load (and on first ever run, download) the street network once per process."""
    global _city
    if _city is None:
        _city = City()
    return _city


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def model_info():
    ml = get_predictor()
    return {"trained": ml is not None, "info": ml.info if ml else None}


@app.post("/simulate")
def run(p: Params):
    try:
        city = get_city()
    except Exception as e:
        raise HTTPException(503, f"City data unavailable: {e}")
    ml = get_predictor()
    sigma = float(ml.sigma * READY_FRACTION) if ml else 90.0
    rest, orders, drivers = make_world(city, p, ml)
    routes = plan_routes(city, rest)
    algos, horizon = {}, 0.0
    for name in ("baseline", "predictive"):
        segs, res = simulate(city, rest, orders, drivers, routes, p.traffic, name == "predictive", sigma)
        horizon = max(horizon, max((v[2] for v in res.values()), default=0.0))
        algos[name] = {
            "drivers": [{"start": city.ll(drivers[d]), "segs": segs[d]} for d in range(len(drivers))],
            "res": [[round(float(v)) for v in res[i]] if i in res else None for i in range(len(orders))],
            "kpi": kpis(orders, res, len(drivers)),
        }
    return {
        "center": [LAT, LNG], "ml": ml.info if ml else None, "horizon": int(horizon) + 60, "algos": algos,
        "restaurants": [{"name": r["name"], "lat": r["lat"], "lng": r["lng"], "hot": r["hot"]} for r in rest],
        "orders": [{"r": o["r"], "t": round(float(o["t"])), "ready": round(float(o["ready"])), "pred": round(float(o["pred"])),
                    "cust": city.ll(o["cust"])} for o in orders],
    }


@app.post("/evidence")
def evidence(p: Params, runs: int = 10):
    """Run the same settings on several random seeds (different orders, restaurants, couriers) and report every result,
    including runs where predictive dispatch does not win."""
    try:
        city = get_city()
    except Exception as e:
        raise HTTPException(503, f"City data unavailable: {e}")
    gain = lambda b, q: float(100.0 * (1.0 - q / b)) if b else 0.0     # positive = predictive better (lower is better)
    ml = get_predictor()
    rows = []
    for s in range(max(2, min(runs, 20))):
        q = p.model_copy(update={"seed": p.seed + s})
        sigma = float(ml.sigma * READY_FRACTION) if ml else 90.0
        rest, orders, drivers = make_world(city, q, ml)
        routes = plan_routes(city, rest)
        k = {}
        for name in ("baseline", "predictive"):
            _, res = simulate(city, rest, orders, drivers, routes, q.traffic, name == "predictive", sigma, paths=False)
            k[name] = kpis(orders, res, len(drivers))
        b, v = k["baseline"], k["predictive"]
        rows.append({
            "seed": int(q.seed),
            "delivery": round(gain(b["avg_delivery"], v["avg_delivery"]), 1),
            "idle": round(gain(b["avg_driver_idle"], v["avg_driver_idle"]), 1),
            "food_cold": round(gain(b["avg_food_cold"], v["avg_food_cold"]), 1),
            "throughput": round(float(100.0 * (v["throughput"] / b["throughput"] - 1.0)) if b["throughput"] else 0.0, 1),
        })
    mean = lambda key: round(float(sum(r[key] for r in rows) / len(rows)), 1)
    return {
        "runs": rows,
        "wins": int(sum(1 for r in rows if r["delivery"] > 0)),
        "mean": {k: mean(k) for k in ("delivery", "idle", "food_cold", "throughput")},
        "min": float(min(r["delivery"] for r in rows)),
        "max": float(max(r["delivery"] for r in rows)),
    }
