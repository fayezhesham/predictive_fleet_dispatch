"""Order generation, kitchen model and the two dispatch policies.

Both policies see the identical world: same orders, kitchens, couriers and random draws. Only how and when couriers
are matched and dispatched differs. Real-world friction modelled (identical for both policies):
  * real DoorDash order friction and live ML predictions (overloaded kitchens draw from the most congested 10%)
  * courier acceptance delay, parking/handover at the restaurant and at the customer
  * traffic multiplier plus random trip-time noise on every leg
"""
import random
import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment
from city import dijkstra, path
from ml import READY_FRACTION

ACCEPT_MEAN = 35.0   # seconds a courier takes to accept a job; the predictive policy plans for it
LOOKAHEAD = 180.0    # shadow-bidding window (seconds): couriers finishing within 3 min reserve nearby orders
W_DRIVE = 2.2        # weight on deadhead driving time to the restaurant
W_IDLE = 1.8         # weight on predicted courier idle wait at the restaurant
W_DROP = 0.2         # small tie-breaker on delivery leg duration to clear backlog faster
W_AGE = 0.25         # aging priority credit for waiting ready orders (seconds since predicted ready)
AGE_THRESH = 2400.0  # after 40 min waiting, increase aging priority to protect tail (P90) delivery times
W_AGE2 = 0.55        # steeper aging slope beyond AGE_THRESH


class Params(BaseModel):
    drivers: int = Field(10, ge=1, le=40)
    restaurants: int = Field(8, ge=3, le=20)
    orders: int = Field(100, ge=5, le=250)        # orders created during the simulated hour
    hot: int = Field(0, ge=0, le=3)               # overloaded kitchens that receive a rush
    traffic: float = Field(1.3, ge=1.0, le=2.5)   # multiplier on free-flow travel times
    seed: int = 1


def make_world(city, p, ml=None):
    r = random.Random(p.seed)
    pool = r.sample(city.places, min(p.restaurants, len(city.places)))
    hot = min(p.hot, len(pool) - 1)
    rest = [{**pl, "hot": i < hot, "speed": 1.3 if i < hot else r.lognormvariate(0, 0.25),
             "stations": 2 if i < hot else r.choice([2, 3])} for i, pl in enumerate(pool)]
    orders = []
    for _ in range(p.orders):
        rush = hot > 0 and r.random() < 0.12 * hot                    # share of demand hitting overloaded kitchens
        orders.append({"r": r.randrange(hot) if rush else r.randrange(hot, len(rest)),
                       "t": r.uniform(600, 2100) if rush else r.triangular(0, 3600, 2000),   # dinner-peak shape
                       "cust": r.choice(city.nodes), "rush": rush})
    orders.sort(key=lambda o: o["t"])
    if ml:   # real DoorDash orders (unseen in training) supply each order's features and its true friction
        for o in orders:
            o["j"] = int(r.choice(ml.top if o["rush"] else ml.rest))
        pred = ml.predict([o["j"] for o in orders])                  # live model inference
    free = [[0.0] * k["stations"] for k in rest]                      # when each kitchen station is next free
    for n, o in enumerate(orders):
        k, st = rest[o["r"]], free[o["r"]]
        i = min(range(len(st)), key=st.__getitem__)
        o["ready0"] = max(o["t"], st[i]) + 420 * k["speed"] * r.lognormvariate(0, 0.3)   # backlog-driven ready time
        st[i] = o["ready0"]
        o["ready"] = o["ready0"] + (r.uniform(240, 720) if r.random() < 0.05 else 0.0)
        o["pred"] = max(o["t"] + 60.0, o["ready0"] + r.gauss(0, 90.0))
        o["n1"], o["n2"] = r.lognormvariate(0, 0.15), r.lognormvariate(0, 0.15)    # trip-time noise per leg
        o["accept"], o["h1"], o["h2"] = r.uniform(10, 60), r.uniform(60, 240), r.uniform(60, 180)
        if ml:   # trained mode: true readiness from real data, prediction from the model
            o["ready"] = o["ready0"] = float(o["t"] + READY_FRACTION * max(float(ml.y[o["j"]]), 120.0))
            o["pred"] = float(o["t"] + READY_FRACTION * max(float(pred[n]), 120.0))
    return rest, orders, [r.choice(city.nodes) for _ in range(p.drivers)]


def plan_routes(city, rest):
    """Per restaurant: (times TO it, paths TO it, times FROM it, paths FROM it) over the real street graph."""
    return [dijkstra(city.radj, k["node"]) + dijkstra(city.adj, k["node"]) for k in rest]


def _dispatch_order(city, rest, orders, routes, traffic, d, i, t, free_at, pos, segs, res, paths):
    o = orders[i]
    to_d, to_prev, from_d, from_prev = routes[o["r"]]
    rn = rest[o["r"]]["node"]
    go = to_d[pos[d]] * traffic                                       # expected drive time on real streets
    start = max(t, free_at[d]) + o["accept"]
    arrive = start + go * o["n1"]
    pick = max(arrive, o["ready"]) + o["h1"]                          # wait for food, then parking + handover
    drop = pick + from_d[o["cust"]] * traffic * o["n2"]
    end = drop + o["h2"]
    if paths:
        p1 = [city.ll(n) for n in path(to_prev, pos[d], rn)]
        p2 = [city.ll(n) for n in path(from_prev, o["cust"], rn)[::-1]]
        segs[d] += [[round(start), round(arrive), 1, p1], [round(arrive), round(pick), 2, [p1[-1]]],
                    [round(pick), round(drop), 3, p2], [round(drop), round(end), 3, [p2[-1]]]]
    res[i] = (float(arrive), float(pick), float(end), int(d))
    free_at[d], pos[d] = float(end), o["cust"]


def simulate(city, rest, orders, drivers, routes, traffic, predictive, sigma=0.0, paths=True):
    """baseline: nearest idle courier, dispatched immediately on order arrival (FIFO).
    predictive: rolling-horizon global bipartite matching with ML just-in-time ready-time gating.
    Uses only information a real dispatcher knows (predicted ready times, road ETAs, when busy couriers
    finish). Jointly matches available couriers to ready/soon-ready orders to minimize deadhead driving,
    courier idle wait, and food waiting time while aging older orders to protect P90 delivery times."""
    free_at, pos = [0.0] * len(drivers), list(drivers)
    segs, res, pending, nxt, t = [[] for _ in drivers], {}, [], 0, 0.0
    busy_jit_buf = min(max(0.15 * sigma, 60.0), 180.0)
    slack_jit_buf = min(max(0.45 * sigma, 120.0), 270.0)
    BIG, UNMATCHED = 1e9, 1e6

    while len(res) < len(orders) and t < 8 * 3600:
        while nxt < len(orders) and orders[nxt]["t"] <= t:
            pending.append(nxt)
            nxt += 1

        if pending:
            if predictive:
                idle_now = [d for d in range(len(drivers)) if free_at[d] <= t]
                if idle_now:
                    cands = [d for d in range(len(drivers)) if free_at[d] <= t + LOOKAHEAD]
                    jit_buf = slack_jit_buf if len(pending) <= len(idle_now) else busy_jit_buf
                    eligible = []
                    for i in pending:
                        o = orders[i]
                        to_d = routes[o["r"]][0]
                        min_pred_wait = min(
                            o["pred"] - (max(t, free_at[d]) + ACCEPT_MEAN + to_d[pos[d]] * traffic)
                            for d in cands
                        )
                        if min_pred_wait <= jit_buf:
                            eligible.append(i)

                    if eligible:
                        n_d, n_o = len(cands), len(eligible)
                        cost = np.full((n_d, n_o), BIG, dtype=float)
                        for di, d in enumerate(cands):
                            avail = max(t, free_at[d])
                            wait_free = avail - t
                            p_d = pos[d]
                            for oi, i in enumerate(eligible):
                                o = orders[i]
                                to_d, _, from_d, _ = routes[o["r"]]
                                drive = to_d[p_d] * traffic
                                drop_drive = from_d[o["cust"]] * traffic
                                arr = avail + ACCEPT_MEAN + drive
                                pred_idle = max(0.0, o["pred"] - arr)
                                if pred_idle > jit_buf:
                                    continue
                                age = max(0.0, t - o["pred"])
                                age_bonus = W_AGE * min(age, AGE_THRESH) + W_AGE2 * max(0.0, age - AGE_THRESH)
                                cost[di, oi] = (
                                    wait_free
                                    + W_DRIVE * drive
                                    + W_IDLE * pred_idle
                                    + W_DROP * drop_drive
                                    - age_bonus
                                )

                        # Pad with dummy columns so couriers are never forced into ineligible (too-early) pairs
                        matrix = np.hstack([cost, np.full((n_d, n_d), UNMATCHED, dtype=float)])
                        row_ind, col_ind = linear_sum_assignment(matrix)

                        assigned = []
                        for di, oi in zip(row_ind, col_ind):
                            if oi >= n_o or cost[di, oi] >= BIG / 2:
                                continue
                            d = cands[di]
                            if free_at[d] > t:
                                continue                              # shadow bidder: hold order for nearby courier
                            i = eligible[oi]
                            _dispatch_order(city, rest, orders, routes, traffic, d, i, t, free_at, pos, segs, res, paths)
                            assigned.append(i)
                        for i in assigned:
                            pending.remove(i)
            else:
                for i in list(pending):
                    idle = [d for d in range(len(drivers)) if free_at[d] <= t]
                    if not idle:
                        break
                    to_d = routes[orders[i]["r"]][0]
                    d = min(idle, key=lambda d: to_d[pos[d]])
                    _dispatch_order(city, rest, orders, routes, traffic, d, i, t, free_at, pos, segs, res, paths)
                    pending.remove(i)
        t += 10
    return segs, res


def kpis(orders, res, n_drivers):
    ids, n = list(res), max(len(res), 1)
    dl = sorted(float(res[i][2] - orders[i]["t"]) for i in ids)
    done = max((float(res[i][2]) for i in ids), default=1.0) / 3600.0
    k = {"avg_delivery": sum(dl) / n / 60.0,
         "p90_delivery": dl[int(0.9 * (len(dl) - 1))] / 60.0 if dl else 0.0,
         "avg_driver_idle": sum(max(float(orders[i]["ready"] - res[i][0]), 0.0) for i in ids) / n / 60.0,
         "avg_food_cold": sum(max(float(res[i][0] - orders[i]["ready"]), 0.0) for i in ids) / n / 60.0,
         "on_time": 100.0 * sum(x <= 45 * 60 for x in dl) / n,
         "throughput": len(ids) / (n_drivers * done)}
    return {key: round(float(v), 1) for key, v in k.items()}
