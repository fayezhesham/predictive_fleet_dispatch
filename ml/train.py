"""Train the friction model on the DoorDash ETA dataset and export it for the live app.

Usage (inside the backend virtual environment, from the project root):
    python ml/train.py path/to/historical_data.csv

Target: friction = delivery time - driving estimate (everything that is not driving: kitchen, waiting, handover).
Features: order attributes, basket pricing, live supply/demand ratios, cyclic time, train-only smoothed target
encodings, and strictly causal rolling friction computed only from orders already delivered before `created_at`.
Split: chronological 70/15/15 with a 3 h gap, so evaluation never uses the future.
Outputs (backend/model/): friction_model.pkl, order_bank.npz (held-out orders), metrics.json
"""
import json, os, pickle, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend", "model")
MIN_S, MAX_S, SEED = 300, 3 * 3600, 42
DRIVE, PLACE = "estimated_store_to_consumer_driving_duration", "estimated_order_place_duration"
FEATURES = [
    "hour", "time_of_day", "dow", "is_weekend", "hour_sin", "hour_cos",
    "total_items", "subtotal", "num_distinct_items", "min_item_price", "max_item_price",
    "avg_item_price", "price_range", "items_per_distinct",
    "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
    "free_dashers", "orders_per_free", "supply_gap",
    PLACE, DRIVE, "est_total_base", "orders_per_dasher", "busy_ratio",
    "order_protocol", "market_id",
    "store_primary_category_te", "order_protocol_te", "market_id_te", "store_id_te",
    "store_recent_friction", "market_recent_friction", "cat_recent_friction",
    "store_cnt_past", "store_prev_gap_s", "store_prev2_gap_s", "market_prev_gap_s",
]


def causal_completed_mean(df, group_col, window_orders=25, min_periods=3):
    """Rolling mean of friction_s using ONLY orders already delivered before each order's created_at."""
    out = np.full(len(df), np.nan)
    t_create = df["created_at"].astype("int64").to_numpy()
    t_deliv = df["delivered"].astype("int64").to_numpy()
    y = df["friction_s"].to_numpy()
    for _, idx in df.groupby(group_col, sort=False).indices.items():
        if len(idx) < min_periods + 1:
            continue
        tc, td, yy = t_create[idx], t_deliv[idx], y[idx]
        order_d = np.argsort(td)
        td_s, yy_s = td[order_d], yy[order_d]
        csum = np.concatenate([[0.0], np.cumsum(yy_s)])
        k = np.searchsorted(td_s, tc, side="right")
        valid = k >= min_periods
        k_v = k[valid]
        start = np.maximum(0, k_v - window_orders)
        out[idx[valid]] = (csum[k_v] - csum[start]) / (k_v - start)
    return out


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "historical_data.csv")
    df = pd.read_csv(csv_path)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["delivered"] = pd.to_datetime(df["actual_delivery_time"], errors="coerce")
    df["duration_s"] = (df["delivered"] - df["created_at"]).dt.total_seconds()
    df = df[df.duration_s.between(MIN_S, MAX_S)].copy()                     # fixed plausibility rule
    for c in ["total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders"]:
        df.loc[df[c] < 0, c] = np.nan
    df.loc[df[DRIVE] <= 0, DRIVE] = np.nan
    df = df.dropna(subset=[DRIVE]).sort_values("created_at").reset_index(drop=True)
    df["friction_s"] = (df.duration_s - df[DRIVE]).clip(lower=60)

    # Temporal, basket, and supply/demand features
    df["hour"] = df.created_at.dt.hour
    df["time_of_day"] = df["hour"] + df.created_at.dt.minute / 60.0
    df["dow"] = df.created_at.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(float)
    df["hour_sin"] = np.sin(2 * np.pi * df["time_of_day"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["time_of_day"] / 24.0)

    on = df.total_onshift_dashers.clip(lower=1)
    df["busy_ratio"] = df.total_busy_dashers / on
    df["orders_per_dasher"] = df.total_outstanding_orders / on
    df["free_dashers"] = df.total_onshift_dashers - df.total_busy_dashers
    df["orders_per_free"] = df.total_outstanding_orders / df["free_dashers"].clip(lower=1)
    df["supply_gap"] = df.total_outstanding_orders - df.total_onshift_dashers

    df["avg_item_price"] = df.subtotal / df.total_items.clip(lower=1)
    df["price_range"] = df.max_item_price - df.min_item_price
    df["items_per_distinct"] = df.total_items / df.num_distinct_items.clip(lower=1)
    df["est_total_base"] = df[PLACE].fillna(0) + df[DRIVE]

    # Strictly causal completed-order rolling friction & arrival-rate features
    df["store_recent_friction"] = causal_completed_mean(df, "store_id", window_orders=25, min_periods=3)
    df["market_recent_friction"] = causal_completed_mean(df, "market_id", window_orders=100, min_periods=5)
    df["cat_recent_friction"] = causal_completed_mean(df, "store_primary_category", window_orders=50, min_periods=5)
    df["store_cnt_past"] = df.groupby("store_id").cumcount()
    df["store_prev_gap_s"] = df.groupby("store_id")["created_at"].diff().dt.total_seconds().clip(upper=7200)
    df["store_prev2_gap_s"] = df.groupby("store_id")["created_at"].diff(2).dt.total_seconds().clip(upper=14400)
    df["market_prev_gap_s"] = df.groupby("market_id")["created_at"].diff().dt.total_seconds().clip(upper=3600)

    gap = pd.Timedelta(seconds=MAX_S)
    t1, t2 = df.created_at.quantile([0.70, 0.85])
    tr = df[df.created_at <= t1].copy()
    va = df[(df.created_at > t1 + gap) & (df.created_at <= t2)].copy()
    te = df[df.created_at > t2 + gap].copy()

    # Smoothed target encodings fitted strictly on training split (OOF for store_id on train to avoid overfitting)
    global_mean = float(tr["friction_s"].mean())
    for col, smooth_m in [("store_primary_category", 30), ("order_protocol", 30), ("market_id", 30)]:
        st = tr.groupby(col)["friction_s"].agg(["count", "mean"])
        sm = (st["count"] * st["mean"] + smooth_m * global_mean) / (st["count"] + smooth_m)
        for split in (tr, va, te):
            split[f"{col}_te"] = split[col].map(sm).fillna(global_mean)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_store_te = np.full(len(tr), global_mean)
    for ti, vi in kf.split(tr):
        st = tr.iloc[ti].groupby("store_id")["friction_s"].agg(["count", "mean"])
        sm = (st["count"] * st["mean"] + 20 * global_mean) / (st["count"] + 20)
        tr_store_te[vi] = tr.iloc[vi]["store_id"].map(sm).fillna(global_mean)
    tr["store_id_te"] = tr_store_te
    st_full = tr.groupby("store_id")["friction_s"].agg(["count", "mean"])
    sm_full = (st_full["count"] * st_full["mean"] + 20 * global_mean) / (st_full["count"] + 20)
    va["store_id_te"] = va["store_id"].map(sm_full).fillna(global_mean)
    te["store_id_te"] = te["store_id"].map(sm_full).fillna(global_mean)

    arr = lambda d: d[FEATURES].to_numpy(float)                              # NaNs are handled natively by the model

    if XGBRegressor:
        name = "XGBoost"
        model = XGBRegressor(
            n_estimators=2500, learning_rate=0.025, max_depth=7, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=8, reg_alpha=1.0,
            tree_method="hist", n_jobs=-1, random_state=SEED,
            early_stopping_rounds=100, eval_metric="mae",
        )
        model.fit(arr(tr), tr.friction_s, eval_set=[(arr(va), va.friction_s)], verbose=False)
    else:
        name = "HistGradientBoosting"
        model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.04, max_depth=8, random_state=SEED).fit(arr(tr), tr.friction_s)

    yte, pred = te.friction_s.to_numpy(), model.predict(arr(te))
    const = np.full(len(yte), tr.friction_s.median())
    mae = lambda p: round(float(np.abs(p - yte).mean() / 60), 2)
    metrics = {
        "model": name,
        "trained_on": "DoorDash ETA dataset",
        "target": "friction = delivery time - driving estimate",
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "test_mae_min": mae(pred),
        "baseline_mae_min": mae(const),
        "test_rmse_min": round(float(np.sqrt(((pred - yte) ** 2).mean()) / 60), 2),
        "test_r2": round(float(r2_score(yte, pred)), 3),
    }

    os.makedirs(OUT, exist_ok=True)
    pkl_path = os.path.join(OUT, "friction_model.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({"model": model, "features": FEATURES}, f, protocol=pickle.HIGHEST_PROTOCOL)
    bank = te.sample(min(len(te), 20000), random_state=SEED)                 # held-out orders the model never saw
    np.savez_compressed(os.path.join(OUT, "order_bank.npz"), X=arr(bank), y=bank.friction_s.to_numpy(float))
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print("Saved to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
