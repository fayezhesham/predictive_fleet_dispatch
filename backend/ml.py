"""Inference wrapper for the DoorDash-trained friction model (created by ml/train.py)."""
import json, os, pickle
import numpy as np

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_FILE = os.path.join(DIR, "friction_model.pkl")
# Assumption: the share of "friction" (everything except the final drive) that is kitchen readiness, as opposed to
# dispatch delay and the courier's own trip to the restaurant. Applied to truth and prediction alike.
READY_FRACTION = float(os.getenv("READY_FRACTION", "0.6"))
_cache = {}


class Predictor:
    def __init__(self):
        with open(MODEL_FILE, "rb") as f:
            bundle = pickle.load(f)
        bank = np.load(os.path.join(DIR, "order_bank.npz"))
        with open(os.path.join(DIR, "metrics.json")) as f:
            self.info = json.load(f)
        self.model, self.X, self.y = bundle["model"], bank["X"], bank["y"]
        load = self.X[:, bundle["features"].index("orders_per_dasher")]
        top = load >= np.nanquantile(load, 0.9)                          # most congested 10% of real orders
        self.top, self.rest = np.where(top)[0], np.where(~top)[0]
        self.sigma = float(np.std(self.y - self.model.predict(self.X)))  # real held-out error, seconds

    def predict(self, idx):
        """Live inference: predicted friction (seconds) for the chosen orders."""
        return [float(v) for v in self.model.predict(self.X[idx])]


def get_predictor():
    if "p" not in _cache:
        try:
            _cache["p"] = Predictor() if os.path.exists(MODEL_FILE) else None
        except Exception as e:
            print("ML model not loaded:", e)
            _cache["p"] = None
    return _cache["p"]
