"""XGBoost prior over test roles."""
import json
from pathlib import Path

import numpy as np

from flint.features import NAMES


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def make_model(kind, seed=0):
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.06, subsample=0.8,
            colsample_bytree=0.7, min_child_weight=4, reg_lambda=3.0,
            objective="multi:softprob", tree_method="hist", n_jobs=2, random_state=seed)
    if kind == "forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(300, min_samples_leaf=4, n_jobs=2, random_state=seed)
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    raise ValueError(f"Unknown model: {kind}")


class RolePrior:
    """Role probabilities per candidate, temperature- and bias-scaled.

    The scaling is fitted on held-out suites.
    """

    def __init__(self, kind="xgboost", seed=0):
        self.kind, self.seed = kind, seed
        self.scale, self.bias = 1.0, np.zeros(3)

    def fit(self, x, y, groups):
        from sklearn.model_selection import GroupKFold
        held = np.zeros((len(y), 3))
        for train, test in GroupKFold(4).split(x, y, groups):
            held[test] = make_model(self.kind, self.seed).fit(x[train], y[train]).predict_proba(x[test])
        self._calibrate(np.log(np.clip(held, 1e-6, 1)), y)
        self.model = make_model(self.kind, self.seed).fit(x, y)
        return self

    def _calibrate(self, logits, y):
        from scipy.optimize import minimize

        def loss(theta):
            p = _softmax(logits * np.exp(theta[0]) + np.array([0, theta[1], theta[2]]))
            return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()

        best = minimize(loss, np.zeros(3), method="Nelder-Mead").x
        self.scale, self.bias = float(np.exp(best[0])), np.array([0, best[1], best[2]])

    def predict(self, x):
        raw = np.log(np.clip(self.model.predict_proba(x), 1e-6, 1))
        return _softmax(raw * self.scale + self.bias)

    def save(self, folder, trained_on=None):
        if self.kind != "xgboost":
            raise ValueError("Only the xgboost prior is saved")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.get_booster().save_model(folder / "roles.json")
        (folder / "calibration.json").write_text(json.dumps(
            {"scale": self.scale, "bias": list(self.bias), "features": list(NAMES),
             "trained_on": trained_on or {}}, indent=2) + "\n")

    @classmethod
    def load(cls, folder):
        from xgboost import XGBClassifier
        folder, prior = Path(folder), cls()
        meta = json.loads((folder / "calibration.json").read_text())
        if meta["features"] != list(NAMES):
            raise ValueError("Saved prior was trained on different features; retrain it")
        prior.model = XGBClassifier()
        prior.model.load_model(folder / "roles.json")
        prior.scale, prior.bias = meta["scale"], np.array(meta["bias"])
        return prior


def flat_prior(n, polluter=0.04, cleaner=0.04):
    return np.tile([1 - polluter - cleaner, polluter, cleaner], (n, 1))
