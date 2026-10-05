"""Non-LLM forecasting baselines.

All forecasters share one interface: ``fit(train_windows)`` and
``predict(windows) -> array (n_windows, horizon)`` in mg/dL.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _x(windows: pd.DataFrame) -> np.ndarray:
    cols = sorted((c for c in windows.columns if c.startswith("x_")), key=lambda c: int(c[2:]))
    return windows[cols].to_numpy(float)


def _y(windows: pd.DataFrame) -> np.ndarray:
    cols = sorted((c for c in windows.columns if c.startswith("y_")), key=lambda c: int(c[2:]))
    return windows[cols].to_numpy(float)


class Forecaster:
    name: str
    horizon: int = 4

    def fit(self, train: pd.DataFrame) -> Forecaster:
        self.horizon = _y(train).shape[1]
        return self

    def predict(self, windows: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class Persistence(Forecaster):
    """Last reading carried forward."""

    name = "persistence"

    def predict(self, windows):
        return np.repeat(_x(windows)[:, -1:], self.horizon, axis=1)


class DampedTrend(Forecaster):
    """Last value + damped extrapolation of the slope over the last ``k`` readings.

    ``phi`` = 1 is plain linear extrapolation, ``phi`` = 0 is persistence.
    With ``phi=None`` it is chosen on the training windows by grid search.
    """

    def __init__(self, k: int = 3, phi: float | None = None):
        self.k, self.phi = k, phi
        self.name = f"damped_trend_k{k}" if phi is None else f"linear_trend_k{k}_phi{phi:g}"

    def _forecast(self, x: np.ndarray, phi: float) -> np.ndarray:
        slope = (x[:, -1] - x[:, -self.k]) / (self.k - 1)
        steps = np.cumsum(phi ** np.arange(1, self.horizon + 1))  # damped cumulative steps
        return x[:, -1:] + slope[:, None] * steps[None, :]

    def fit(self, train):
        super().fit(train)
        if self.phi is None:
            x, y = _x(train), _y(train)
            grid = np.linspace(0, 1, 21)
            errors = [np.mean((self._forecast(x, p) - y) ** 2) for p in grid]
            self.phi_ = float(grid[int(np.argmin(errors))])
        else:
            self.phi_ = self.phi
        return self

    def predict(self, windows):
        return self._forecast(_x(windows), self.phi_)


class KNNAnalog(Forecaster):
    """Analog forecast: the k training windows with the closest 8 readings (Euclidean, mg/dL); the
    forecast is the last reading plus their mean change. Also the example retriever for few-shot prompts,
    so the k-NN forecast is the no-LLM control for the same examples."""

    def __init__(self, k: int = 5):
        self.k = k
        self.name = f"knn_k{k}"

    def fit(self, train):
        super().fit(train)
        self.train_ids_ = train.index.to_numpy()
        self.delta_ = _y(train) - _x(train)[:, -1:]
        self.nn_ = NearestNeighbors(n_neighbors=self.k).fit(_x(train))
        return self

    def neighbours(self, windows: pd.DataFrame) -> np.ndarray:
        """(n_windows, k) training window ids, nearest first."""
        return self.train_ids_[self.nn_.kneighbors(_x(windows), return_distance=False)]

    def predict(self, windows):
        pos = self.nn_.kneighbors(_x(windows), return_distance=False)
        return _x(windows)[:, -1:] + self.delta_[pos].mean(axis=1)


def own_history_neighbours(pool: pd.DataFrame, windows: pd.DataFrame, k: int, gap_min: int = 60) -> list[np.ndarray]:
    """Per window, up to ``k`` earlier windows of the same recording whose targets were already observed
    (their last reading at least ``gap_min`` before the query's), nearest readings first."""
    out: list[np.ndarray] = [np.array([], dtype=int)] * len(windows)
    pos = pd.Series(np.arange(len(windows)), index=windows.index)
    for rec, w in windows.groupby("recording_id"):
        cand = pool[pool["recording_id"] == rec].sort_values("t_last")
        cx, ct = _x(cand), cand["t_last"].to_numpy()
        for i, q, t in zip(pos[w.index], _x(w), w["t_last"].to_numpy()):
            n = np.searchsorted(ct, t - np.timedelta64(gap_min, "m"), side="right")
            if n:
                nearest = np.argsort(((cx[:n] - q) ** 2).sum(axis=1), kind="stable")[:k]
                out[i] = cand.index.to_numpy()[nearest]
    return out


def own_history_knn(pool: pd.DataFrame, windows: pd.DataFrame, k: int) -> np.ndarray:
    """Personal analog forecast from ``own_history_neighbours``; persistence when there is no history."""
    delta = pd.DataFrame(_y(pool) - _x(pool)[:, -1:], index=pool.index)
    last = _x(windows)[:, -1:]
    rows = [delta.loc[ids].to_numpy().mean(axis=0) if len(ids) else np.zeros(delta.shape[1])
            for ids in own_history_neighbours(pool, windows, k)]
    return last + np.array(rows)


def _features(windows: pd.DataFrame, clinical: pd.DataFrame | None) -> pd.DataFrame:
    """CGM lags relative to the last reading, recent slopes, time of day and optional clinical data."""
    x = _x(windows)
    last = x[:, -1:]
    feats = pd.DataFrame(x - last, columns=[f"rel_{i}" for i in range(x.shape[1])], index=windows.index)
    feats["last"] = last[:, 0]
    feats["slope_15"] = x[:, -1] - x[:, -2]
    feats["slope_30"] = (x[:, -1] - x[:, -3]) / 2
    feats["std"] = x.std(axis=1)
    hours = windows["t_last"].dt.hour + windows["t_last"].dt.minute / 60
    feats["tod_sin"] = np.sin(2 * np.pi * hours / 24)
    feats["tod_cos"] = np.cos(2 * np.pi * hours / 24)
    if clinical is not None:
        c = clinical.set_index("recording_id")
        rec = windows["recording_id"]
        feats["t1dm"] = (rec.map(c["diabetes_type"]) == "T1DM").astype(float).to_numpy()
        for col in ("age", "bmi", "diabetes_duration_years", "hba1c_mmol_mol", "fasting_c_peptide"):
            feats[col] = rec.map(c[col]).astype(float).to_numpy()
        agents = rec.map(c["hypoglycemic_agents"]).fillna("").str.lower()
        feats["insulin"] = agents.str.contains("insulin|novolin|humulin|lantus|glargine|detemir|aspart|lispro|degludec").astype(float).to_numpy()
    return feats


class TabularRegressor(Forecaster):
    """One regressor per horizon, predicting the change from the last reading."""

    def __init__(self, kind: str = "ridge", clinical: pd.DataFrame | None = None, seed: int = 0,
                 events: pd.DataFrame | None = None):
        """``events``: per-window numeric event features (``llmdia.events.event_features``), by window id."""
        self.kind, self.clinical, self.seed, self.events = kind, clinical, seed, events
        self.name = f"{kind}{'_clinical' if clinical is not None else ''}{'_events' if events is not None else ''}"

    def _model(self):
        if self.kind == "ridge":
            # Ridge cannot handle NaN clinical values: impute with train medians in fit().
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        if self.kind == "gbm":
            return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                                 early_stopping=True, validation_fraction=0.1,
                                                 random_state=self.seed)
        raise ValueError(self.kind)

    def _all_features(self, windows: pd.DataFrame) -> pd.DataFrame:
        f = _features(windows, self.clinical)
        return f if self.events is None else f.join(self.events.loc[windows.index])

    def fit(self, train):
        super().fit(train)
        f = self._all_features(train)
        self.medians_ = f.median()
        f = f.fillna(self.medians_)
        delta = _y(train) - _x(train)[:, -1:]
        self.models_ = [self._model().fit(f, delta[:, h]) for h in range(self.horizon)]
        return self

    def predict(self, windows):
        f = self._all_features(windows).fillna(self.medians_)
        last = _x(windows)[:, -1]
        return np.column_stack([last + m.predict(f) for m in self.models_])
