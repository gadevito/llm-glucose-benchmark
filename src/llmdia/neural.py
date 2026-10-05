"""A small recurrent network trained from scratch: the deep-learning baseline next to Ridge/GBM.

GRU over the 8 readings (each as change from the last reading, scaled) plus time of day; predicts
the 4 changes. Trained with MSE, Adam and early stopping on the validation subjects; seeds averaged
by the caller. Same ``fit``/``predict`` interface as the other forecasters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llmdia.baselines import Forecaster, _x, _y

SCALE = 50.0  # mg/dL; keeps inputs and targets around unit scale


def _inputs(windows: pd.DataFrame) -> np.ndarray:
    x = _x(windows)
    rel = (x - x[:, -1:]) / SCALE
    level = (x - 140.0) / SCALE
    hours = (windows["t_last"].dt.hour + windows["t_last"].dt.minute / 60).to_numpy()
    tod = np.stack([np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24)], axis=1)
    tod = np.repeat(tod[:, None, :], x.shape[1], axis=1)
    return np.concatenate([rel[..., None], level[..., None], tod], axis=2).astype(np.float32)  # (n, 8, 4)


class GRUForecaster(Forecaster):
    def __init__(self, hidden: int = 64, layers: int = 2, epochs: int = 60, patience: int = 6,
                 batch: int = 512, lr: float = 1e-3, seed: int = 0, val: pd.DataFrame | None = None):
        self.hidden, self.layers, self.epochs, self.patience = hidden, layers, epochs, patience
        self.batch, self.lr, self.seed, self.val = batch, lr, seed, val
        self.name = f"gru_h{hidden}_l{layers}_s{seed}"

    def _net(self):
        import torch

        class Net(torch.nn.Module):
            def __init__(s, horizon: int):
                super().__init__()
                s.gru = torch.nn.GRU(4, self.hidden, num_layers=self.layers, batch_first=True)
                s.head = torch.nn.Linear(self.hidden, horizon)

            def forward(s, x):
                return s.head(s.gru(x)[0][:, -1])

        return Net(self.horizon)

    def fit(self, train, val=None):
        import torch

        super().fit(train)
        val = val if val is not None else self.val
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        xt = torch.from_numpy(_inputs(train))
        yt = torch.from_numpy(((_y(train) - _x(train)[:, -1:]) / SCALE).astype(np.float32))
        xv = torch.from_numpy(_inputs(val))
        yv = torch.from_numpy(((_y(val) - _x(val)[:, -1:]) / SCALE).astype(np.float32))
        self.net_ = self._net()
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        best, best_state, wait = np.inf, None, 0
        self.history_ = []
        for _ in range(self.epochs):
            self.net_.train()
            for idx in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // self.batch)):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net_(xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                v = float(torch.nn.functional.mse_loss(self.net_(xv), yv))
            self.history_.append(v)
            if v < best - 1e-5:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.n_params_ = sum(p.numel() for p in self.net_.parameters())
        return self

    def predict(self, windows):
        import torch

        self.net_.eval()
        with torch.no_grad():
            delta = self.net_(torch.from_numpy(_inputs(windows))).numpy() * SCALE
        return _x(windows)[:, -1:] + delta


class Ensemble(Forecaster):
    """Mean forecast of several fitted forecasters (e.g. GRU seeds)."""

    def __init__(self, members: list[Forecaster], name: str):
        self.members, self.name = members, name

    def predict(self, windows):
        return np.mean([m.predict(windows) for m in self.members], axis=0)
