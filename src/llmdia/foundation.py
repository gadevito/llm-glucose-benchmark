"""Zero-shot time-series foundation models (Chronos-Bolt, Chronos-2, TimesFM 2.5).

No training or fine-tuning: each window's CGM history is forecast directly. The point
forecast is the median (Chronos) or the model's point output (TimesFM).

Context: by default the same 8 readings every other method sees; optionally a longer
history of the same recording, never crossing a gap or missing value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llmdia.windows import contiguous_segments

MODELS = {
    "chronos_bolt_base": "amazon/chronos-bolt-base",
    "chronos2": "amazon/chronos-2",
    "timesfm25": "google/timesfm-2.5-200m-pytorch",
}


def history(cgm: pd.DataFrame, windows: pd.DataFrame, max_len: int,
            interval_min: float = 15.0, tolerance_min: float = 2.0) -> list[np.ndarray]:
    """Up to ``max_len`` contiguous readings ending at each window's ``t_last``."""
    out: list[np.ndarray | None] = [None] * len(windows)
    pos_in_windows = pd.Series(np.arange(len(windows)), index=windows.index)
    for rec, w in windows.groupby("recording_id"):
        g = cgm[cgm["recording_id"] == rec].sort_values("timestamp")
        times, values = g["timestamp"].to_numpy(), g["cgm"].to_numpy(float)
        seg_start = np.full(len(values), -1)
        for a, b in contiguous_segments(times, values, interval_min, tolerance_min):
            seg_start[a:b] = a
        ends = np.searchsorted(times, w["t_last"].to_numpy())
        if not np.array_equal(times[ends], w["t_last"].to_numpy()):
            raise ValueError(f"{rec}: window end not found among the readings")
        for i, end in zip(pos_in_windows[w.index], ends):
            start = max(seg_start[end], end - max_len + 1)
            out[i] = values[start:end + 1]
    return out  # type: ignore[return-value]


class FoundationForecaster:
    """Zero-shot forecaster; ``fit`` is a no-op so it fits the baseline interface."""

    def __init__(self, key: str, cgm: pd.DataFrame, context: int = 8, horizon: int = 4,
                 batch_size: int = 512, device: str | None = None):
        self.key, self.model_id = key, MODELS[key]
        self.cgm, self.context, self.horizon, self.batch_size = cgm, context, horizon, batch_size
        self.name = f"{key}_ctx{context}"
        self.device = device
        self._model = None

    def fit(self, train: pd.DataFrame) -> FoundationForecaster:
        return self

    def _load(self):
        import torch

        if self.key.startswith("chronos"):
            from chronos import BaseChronosPipeline

            device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
            self._model = BaseChronosPipeline.from_pretrained(self.model_id, device_map=device,
                                                              torch_dtype=torch.float32)
        else:
            import timesfm
            from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

            self._model = TimesFM_2p5_200M_torch.from_pretrained(self.model_id, torch_compile=False)
            max_context = int(np.ceil(self.context / 32) * 32)  # multiple of the input patch length
            self._model.compile(timesfm.ForecastConfig(
                max_context=max_context, max_horizon=128, normalize_inputs=True,
                use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=True,
                fix_quantile_crossing=True, per_core_batch_size=self.batch_size))

    def _forecast(self, series: list[np.ndarray]) -> np.ndarray:
        import torch

        if self.key.startswith("chronos"):
            inputs = [torch.tensor(s, dtype=torch.float32) for s in series]
            q, _ = self._model.predict_quantiles(inputs, prediction_length=self.horizon,
                                                 quantile_levels=[0.5])
            if isinstance(q, list):  # Chronos-2 returns one (variates, horizon, q) tensor per series
                q = torch.stack([t[0] for t in q])
            return q[..., 0].float().cpu().numpy()
        point, _ = self._model.forecast(horizon=self.horizon, inputs=list(series))
        return np.asarray(point)[:, :self.horizon]

    def predict(self, windows: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            self._load()
        series = history(self.cgm, windows, self.context)
        chunks = [self._forecast(series[i:i + self.batch_size])
                  for i in range(0, len(series), self.batch_size)]
        return np.concatenate(chunks)
