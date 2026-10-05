import numpy as np
import pandas as pd
import pytest

from llmdia.baselines import DampedTrend, Persistence
from llmdia.metrics import clarke_zones, evaluate, event_metrics, subject_bootstrap
from llmdia.windows import add_labels, systematic_subsample


def test_clarke_zones_reference_points():
    ref = np.array([100, 60, 50, 250, 100, 200, 60])
    pred = np.array([110, 65, 150, 120, 220, 50, 100])
    assert list(clarke_zones(ref, pred)) == ["A", "A", "D", "D", "C", "E", "D"]


def test_event_metrics_alarm_rule():
    label = np.array([True, True, False, False])
    pred = np.array([[80, 65], [90, 85], [60, 75], [120, 110]], dtype=float)
    m = event_metrics(label, pred, "x")
    assert m["x_sensitivity"] == 0.5 and m["x_specificity"] == 0.5
    assert m["x_ppv"] == 0.5
    assert m["x_auroc"] == pytest.approx(0.5)  # min forecasts 65, 85 vs 60, 110


def _toy_windows(n_subjects=6, per_subject=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        x = rng.normal(110, 30, (per_subject, 8)).clip(40, 300)
        y = x[:, -1:] + rng.normal(-5, 15, (per_subject, 4)).cumsum(axis=1)
        df = pd.DataFrame(np.hstack([x, y]), columns=[f"x_{i}" for i in range(8)]
                          + [f"y_{h}" for h in range(1, 5)])
        df["subject_id"] = str(1000 + s)
        df["recording_id"] = f"{1000 + s}_0_20210101"
        df["t_last"] = pd.date_range("2021-01-01", periods=per_subject, freq="15min")
        rows.append(df)
    return add_labels(pd.concat(rows, ignore_index=True), 8, 4)


def test_perfect_forecast():
    w = _toy_windows()
    y = w[[f"y_{h}" for h in range(1, 5)]].to_numpy()
    m = evaluate(w, y)
    assert m["rmse_60"] == 0 and m["clarke_A_60"] == 100
    assert m["any_sensitivity"] == 1 and m["any_specificity"] == 1


def test_bootstrap_ci_contains_point_estimate():
    w = _toy_windows()
    pred = Persistence().fit(w).predict(w)
    res = subject_bootstrap(w, pred, n_boot=100)
    for metric in ("rmse_60", "mae_30", "any_auroc"):
        lo, val, hi = res.loc[metric, ["ci_low", "value", "ci_high"]]
        assert lo <= val <= hi


def test_damped_trend_limits():
    w = _toy_windows()
    persistence = Persistence().fit(w).predict(w)
    np.testing.assert_allclose(DampedTrend(phi=0.0).fit(w).predict(w), persistence)
    assert 0 <= DampedTrend().fit(w).phi_ <= 1


def test_systematic_subsample_one_per_hour():
    w = _toy_windows(n_subjects=2, per_subject=40)
    sub = systematic_subsample(w, every=4)
    assert len(sub) == 20
    assert (sub.groupby("recording_id")["t_last"].diff().dropna() == pd.Timedelta("1h")).all()
