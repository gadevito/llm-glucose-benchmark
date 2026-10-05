from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from llmdia.data import RecordingId
from llmdia.split import split_subjects, subject_strata, temporal_split
from llmdia.windows import make_windows

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def _recording(rec: str, values: list[float], gap_after: int | None = None) -> pd.DataFrame:
    times = pd.date_range("2021-01-01", periods=len(values), freq="15min")
    if gap_after is not None:
        times = times.where(np.arange(len(values)) <= gap_after, times + pd.Timedelta("30min"))
    return pd.DataFrame({"recording_id": rec, "subject_id": rec[:4], "timestamp": times,
                         "cgm": values})


def test_recording_id_parse():
    r = RecordingId.parse("1002_2_20210909")
    assert (r.subject_id, r.period, r.start_date) == ("1002", 2, "20210909")
    with pytest.raises(ValueError):
        RecordingId.parse("1002_20210909")


def test_windows_are_contiguous_and_aligned():
    cgm = _recording("1001_0_20210101", list(range(100, 112)))
    w = make_windows(cgm, lookback=8, horizon=4)
    assert len(w) == 1
    assert w.loc[0, "x_7"] == 107 and w.loc[0, "y_4"] == 111
    assert w.loc[0, "t_last"] == pd.Timestamp("2021-01-01 01:45")


def test_windows_do_not_cross_gaps_or_nans():
    values = [float(v) for v in range(100, 130)]
    gap = make_windows(_recording("1001_0_20210101", values, gap_after=14), 8, 4)
    assert len(gap) == (15 - 11) + (15 - 11)  # two 15-point segments
    values[20] = np.nan
    nan = make_windows(_recording("1001_0_20210101", values), 8, 4)
    assert len(nan) == (20 - 11) + 0  # segment after the NaN has only 9 points


def test_labels():
    cgm = _recording("1001_0_20210101", [100] * 8 + [90, 80, 69, 75] + [65] * 8 + [80] * 4)
    w = make_windows(cgm, 8, 4)
    first = w.iloc[0]
    assert first["hypo_any"] and first["hypo_onset"] and not first["currently_hypo"]
    in_event = w[w["currently_hypo"]]
    assert not in_event["hypo_onset"].any()


def test_split_keeps_subjects_together():
    rng = np.random.default_rng(0)
    frames, clinical = [], []
    for s in range(40):
        subj = f"{2000 + s}"
        for period in range(1 + (s % 3 == 0)):
            rec = f"{subj}_{period}_20210101"
            frames.append(_recording(rec, list(rng.normal(120, 40, 50))))
            clinical.append({"recording_id": rec, "subject_id": subj,
                             "diabetes_type": "T1DM" if s < 8 else "T2DM"})
    cgm, clinical = pd.concat(frames), pd.DataFrame(clinical)
    assignment = split_subjects(subject_strata(cgm, clinical), seed=1)
    assert set(assignment) == {"train", "val", "test"}
    w = make_windows(cgm, 8, 4)
    w["split"] = w["subject_id"].map(assignment)
    assert (w.groupby("subject_id")["split"].nunique() == 1).all()


@pytest.mark.skipif(not (PROCESSED / "windows_L8_H4.parquet").exists(), reason="dataset not built")
def test_built_dataset_has_no_subject_leak():
    w = pd.read_parquet(PROCESSED / "windows_L8_H4.parquet")
    assert (w.groupby("subject_id")["split"].nunique() == 1).all()
    assert w["subject_id"].nunique() == 112
    assert w["recording_id"].str[:4].eq(w["subject_id"]).all()


def test_temporal_split_orders_targets_in_time():
    rng = np.random.default_rng(0)
    cgm = pd.concat([_recording(f"{2000 + s}_0_20210101", list(rng.normal(120, 30, 200)))
                     for s in range(3)])
    w = make_windows(cgm, 8, 4)
    w["split"] = temporal_split(cgm, w, horizon=4)
    assert w["split"].isna().sum() > 0  # windows straddling a boundary are dropped
    for _, g in w.dropna(subset=["split"]).groupby("subject_id"):
        assert set(g["split"]) == {"train", "val", "test"}
        first = (g["t_last"] + pd.Timedelta("15min")).groupby(g["split"]).min()
        last = (g["t_last"] + pd.Timedelta("60min")).groupby(g["split"]).max()
        assert last["train"] < first["val"] and last["val"] < first["test"]


def test_history_matches_window_and_stops_at_gaps():
    from llmdia.foundation import history

    values = [float(v) for v in range(100, 130)]
    cgm = _recording("1001_0_20210101", values, gap_after=14)
    w = make_windows(cgm, 8, 4)
    short = history(cgm, w, max_len=8)
    np.testing.assert_array_equal(np.stack(short), w[[f"x_{i}" for i in range(8)]].to_numpy())
    long = history(cgm, w, max_len=100)
    assert all(len(h) <= 15 for h in long)  # never reaches across the gap after reading 14
    assert long[-1][0] == 115  # the second segment starts after the gap


def test_knn_analog_uses_neighbours_mean_change():
    from llmdia.baselines import KNNAnalog

    def win(x, y):
        return {**{f"x_{i}": v for i, v in enumerate(x)}, **{f"y_{h + 1}": v for h, v in enumerate(y)}}

    train = pd.DataFrame([win([100] * 8, [110] * 4), win([101] * 8, [91] * 4), win([300] * 8, [300] * 4)],
                         index=[10, 11, 12])
    knn = KNNAnalog(k=2).fit(train)
    query = pd.DataFrame([win([102] * 8, [0] * 4)], index=[99])
    assert set(knn.neighbours(query)[0]) == {10, 11}
    np.testing.assert_allclose(knn.predict(query), [[102.0] * 4])  # mean change (+10, -10) = 0


def test_events_only_up_to_last_reading_and_features():
    from llmdia.events import event_features, event_lines, event_table, recent

    times = pd.date_range("2021-01-01 06:00", periods=12, freq="15min")
    cgm = pd.DataFrame({"recording_id": "2001_0_20210101", "timestamp": times, "cgm": 100.0,
                        "dietary_intake": None, "insulin_sc": None, "csii_bolus": None, "non_insulin_agents": None})
    cgm.loc[2, "dietary_intake"] = "Rice 100 g\nEgg 50 g"   # 06:30, before t_last
    cgm.loc[3, "insulin_sc"] = "Novolin R, 6 IU, insulin degludec, 10 IU"  # 06:45
    cgm.loc[9, "dietary_intake"] = "Apple 200 g"            # 08:15, after t_last: must not be seen
    w = pd.DataFrame({"recording_id": ["2001_0_20210101"], "t_last": [times[7]]}, index=[5])  # 07:45
    ev = event_table(cgm)
    lines = event_lines(recent(ev, w)[0])
    assert lines == ["06:30  meal: Rice 100 g; Egg 50 g", "06:45  insulin: Novolin R, 6 IU",
                     "06:45  basal insulin: insulin degludec, 10 IU"]
    f = event_features(ev, w).iloc[0]
    assert f["meal_minutes_ago"] == 75 and f["meal_grams_last"] == 150
    assert f["insulin_units_4h"] == 6 and f["basal_units_4h"] == 10


def test_own_history_uses_only_earlier_windows_with_known_outcome():
    from llmdia.baselines import own_history_neighbours

    t = pd.date_range("2021-01-01", periods=10, freq="15min")
    w = pd.DataFrame({"recording_id": "r", "t_last": t, **{f"x_{i}": 100.0 for i in range(8)},
                      **{f"y_{h}": 100.0 for h in range(1, 5)}}, index=range(10))
    ids = own_history_neighbours(w, w.loc[[9]], k=5)[0]
    assert set(ids) <= set(range(6))  # t_last at most 60 min before the query's (index 9 -> up to index 5)
    assert len(own_history_neighbours(w, w.loc[[3]], k=5)[0]) == 0
