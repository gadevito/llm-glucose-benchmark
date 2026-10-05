"""Evaluation metrics shared by every method (baselines and LLMs).

Every method outputs glucose forecasts ``pred`` of shape (n_windows, horizon).
Event predictions are derived from the forecasts: risk score = 70 - min(pred),
alarm when min(pred) < 70 mg/dL. Confidence intervals resample *subjects*,
because windows of the same subject are strongly correlated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score, roc_curve

from llmdia.windows import HYPO_L1

STEP_MIN = 15


def clarke_zones(ref: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Clarke error grid zone ('A'..'E') for each (reference, prediction) pair in mg/dL."""
    x, y = np.asarray(ref, float).ravel(), np.asarray(pred, float).ravel()
    zone = np.full(x.shape, "B", dtype="<U1")
    d = ((x >= 240) & (y >= 70) & (y <= 180)) | ((x <= 175 / 3) & (y >= 70) & (y <= 180)) \
        | ((x >= 175 / 3) & (x <= 70) & (y >= 6 / 5 * x))
    c = ((x >= 70) & (x <= 290) & (y >= x + 110)) | ((x >= 130) & (x <= 180) & (y <= 7 / 5 * x - 182))
    e = ((x >= 180) & (y <= 70)) | ((x <= 70) & (y >= 180))
    a = ((x <= 70) & (y <= 70)) | ((y <= 1.2 * x) & (y >= 0.8 * x))
    # Assign from lowest to highest priority so that A wins, as in the reference implementation.
    for mask, z in ((d, "D"), (c, "C"), (e, "E"), (a, "A")):
        zone[mask] = z
    return zone


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE / MAE / MAPE per horizon (``rmse_15`` ... ``rmse_60``), Clarke A and A+B at 60 min.

    ``rmse_all`` pools all horizons; prefer the per-horizon values.
    """
    out = {"rmse_all": float(np.sqrt(np.mean((pred - y) ** 2)))}
    for h in range(y.shape[1]):
        err = pred[:, h] - y[:, h]
        m = (h + 1) * STEP_MIN
        out[f"rmse_{m}"] = float(np.sqrt(np.mean(err**2)))
        out[f"mae_{m}"] = float(np.mean(np.abs(err)))
        out[f"mape_{m}"] = float(np.mean(np.abs(err) / y[:, h]) * 100)
    zones = clarke_zones(y[:, -1], pred[:, -1])
    out["clarke_A_60"] = float(np.mean(zones == "A") * 100)
    out["clarke_AB_60"] = float(np.mean(np.isin(zones, ["A", "B"])) * 100)
    return out


def event_metrics(label: np.ndarray, pred: np.ndarray, prefix: str) -> dict[str, float]:
    """Alarm = any forecast < 70 mg/dL; ranking metrics use 70 - min(forecast) as score."""
    label = np.asarray(label, bool)
    score = HYPO_L1 - pred.min(axis=1)
    alarm = score > 0
    tp, fp = np.sum(alarm & label), np.sum(alarm & ~label)
    fn, tn = np.sum(~alarm & label), np.sum(~alarm & ~label)
    sens = tp / (tp + fn) if tp + fn else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    both = label.any() and (~label).any()
    spec80 = ppv80 = np.nan
    if both:
        # Operating point reaching 80% sensitivity, independent of the 70 mg/dL alarm rule.
        fpr, tpr, _ = roc_curve(label, score)
        i = int(np.argmax(tpr >= 0.8))
        spec80 = 1 - fpr[i]
        n_pos, n_neg = label.sum(), (~label).sum()
        ppv80 = tpr[i] * n_pos / (tpr[i] * n_pos + fpr[i] * n_neg)
    return {
        f"{prefix}_sensitivity": float(sens),
        f"{prefix}_specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        f"{prefix}_ppv": float(ppv),
        f"{prefix}_f1": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else np.nan,
        f"{prefix}_mcc": float(matthews_corrcoef(label, alarm)) if both else np.nan,
        f"{prefix}_auroc": float(roc_auc_score(label, score)) if both else np.nan,
        f"{prefix}_auprc": float(average_precision_score(label, score)) if both else np.nan,
        f"{prefix}_spec_at_sens80": float(spec80),
        f"{prefix}_ppv_at_sens80": float(ppv80),
        f"{prefix}_prevalence": float(label.mean()),
    }


def eval_arrays(windows: pd.DataFrame, horizon: int) -> dict[str, np.ndarray]:
    """The columns ``evaluate`` needs, as arrays (cheap to index in the bootstrap)."""
    return {
        "y": windows[[f"y_{h}" for h in range(1, horizon + 1)]].to_numpy(float),
        "hypo_any": windows["hypo_any"].to_numpy(bool),
        "hypo_onset": windows["hypo_onset"].to_numpy(bool),
        "currently_hypo": windows["currently_hypo"].to_numpy(bool),
    }


def evaluate_arrays(a: dict[str, np.ndarray], pred: np.ndarray) -> dict[str, float]:
    out = regression_metrics(a["y"], pred)
    out |= event_metrics(a["hypo_any"], pred, "any")
    onset = ~a["currently_hypo"]
    out |= event_metrics(a["hypo_onset"][onset], pred[onset], "onset")
    return out


def evaluate(windows: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """All metrics for one set of forecasts aligned with ``windows`` rows."""
    return evaluate_arrays(eval_arrays(windows, pred.shape[1]), pred)


def subject_bootstrap(windows: pd.DataFrame, pred: np.ndarray, n_boot: int = 1000,
                      seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """Point estimate and percentile CI, resampling subjects with replacement."""
    arrays = eval_arrays(windows, pred.shape[1])
    subjects = windows["subject_id"].to_numpy()
    keys = np.unique(subjects)
    groups = [np.flatnonzero(subjects == s) for s in keys]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(keys), size=len(keys))])
        boots.append(evaluate_arrays({k: v[idx] for k, v in arrays.items()}, pred[idx]))
    boots = pd.DataFrame(boots)
    point = pd.Series(evaluate_arrays(arrays, pred))
    return pd.DataFrame({
        "value": point,
        "ci_low": boots.quantile(alpha / 2),
        "ci_high": boots.quantile(1 - alpha / 2),
    })


def per_subject_summary(windows: pd.DataFrame, pred: np.ndarray,
                        horizons_min: tuple[int, ...] = (30, 60)) -> dict[str, str]:
    """Mean ± SD across subjects of per-subject RMSE / MAE / MAPE, the convention of the TFT
    reference (Zhu et al., TBioCAS 2024, Table II). Only for comparison with published numbers."""
    out = {}
    subjects = windows["subject_id"].to_numpy()
    for m in horizons_min:
        h = m // STEP_MIN
        y = windows[f"y_{h}"].to_numpy(float)
        err = pd.Series(pred[:, h - 1] - y)
        g = err.groupby(subjects)
        per = {
            "rmse": g.apply(lambda e: np.sqrt(np.mean(e**2))),
            "mae": g.apply(lambda e: np.mean(np.abs(e))),
            "mape": (err.abs() / y * 100).groupby(subjects).mean(),
        }
        for name, v in per.items():
            out[f"{name}_{m}"] = f"{v.mean():.1f} ± {v.std():.1f}"
    return out
