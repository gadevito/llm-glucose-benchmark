"""Build the processed dataset: normalised tables, windows and the subject-level split.

    uv run python -m llmdia.build_dataset --raw-dir ../diabetes_datasets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from llmdia.data import load_cgm, load_clinical
from llmdia.split import SPLITS, split_subjects, subject_strata, temporal_split
from llmdia.windows import make_windows

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def summarise(windows: pd.DataFrame, strata: pd.DataFrame, column: str = "split") -> pd.DataFrame:
    rows = {}
    for split in SPLITS:
        w = windows[windows[column] == split]
        subjects = w["subject_id"].unique()
        onset_pool = w[~w["currently_hypo"]]
        rows[split] = {
            "subjects": len(subjects),
            "T1DM": int((strata.loc[subjects, "diabetes_type"] == "T1DM").sum()),
            "recordings": w["recording_id"].nunique(),
            "windows": len(w),
            "hypo_any": int(w["hypo_any"].sum()),
            "hypo_any_%": round(100 * w["hypo_any"].mean(), 2),
            "onset_windows": len(onset_pool),
            "hypo_onset": int(onset_pool["hypo_onset"].sum()),
            "subjects_with_onset": onset_pool.loc[onset_pool["hypo_onset"], "subject_id"].nunique(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT.parent / "diabetes_datasets")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    p.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "splits")
    p.add_argument("--lookback", type=int, default=8, help="input readings (15 min each)")
    p.add_argument("--horizon", type=int, default=4, help="forecast steps (15 min each)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-size", type=float, default=0.2)
    p.add_argument("--test-size", type=float, default=0.2)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)

    cgm = load_cgm(args.raw_dir)
    clinical = load_clinical(args.raw_dir)
    if set(cgm["recording_id"]) != set(clinical["recording_id"]):
        raise ValueError("CGM files and clinical summary do not cover the same recordings")

    strata = subject_strata(cgm, clinical)
    assignment = split_subjects(strata, args.val_size, args.test_size, args.seed)

    windows = make_windows(cgm, args.lookback, args.horizon)
    windows.insert(2, "split", windows["subject_id"].map(assignment))
    # Secondary protocol, comparable with the TFT reference: same subjects, later time.
    windows.insert(3, "split_temporal", temporal_split(cgm, windows, args.horizon))

    # A subject has several recordings: no subject may appear in two splits.
    per_subject = windows.groupby("subject_id")["split"].nunique()
    assert (per_subject == 1).all(), "a subject appears in more than one split"

    cgm.to_parquet(args.out_dir / "cgm.parquet", index=False)
    clinical.to_parquet(args.out_dir / "clinical.parquet", index=False)
    windows_path = args.out_dir / f"windows_L{args.lookback}_H{args.horizon}.parquet"
    windows.to_parquet(windows_path, index=False)

    summary = summarise(windows, strata)
    split_file = args.splits_dir / f"subject_split_seed{args.seed}.json"
    split_file.write_text(json.dumps({
        "description": "Subject-level split; all recordings of a subject are in the same split.",
        "seed": args.seed,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "stratified_by": "T1DM | T2DM_none | T2DM_low | T2DM_high (hypoglycaemia burden)",
        "subjects": {s: sorted(assignment.index[assignment == s]) for s in SPLITS},
        "strata": strata["stratum"].to_dict(),
        "windows": {"lookback": args.lookback, "horizon": args.horizon, "interval_min": 15},
        "summary": summary.to_dict(orient="index"),
    }, indent=2, default=int))

    temporal = summarise(windows, strata, "split_temporal")
    print("Subject-level split (primary)\n" + summary.to_string())
    print("\nWithin-subject temporal split (TFT protocol)\n" + temporal.to_string())
    print(f"Dropped {windows['split_temporal'].isna().sum()} windows straddling a temporal boundary")
    print(f"\nWrote {windows_path.relative_to(PROJECT_ROOT)} and {split_file.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
