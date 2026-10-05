"""Loading and normalisation of the ShanghaiT1DM / ShanghaiT2DM datasets.

Reference: Zhao et al., "Chinese diabetes datasets for data-driven machine
learning", Scientific Data 10, 35 (2023).

Each Excel file is one CGM *recording*, named ``<subject>_<period>_<startdate>``.
A subject can have several recordings (periods), so the subject ID is the first
token of the file name, not the whole name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# CGM files share the same column order but the headers vary (Chinese/English
# duplicates, missing units), so columns are renamed by position.
CGM_COLUMNS = [
    ("Date", "timestamp"),
    ("CGM", "cgm"),
    ("CBG", "cbg"),
    ("Blood Ketone", "blood_ketone"),
    ("Dietary intake", "dietary_intake"),
    (None, "dietary_intake_zh"),
    ("Insulin dose - s.c.", "insulin_sc"),
    ("Non-insulin hypoglycemic agents", "non_insulin_agents"),
    ("CSII - bolus", "csii_bolus"),
    (None, "csii_basal"),
    ("Insulin dose - i.v.", "insulin_iv"),
]

# Summary sheets: T1DM and T2DM spell a few headers differently.
CLINICAL_COLUMNS = {
    "patient number": "recording_id",
    "gender (female=1, male=2)": "gender",
    "age (years)": "age",
    "height (m)": "height_m",
    "weight (kg)": "weight_kg",
    "bmi (kg/m2)": "bmi",
    "smoking history (pack year)": "smoking_pack_years",
    "alcohol drinking history (drinker/non-drinker)": "alcohol",
    "type of diabetes": "diabetes_type",
    "duration of diabetes (years)": "diabetes_duration_years",
    "acute diabetic complications": "acute_complications",
    "diabetic macrovascular complications": "macrovascular_complications",
    "diabetic microvascular complications": "microvascular_complications",
    "comorbidities": "comorbidities",
    "hypoglycemic agents": "hypoglycemic_agents",
    "other agents": "other_agents",
    "fasting plasma glucose (mg/dl)": "fpg_mg_dl",
    "2-hour postprandial plasma glucose (mg/dl)": "ppg_2h_mg_dl",
    "fasting c-peptide (nmol/l)": "fasting_c_peptide",
    "2-hour postprandial c-peptide (nmol/l)": "ppg_2h_c_peptide",
    "fasting insulin (pmol/l)": "fasting_insulin",
    "2-hour postprandial insulin (pmol/l)": "ppg_2h_insulin",
    "hba1c (mmol/mol)": "hba1c_mmol_mol",
    "glycated albumin (%)": "glycated_albumin",
    "total cholesterol (mmol/l)": "total_cholesterol",
    "triglyceride (mmol/l)": "triglyceride",
    "high-density lipoprotein cholesterol (mmol/l)": "hdl",
    "low-density lipoprotein cholesterol (mmol/l)": "ldl",
    "creatinine (umol/l)": "creatinine",
    "estimated glomerular filtration rate (ml/min/1.73m2)": "egfr",
    "uric acid (mmol/l)": "uric_acid",
    "blood urea nitrogen (mmol/l)": "bun",
    "hypoglycemia (yes/no)": "hypoglycemia_history",
}


@dataclass(frozen=True)
class RecordingId:
    recording_id: str
    subject_id: str
    period: int
    start_date: str

    @classmethod
    def parse(cls, name: str) -> RecordingId:
        m = re.fullmatch(r"(\d{4})_(\d+)_(\d{8})", name)
        if m is None:
            raise ValueError(f"Unexpected recording name: {name!r}")
        return cls(name, m.group(1), int(m.group(2)), m.group(3))


def _normalise_header(h: str) -> str:
    return re.sub(r"\s+", " ", str(h)).strip().lower()


def read_recording(path: Path) -> pd.DataFrame:
    """Read one CGM Excel file into a frame with canonical column names."""
    df = pd.read_excel(path)
    if len(df.columns) != len(CGM_COLUMNS):
        raise ValueError(f"{path.name}: expected {len(CGM_COLUMNS)} columns, got {len(df.columns)}")
    for header, (prefix, _) in zip(df.columns, CGM_COLUMNS):
        if prefix is not None and not str(header).strip().startswith(prefix):
            raise ValueError(f"{path.name}: column {header!r} does not match {prefix!r}")
    df.columns = [name for _, name in CGM_COLUMNS]

    rid = RecordingId.parse(path.stem)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["cgm"] = pd.to_numeric(df["cgm"], errors="coerce")
    df.insert(0, "recording_id", rid.recording_id)
    df.insert(1, "subject_id", rid.subject_id)
    df.insert(2, "period", rid.period)
    return df.sort_values("timestamp", ignore_index=True)


def load_cgm(raw_dir: Path) -> pd.DataFrame:
    """All CGM recordings in long format, one row per reading."""
    paths = sorted(raw_dir.glob("Shanghai_T[12]DM/*.xls*"))
    paths = [p for p in paths if not p.name.startswith("~$")]
    if not paths:
        raise FileNotFoundError(f"No CGM files found under {raw_dir}")
    cgm = pd.concat([read_recording(p) for p in paths], ignore_index=True)
    # Free-text columns mix strings and numbers across files.
    text_cols = ["dietary_intake", "dietary_intake_zh", "insulin_sc", "non_insulin_agents",
                 "csii_bolus", "csii_basal", "insulin_iv"]
    cgm[text_cols] = cgm[text_cols].astype("string")
    return cgm


def load_clinical(raw_dir: Path) -> pd.DataFrame:
    """Clinical summary, one row per recording, with canonical column names."""
    frames = []
    for t in ("T1DM", "T2DM"):
        df = pd.read_excel(raw_dir / f"Shanghai_{t}_Summary.xlsx")
        df.columns = [CLINICAL_COLUMNS.get(_normalise_header(c), _normalise_header(c)) for c in df.columns]
        frames.append(df)
    clinical = pd.concat(frames, ignore_index=True)

    unknown = set(clinical.columns) - set(CLINICAL_COLUMNS.values())
    if unknown:
        raise ValueError(f"Unmapped clinical columns: {sorted(unknown)}")

    ids = clinical["recording_id"].astype(str).map(RecordingId.parse)
    clinical["recording_id"] = [r.recording_id for r in ids]
    clinical.insert(1, "subject_id", [r.subject_id for r in ids])
    clinical.insert(2, "period", [r.period for r in ids])
    for col in clinical.columns[3:]:
        # Missing lab values are written as "/".
        values = clinical[col].replace("/", pd.NA)
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().sum() == values.notna().sum():
            clinical[col] = numeric
        else:
            clinical[col] = values.astype("string")
    return clinical
