# llmdia

Glucose forecasting and hypoglycaemia prediction with LLMs on the ShanghaiT1DM/T2DM CGM datasets
(Zhao et al., *Scientific Data* 10, 35, 2023), compared against classical baselines.

## Setup

```bash
uv sync
uv run python -m llmdia.build_dataset   # reads ../diabetes_datasets
uv run pytest
```

## Data pipeline

- `data.py`: loads the 125 recordings (112 subjects). File names are `<subject>_<period>_<startdate>`:
  a subject may have several recordings, so the **subject ID is the first 4 digits**.
- `windows.py`: 8 readings (2 h) → 4 steps ahead (15–60 min). Windows never cross gaps or missing values.
  Labels: `hypo_any` (any target < 70 mg/dL), `hypo_l2_any` (< 54), `currently_hypo`
  (last input already < 70) and `hypo_onset` (`hypo_any` and not `currently_hypo`).
- `split.py`: subject-level 60/20/20 split, stratified by T1DM / T2DM without hypoglycaemia /
  T2DM low / high hypoglycaemia burden. The assignment is versioned in `splits/`.

Outputs in `data/processed/` (not versioned): `cgm.parquet`, `clinical.parquet`, `windows_L8_H4.parquet`.

## Baselines

```bash
uv run python -m llmdia.run_baselines --protocol subject    # primary: unseen subjects
uv run python -m llmdia.run_baselines --protocol temporal   # TFT protocol: later data, same subjects
```

Each run takes ~10 min (1000 bootstrap resamples).

Persistence, linear/damped trend, Ridge and gradient boosting (with/without clinical features), trained on
train subjects. Metrics (`metrics.py`): RMSE/MAE/MAPE per horizon, Clarke zones at 60 min, alarm
metrics for any hypoglycaemia and for onset (alarm = min forecast < 70 mg/dL), AUPRC and PPV at 80%
sensitivity; 95% CIs by subject-level bootstrap. `test_llm` is the fixed hourly subsample of the test
set used for LLM runs. Output in `results/baselines/<protocol>/`: `summary.csv`, `metrics.csv` (with CIs)
and `test_per_subject_mean_sd.csv` (mean ± SD across subjects, the convention of the TFT paper).

Two evaluation protocols (column `split` / `split_temporal` in the windows file):

- **subject** (primary): whole subjects held out, 66/23/23.
- **temporal**: as in the TFT reference (Zhu et al., IEEE TBioCAS 2024): for each subject the last 20% of
  the data (in time) is test and the last 25% of the rest is validation, so every subject is in every split.
  Windows are assigned by the time of their targets; the 672 windows whose targets straddle a boundary are
  dropped. Use this protocol only to compare with published numbers.

The glucose-specific gRMSE of Del Favero et al. (2012), cited by the TFT paper, is not reported.

## Zero-shot time-series foundation models

```bash
uv sync --extra tsfm
uv run python -m llmdia.run_foundation --contexts 8 96
```

Chronos-Bolt base (`amazon/chronos-bolt-base`), Chronos-2 (`amazon/chronos-2`) and TimesFM 2.5
(`google/timesfm-2.5-200m-pytorch`), used without any training (`foundation.py`). Context `ctx8` is the same
2 h input given to every other method; `ctx96` gives up to 24 h of the same recording's past, never crossing a
gap. Point forecast = median (Chronos) or point output (TimesFM). Results in `results/foundation/<protocol>/`,
scored with the shared code in `experiment.py`.

## LLMs

```bash
uv sync --extra llm
uv run python -m llmdia.llm.run --model openai/gpt-oss-20b --base-url http://spark-host:8000/v1 \
    --workers 32 --reasoning-effort low --variant cgm
```

Any OpenAI-compatible server works (vLLM, `llama-server`, LM Studio, OpenAI). The prompt (`llm/prompts.py`)
gives the same 8 readings with clock times (`cgm`), optionally with a short patient description (`clinical`), and
asks for the four forecasts as JSON; alarms are derived from the forecasts like for every other method.
Responses are cached in `results/llm/cache/` (not versioned), so runs resume and re-scoring is free; unparseable
answers are replaced by persistence and counted in `run_info.json`. `--rep k` repeats a configuration with a
separate cache and seed. `--no-think` / `--reasoning-effort` control reasoning. Runs on the fixed `test_llm` set.

The same model at temperature 0 gives different forecasts on different servers (pilot: gpt-oss-20b on vLLM vs
llama.cpp, 35/50 windows differ), so each model is run on a single backend, recorded in `run_info.json`.
