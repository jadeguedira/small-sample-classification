# DSAI4203 — Small-sample classification challenge

Kaggle: https://www.kaggle.com/competitions/small-sample-classification-challenge

Metric: AUC. 5 submissions/day per team.

## Setup

1. Download `train.csv`, `test.csv`, `sample_submission.csv` from Kaggle into `data/` (not committed).
2. Create the environment:
   ```
   python3 -m venv .venv
   source .venv/bin/activate      # each new terminal
   pip install -r requirements.txt
   ```

## Layout

| Path | What |
|---|---|
| `src/harness.py` | Shared CV scoring + submission writer. Everyone scores pipelines through it. |
| `notebooks/` | Experiments, one notebook per person/topic (`eda.ipynb`, `ext3_leakage.ipynb`, ...). |
| `submissions/` | Generated submission CSVs (not committed). |
| `submissions_log.csv` | One line per Kaggle submission, written **before** submitting. |

## Rules

- Feature selection lives **inside** the pipeline, never on the full train set.
- Fixed seeds everywhere. Same CV for everyone.
- Don't edit the other person's notebooks.
