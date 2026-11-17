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

## Using the harness

```python
import sys; sys.path.insert(0, '..')   # from notebooks/
from src.harness import cv_score, compare, make_submission

a = cv_score(pipeline_a)        # repeated stratified 5-fold x 10, seed 42 (src/config.py)
b = cv_score(pipeline_b)
print(a, b, compare(a, b))      # paired fold-by-fold: mean_diff, diff_std, wins_b
make_submission(pipeline_b, "name")   # -> submissions/name.csv
```

- Same defaults for everyone, so all models are scored on the same 50 folds.
- `compare` refuses results computed with different (k, repeats, seed): pairing folds only
  makes sense on identical folds.
- Put scaling and feature selection **inside** the pipeline, never before `cv_score`.

## Rules

- Feature selection lives **inside** the pipeline, never on the full train set.
- Fixed seeds everywhere. Same CV for everyone.
- Don't edit the other person's notebooks.
