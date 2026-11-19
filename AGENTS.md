# Agent instructions

DSAI4203 Kaggle project, team of 2: binary classification with 250 labelled rows, 19,750 test
rows and 150 numeric features, most of them noise. Metric: ROC AUC on predicted probabilities.
The public leaderboard uses about 395 test rows; the final ranking uses the hidden rest.
The one rule that matters most: **a score is only trusted if it comes from the shared harness,
with every data-dependent step (scaling, feature selection) inside the pipeline.**

## Sources of truth

- `README.md`: setup, layout, and how to use the harness (what to pass, what `CVResult` shows).
  Read it first. Do not restate it elsewhere.
- `src/config.py`: paths, seed and CV protocol. The only place these values live.
- `src/harness.py`: the shared evaluation code. Its docstrings explain each function.
- `submissions_log.csv`: every Kaggle submission with its CV score and public score.
- Kaggle competition page and the course project brief (not in the repo): rules and marking.

The user's messages in the chat win over this file.

## Architecture

```
data/                  Kaggle CSVs (not committed, download from Kaggle)
src/config.py          paths, SEED = 42, N_SPLITS = 5, N_REPEATS = 10
src/harness.py         load_data, get_cv, cv_score -> CVResult, compare, make_submission
notebooks/00_*.ipynb   harness checks (reproducibility, AUC 0.5 sanity, submission format)
notebooks/01_*.ipynb   baseline: logistic regression with SelectKBest, k_feat curve, nested CV
notebooks/02_*.ipynb   Extension 3: information leakage (selection before vs inside CV)
notebooks/03_* ...     next experiments, one notebook per topic, numbered in order
submissions/           generated submission CSVs (not committed)
submissions_log.csv    one line per Kaggle submission
```

## Shared contract (change only if both members agree)

- CV protocol: repeated stratified 5-fold, 10 repeats, seed 42 (50 folds). Every model is
  scored on the same folds, so differences come from the model.
- Harness interface: `cv_score(pipeline)`, `compare(a, b)`, `make_submission(pipeline, name)`.
  `compare` refuses results computed with different (folds, repeats, seed).
- Naming: `k` = number of CV folds, `k_feat` = number of selected features.
- Ownership: Jade owns the harness, the validation protocol and notebooks 00 to 02 (Extension 3).
  The other member owns model exploration, the final model notebook and Extension 4.
  Never edit the other member's notebooks: list the issue (file, cell, what and why) instead.

## ML rules

- Every candidate is an unfitted scikit-learn `Pipeline` (scaling, selection, model). Nothing is
  fitted on the full training set before `cv_score`.
- Hyperparameters (including `k_feat`) are chosen with CV. When reporting the score of a tuned
  pipeline, use nested CV (`cv_score(GridSearchCV(...))`): picking the best of several CV scores
  is optimistic.
- Compare models with `compare` (paired, fold by fold: mean difference, its std, wins out of 50),
  not by two means alone. When B does not clearly beat A, keep the simpler model.
- Always report the spread with a score: fold std, and train AUC to show overfitting.
- Never choose a model on the public score: 395 rows carry about +/- 0.02 of noise.
- Fixed seeds everywhere, taken from `src/config.py`.

## What is known so far

- All 150 features, logistic regression: CV 0.757, train 1.000 (overfitting on noise).
- Top 8 features by correlation, logistic regression: CV 0.857, public 0.860. Train 0.883: the
  model now underfits, a linear boundary is too simple. Leads: constructed features (products,
  squares of the selected features) or nonlinear models on the selected features.
- Selecting features before CV inflates the CV score by up to 0.08 (notebook 02).

## Writing notebooks

- A notebook reads as an engineering journey: what we tried, the problem we found, how we fixed
  it. Natural, simple and short.
- Start with a title and one or two sentences on the goal. Reference earlier notebooks instead of
  repeating them.
- Section titles name the step (`## 2. Honest estimate with nested CV`), never a question. The
  questioning goes in the text.
- Before a result, describe the pipeline as short bullets (`- Step 1: rescale...`). Explain a
  method in a few bullets when it is new.
- After every result (table or plot), an `**Observations**` cell: what the numbers show, with the
  key values, what it means, and what it implies for the next step. Correct, not optimistic.
- No ASCII diagrams: use numbered steps or bullets.
- Notebooks never mention personal planning (plans, steps, milestones). They describe the project.
- Reusable logic goes in `src/`, not copied between notebooks.

## Code

- Readable and modular. One function, one responsibility. Shared constants only in `src/config.py`.
- Docstring on every function: role, parameters, return. Type hints everywhere.
- Comment only non-obvious lines; `# Step N: ...` for multi-step functions.
- No bare `except`, no silent fallback.

## Behavior and style

- Keep it simple and minimal. Do not do more than what is asked.
- Ask when a choice must be arbitrated. Never make a silent assumption.
- Be critical, including on the user's own ideas. Recommend, do not survey.
- English everywhere. No emojis. No em dashes.

## Submissions and git

- 5 Kaggle submissions per day for the whole team. The user submits, never the agent.
- Before a submission, propose its `submissions_log.csv` line:
  `date,who,name,pipeline,cv_mean,cv_std,public_auc,why`. Fill `public_auc` once known.
- Do not commit or push unless the user asks.
- Kaggle rules: cite any external source used; generative AI use must be declared in the report.
  Code and data must never be shared publicly.

## Commands

- `source .venv/bin/activate`: activate the environment (each new terminal).
- `pip install -r requirements.txt`: install dependencies.
- `jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`: run a notebook.
