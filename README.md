# Small-Sample Classification: 250 Labels, 19,750 Rows to Predict

Course project for DSAI4203 Machine Learning (PolyU, fall 2026), run as a class Kaggle competition.

Participants: Jade Guedira and Mert Eren.

## Overview

The task is a binary classification with 150 anonymous numeric features, most of them noise, and
only 250 labelled rows. The model must predict a probability for 19,750 unlabelled rows. The
score is the AUC (area under the ROC curve), which only depends on how the predictions rank the rows.
During the competition, each submission is scored on a public part of the test set (about 2%, around
395 rows). The final score uses the private remaining 98%, revealed only after the deadline.

With almost as many features as labelled rows, any model can fit the training set by learning noise,
and every choice made by looking at a score fits the rows behind that score. The core of the project
is therefore an evaluation method that tells real improvements apart from noise, then a model
chosen with it.

Results: the final model (quadratic-aware feature selection + QDA) scores 0.998 AUC in nested
cross-validation, 0.9992 on the public test rows and 0.9903 on the private test rows. After the
deadline, using the 19,750 unlabelled rows raised the cross-validated AUC to 1.000 on every fold
(not submitted).

The competition data belongs to the course and is not shared in this repository. Every notebook is
saved with its outputs, so all results and figures can be read without running anything.

The full report (12 pages: problem, validation protocol, submissions, final model, analysis, and one
extension per member) is in [report/report.pdf](report/report.pdf).

## Approach

1. Understand the data: a first logistic regression on all 150 features scored 0.757 in
   cross-validation with a training AUC of 1.000, a clear case of fitting noise. Feature selection
   became part of every model.
2. Build an honest evaluation before comparing models: one shared harness, repeated stratified
   cross-validation on fixed folds, every data-dependent step refitted inside each fold, nested
   cross-validation for tuned models, and the public score used as a check only, never to choose.
3. Explore models on that harness: logistic regression with selection, RBF SVM, kNN, polynomial
   logistic regression.
4. Find what the pipeline could not see: the correlation filter only detects features whose
   class means differ. Some features separate the classes through their spread instead (same
   mean, different width), and the filter dropped them all. A new filter scoring both effects, with
   quadratic discriminant analysis (QDA) as the model, moved the score from 0.940 to 0.998.
5. Tune and check the final model: `k_feat` and the shrinkage of QDA chosen by nested
   cross-validation (tuning cost 0.001), and a shuffled-target control at 0.47 to confirm the custom
   filter does not leak.
6. After the deadline, use the unlabelled rows with PCA, autoencoders and semi-supervised
   learning (section below).

![Features that separate the classes by spread](figures/spread_features.png)

*Feature 98 is kept by the correlation filter (class means apart). Features 8, 64, 18 and 6 were
dropped by it: same mean in both classes, different spread.*

## Results

| Step | Model | CV AUC | Public AUC | Private AUC |
|---|---|---|---|---|
| Baseline | Logistic regression, all 150 features | 0.757 (train 1.000) | | |
| Baseline + selection | Logistic regression, top 8 features by correlation | 0.857 (nested 0.849) | 0.860 | |
| Leakage check | Same pipeline, 50 features | 0.826 (leaky estimate: 0.909) | 0.860 | |
| Model exploration | Polynomial logistic regression, 8 features | 0.940 | 0.949 | |
| Final model | Quadratic-aware selection + QDA, tuned by nested CV | 0.998 | 0.9992 | 0.9903 |
| After the deadline | 20 features found in the unlabelled rows + PCA + QDA | 1.000 on all 50 folds | not submitted | |

CV AUC is the mean over 50 folds (5 folds, 10 repeats). Each public score stayed within the
uncertainty of its cross-validated estimate (about 0.02 on 395 rows), and both ranked the models in
the same order, apart from the two logistic regressions, which the public rows could not separate. The
private score of the final model came out lower than both estimates (0.990 against 0.998 and 0.999).
The labelled rows cannot explain this gap (notebook 07, section 8); a likely cause is a share of
private rows that no model ranks correctly, which could not be checked.

## Information leakage

Selecting features on all 250 rows and then cross-validating looks natural with so few rows, but the
rows that judge the model then helped choose its features. Measured fold by fold against selection
redone inside each fold, the leaky estimate is inflated by up to 0.083 AUC at 50 features, enough
to pick 50 features instead of 8. On a shuffled target, the leaky procedure still finds 0.66 to 0.68
in pure noise, against 0.50 for the proper one. The public score of the 50-feature model (0.860) sided
with the proper estimate (0.826) over the leaky one (0.909).

![Leaky vs proper feature selection](figures/leakage_leaky_vs_proper.png)

## Exploring the unlabelled rows

The final model was trained on the 250 labelled rows only. After the deadline, I tested whether the
19,750 unlabelled test rows could have improved it. Every unsupervised step was fitted on those rows
only, never on the labelled ones, so the cross-validation stays honest.

- Compressing the features did not help. PCA on all 150 features scored 0.909 at best, and the
  code of an autoencoder 0.896. Both keep what rebuilds the input (largest variance), and part of the
  class information lies in directions with less variance than one noise feature. The non-linear
  autoencoder found the same code as PCA (15.6% vs 15.8% of the variance rebuilt).
- Learning the structure did. On 19,750 rows, exactly 20 features are correlated with each other
  and the other 130 are independent noise. The labelled rows alone never found 2 of these 20 and
  rarely found 3 others. QDA on these 20 features (compressed losslessly to 12 by PCA, since 8 of them
  are linear combinations of the others) scores 1.000 on all 50 folds.
- Semi-supervised learning needs far fewer labels. Self-training around the final model also
  reaches 1.000, and a Gaussian mixture seeded with the labelled class means stays at 1.000 with only
  10 labels, where the same pipeline on labels only needs about 200 to reach 0.98.

![Each feature against all the others](figures/feature_block.png)

![AUC vs number of labels](figures/label_curve.png)

Using the test rows' features (never their labels) is a deliberate choice: a score on those rows then
measures performance when they are available at training time. The structure does not depend on the
particular rows, since either half of them gives the same 20 features.

## Evaluation harness

Every model goes through the same two functions in [src/harness.py](src/harness.py), with all settings
in [src/config.py](src/config.py), so both team members scored every candidate in exactly the same way.

- Input: an unfitted scikit-learn `Pipeline` (scaling, feature selection, model). The harness
  refits the whole pipeline on the training part of each fold, so selection never sees the
  validation rows.
- Protocol: stratified 5-fold cross-validation repeated 10 times with a fixed seed, so 50 folds,
  identical for every model. Averaging 10 repeats brings the effect of one shuffle from about 0.01
  down to about 0.003.
- Output: mean validation AUC, its spread over the folds (which rows validate), its spread over
  the repeats (precision of the estimate) and the training AUC (overfitting shows as a gap).
- Comparison: two models are compared fold by fold (mean difference, its spread, folds won).
  Each result stores its protocol, and the comparison refuses results from different folds.
- Submission: `make_submission` refits on all 250 rows and checks the file against the expected
  ids before writing it.

```python
from src.harness import cv_score, compare, make_submission

a = cv_score(pipeline_a)              # 50 folds, same for every model
b = cv_score(pipeline_b)
print(a, b, compare(a, b))            # paired, fold by fold
make_submission(pipeline_b, "name")   # -> submissions/name.csv
```

Every submission is logged in [submissions_log.csv](submissions_log.csv) with its CV score before
being sent.

## Running it

The competition files (`train.csv`, `test.csv`, `sample_submission.csv`) are needed in `data/`; they
are not included.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook          # notebooks run from notebooks/, top to bottom
```

Notebook 06 writes the final submission, `submissions/qda_linquad_tuned.csv`.

## Notebooks

| Notebook | Owner | Purpose |
|---|---|---|
| [00_check_harness](notebooks/00_check_harness.ipynb) | Jade | Checks the harness: identical scores on two runs, 0.5 for a constant model, valid submission file. |
| [01_baseline](notebooks/01_baseline.ipynb) | Jade | Logistic regression from all features (overfitting) to the best number of selected features (underfitting), nested CV, first submission. |
| [02_leakage](notebooks/02_leakage.ipynb) | Jade | Information leakage extension: selection before vs inside cross-validation, by number of features and folds, shuffled-target control. |
| [03_model_experiments](notebooks/03_model_experiments.ipynb) | Mert | Non-linear models: RBF SVM, kNN, polynomial logistic regression. |
| [04_feature_stability](notebooks/04_feature_stability.ipynb) | Mert | Feature ranking stability extension: bootstrap selection frequencies, stable features vs all features. |
| [05_polynomial_logreg](notebooks/05_polynomial_logreg.ipynb) | Mert | Polynomial logistic regression submission (second selected submission). |
| [06_qda_quadratic_selection](notebooks/06_qda_quadratic_selection.ipynb) | Jade | Final model: features that differ by spread, quadratic-aware filter, QDA, nested CV, shuffled-target control, submission. |
| [07_unlabelled_data_exploration](notebooks/07_unlabelled_data_exploration.ipynb) | Jade | After the deadline: PCA, autoencoders and semi-supervised learning on the unlabelled rows. |

## Layout

| Path | Content |
|---|---|
| `src/` | Shared harness and settings |
| `notebooks/` | The eight notebooks above, saved with their outputs |
| `figures/` | Figures used in the report and in this README |
| `report/report.pdf` | The submitted report |
| `submissions_log.csv` | One line per submission: pipeline, CV score, public score, reason |
| [AGENTS.md](AGENTS.md) | Instructions given to the team's coding agents: shared contract, ML rules, notebook style |
