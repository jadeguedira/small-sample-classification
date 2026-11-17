"""Shared evaluation harness.

Every pipeline is scored through `cv_score`, so all models are evaluated on exactly the
same folds. Anything fitted on data (scaler, feature selector) must be a step of the
pipeline: `cross_validate` refits the whole pipeline on each training fold, so selection
never sees the validation rows.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src import config


@dataclass(frozen=True)
class CVResult:
    """Scores of one pipeline under one CV protocol.

    The protocol (n_splits, n_repeats, seed) is stored with the scores on purpose:
    two results can only be compared fold by fold if they were computed on the same
    folds, and `compare` checks this instead of trusting the caller.
    """

    fold_scores: np.ndarray  # validation AUC per fold, in split order (repeat-major)
    train_scores: np.ndarray  # training AUC per fold, same order
    n_splits: int
    n_repeats: int
    seed: int

    @property
    def mean(self) -> float:
        """Mean validation AUC over all folds."""
        return float(self.fold_scores.mean())

    @property
    def fold_std(self) -> float:
        """Std over all folds: how much the score depends on which rows validate."""
        return float(self.fold_scores.std(ddof=1))

    @property
    def repeat_means(self) -> np.ndarray:
        """Mean validation AUC of each repeat (one value per shuffle)."""
        return self.fold_scores.reshape(self.n_repeats, self.n_splits).mean(axis=1)

    @property
    def repeat_std(self) -> float:
        """Std over repeat means: how precise the CV estimate itself is."""
        if self.n_repeats < 2:
            return float("nan")
        return float(self.repeat_means.std(ddof=1))

    @property
    def train_mean(self) -> float:
        """Mean training AUC. A large gap with `mean` signals overfitting."""
        return float(self.train_scores.mean())

    def __str__(self) -> str:
        return (
            f"AUC {self.mean:.4f} (fold std {self.fold_std:.4f}, repeat std {self.repeat_std:.4f}, "
            f"train {self.train_mean:.4f}) [{self.n_splits}-fold x {self.n_repeats}, seed {self.seed}]"
        )


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load the Kaggle files.

    Returns:
        X (250 x 150), y (250,), X_test (19,750 x 150), test_ids (19,750,).
    """
    train = pd.read_csv(config.TRAIN_PATH)
    test = pd.read_csv(config.TEST_PATH)
    X = train.drop(columns=[config.ID_COL, config.TARGET_COL])
    y = train[config.TARGET_COL]
    X_test = test.drop(columns=[config.ID_COL])
    return X, y, X_test, test[config.ID_COL]


def get_cv(
    n_splits: int = config.N_SPLITS,
    n_repeats: int = config.N_REPEATS,
    seed: int = config.SEED,
) -> RepeatedStratifiedKFold:
    """Return the CV splitter. Same arguments always give the same folds."""
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)


def cv_score(
    pipeline: BaseEstimator,
    n_splits: int = config.N_SPLITS,
    n_repeats: int = config.N_REPEATS,
    seed: int = config.SEED,
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
) -> CVResult:
    """Score a pipeline with repeated stratified k-fold AUC.

    Args:
        pipeline: unfitted scikit-learn estimator or Pipeline with `predict_proba`
            or `decision_function`.
        n_splits, n_repeats, seed: CV protocol. Keep the defaults to compare models;
            change n_splits only for experiments on the protocol itself (Extension 3).
        X, y: data to use; defaults to the full training set. Only pass them for a
            deliberate experiment (e.g. the leaky run of Extension 3).

    Returns:
        CVResult with per-fold validation and training AUC and the protocol used.
    """
    if X is None or y is None:
        X, y, _, _ = load_data()
    cv = get_cv(n_splits, n_repeats, seed)
    out = cross_validate(
        pipeline, X, y, cv=cv, scoring="roc_auc", return_train_score=True, n_jobs=-1
    )
    return CVResult(
        fold_scores=out["test_score"],
        train_scores=out["train_score"],
        n_splits=n_splits,
        n_repeats=n_repeats,
        seed=seed,
    )


def compare(a: CVResult, b: CVResult) -> dict[str, float]:
    """Paired, fold-by-fold comparison of B against A.

    Both results must come from the same folds, so each fold's difficulty cancels
    out in the difference. Folds overlap, so the numbers are descriptive, not a test.

    Returns:
        mean_diff (mean of B - A), diff_std, wins_b (folds where B > A), n_folds.

    Raises:
        ValueError: if the two results were not computed with the same protocol.
    """
    protocol_a = (a.n_splits, a.n_repeats, a.seed)
    protocol_b = (b.n_splits, b.n_repeats, b.seed)
    if protocol_a != protocol_b:
        raise ValueError(f"Different CV protocols, cannot pair folds: {protocol_a} vs {protocol_b}")
    diff = b.fold_scores - a.fold_scores
    return {
        "mean_diff": float(diff.mean()),
        "diff_std": float(diff.std(ddof=1)),
        "wins_b": int((diff > 0).sum()),
        "n_folds": int(diff.size),
    }


def make_submission(pipeline: BaseEstimator, name: str) -> Path:
    """Fit the pipeline on all 250 rows and write a Kaggle submission.

    Args:
        pipeline: unfitted estimator (it is cloned, the argument is not modified).
        name: file name without extension, e.g. "logreg_baseline".

    Returns:
        Path of the written CSV (columns id, target; target is a probability).
    """
    # Step 1: fit on the full training set
    X, y, X_test, test_ids = load_data()
    model = clone(pipeline).fit(X, y)

    # Step 2: predict probabilities of class 1 (AUC only uses their order)
    proba = model.predict_proba(X_test)[:, 1]

    # Step 3: write the file and check it against the sample submission ids
    submission = pd.DataFrame({config.ID_COL: test_ids, config.TARGET_COL: proba})
    sample_ids = pd.read_csv(config.SAMPLE_SUBMISSION_PATH)[config.ID_COL]
    if not submission[config.ID_COL].equals(sample_ids):
        raise ValueError("Submission ids do not match sample_submission.csv")
    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    path = config.SUBMISSIONS_DIR / f"{name}.csv"
    submission.to_csv(path, index=False)
    return path
