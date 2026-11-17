"""Shared settings. Every seed, path and CV setting lives here, nowhere else."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SUBMISSIONS_DIR = ROOT / "submissions"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"

ID_COL = "id"
TARGET_COL = "target"

# Frozen CV protocol (see README): repeated stratified 5-fold, 10 repeats, seed 42.
SEED = 42
N_SPLITS = 5
N_REPEATS = 10
