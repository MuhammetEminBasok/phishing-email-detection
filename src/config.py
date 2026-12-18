"""Central configuration: every setting that affects the experiment lives here."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "Phishing_Email.csv"
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS_DIR = RESULTS / "models"

TEXT_COL = "Email Text"
LABEL_COL = "Email Type"
LABEL_MAP = {"Safe Email": 0, "Phishing Email": 1}   # 1 = phishing (positive class)
CLASS_NAMES = ["Safe", "Phishing"]

# ---------------- data preparation ----------------
SEED = 42                     # split seed and base seed for everything
MAX_CHARS = 100_000           # texts longer than this are malformed/outliers -> removed
MIN_CHARS = 5                 # texts shorter than this (after cleaning) are removed
NEAR_DUP_THRESHOLD = 0.90     # cosine similarity >= this -> near-duplicate group
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# ---------------- TF-IDF (fitted on TRAIN only) ----------------
TFIDF_PARAMS = dict(
    max_features=20_000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    dtype=np.float32,
)

# ---------------- Logistic Regression ----------------
LR_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]   # selected on the validation set
LR_MAX_ITER = 2000

# ---------------- MLPs (Keras) ----------------
MLP_CONFIGS = {
    "Shallow MLP (128-64)": [128, 64],
    "Deep MLP (128-64-32)": [128, 64, 32],
}
DROPOUT = 0.3
LEARNING_RATE = 1e-4            # default; final value chosen on validation from MLP_LR_GRID
MLP_LR_GRID = [1e-3, 3e-4, 1e-4]
BATCH_SIZE = 64
MAX_EPOCHS = 50
PATIENCE = 3                 # early stopping on validation loss
MLP_SEEDS = [42, 7, 123, 2024, 31337]   # each MLP trained 5x -> mean +/- std

# Class imbalance (raw ~61/39, after cleaning ~67% safe / 33% phishing): balanced class weights for ALL models
USE_CLASS_WEIGHTS = True

THRESHOLD = 0.5              # default decision threshold

