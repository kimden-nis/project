# ============================================================
# config.py  —  All project-wide constants live here.
# Change things once here; every other module picks it up.
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, "data")
CACHE_DIR       = os.path.join(BASE_DIR, "cached_embeddings")
OUTPUT_DIR      = os.path.join(BASE_DIR, "outputs")
MODEL_DIR       = os.path.join(BASE_DIR, "saved_models")

WARM_DATA_PATH    = os.path.join(DATA_DIR, "goodreads_data.csv")
COLD_DATA_PATH    = os.path.join(DATA_DIR, "prerelease_data.csv")
RATINGS_DATA_PATH = os.path.join(DATA_DIR, "Books_rating.csv")

# ── Embedding model ──────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
EMBED_BATCH     = 64
VOCAB_BATCH     = 128

# ── PCA dimensionality reduction ─────────────────────────────
PCA_COMPONENTS  = 128

# ── Popularity target ────────────────────────────────────────
POPULARITY_QUANTILE = 0.80
MIN_RATINGS_WARM    = 20

# ── Train / test split ───────────────────────────────────────
TEST_SIZE   = 0.20
RANDOM_SEED = 42

# ── Calibration holdout splits ───────────────────────────────
# Fraction of TRAINING data held out BEFORE SMOTE to fit the
# Platt scaling calibrator (logistic regression on raw scores).
#
# WHY SEPARATE VALUES:
#   Warm  (~17,944 train books) — 15% = ~2,691 samples, plenty.
#   Cold  (~272 train books after cal split) — 15% = only 48 samples.
#     48 samples is marginal for logistic regression and wastes
#     precious training data on a 320-book dataset.
#     Reduced to 10% = ~32 samples, still sufficient for 1D
#     logistic regression (Platt scaling only fits 2 parameters).
CALIBRATION_SPLIT_WARM = 0.15
CALIBRATION_SPLIT_COLD = 0.10

# ── Model persistence ─────────────────────────────────────────
# Set FORCE_RETRAIN=True to ignore saved models and retrain.
# IMPORTANT: always delete saved_models/ manually when:
#   - You clear the embedding cache
#   - You change LGBM params
#   - You change calibration settings
FORCE_RETRAIN = False

# ── LightGBM — WARM (large dataset ~18k books) ───────────────
LGBM_PARAMS = {
    "objective"         : "binary",
    "metric"            : "auc",
    "learning_rate"     : 0.05,
    "num_leaves"        : 31,
    "min_child_samples" : 50,
    "reg_alpha"         : 0.1,
    "reg_lambda"        : 1.0,
    "feature_fraction"  : 0.7,
    "bagging_fraction"  : 0.8,
    "bagging_freq"      : 5,
    "verbose"           : -1,
}
LGBM_ROUNDS     = 500
LGBM_EARLY_STOP = 50
LGBM_LOG_EVAL   = 50

# ── LightGBM — COLD (small dataset ~300 books) ───────────────
#
# TUNING HISTORY:
#   Run 1 — warm params:          best iter=5,  CV AUC=0.9632 ± 0.0128
#   Run 2 — aggressive cold:      best iter=14, CV AUC=0.9181 ± 0.0424
#   Run 3 — balanced cold:        best iter=14, CV AUC=0.9348 ± 0.0348
#
# Round 14 at lr=0.02 is equivalent to ~7 rounds at lr=0.05.
# The dataset (300 books post-split) can't sustain more trees
# without overfitting — this is a data size ceiling, not a bug.
# CV AUC of 0.93 on 400 synthetic books is acceptable.
# Calibration is the priority fix, not pushing more tree rounds.
LGBM_PARAMS_COLD = {
    "objective"         : "binary",
    "metric"            : "auc",
    "learning_rate"     : 0.02,
    "num_leaves"        : 15,
    "min_child_samples" : 8,
    "reg_alpha"         : 0.5,
    "reg_lambda"        : 5.0,
    "feature_fraction"  : 0.8,
    "bagging_fraction"  : 0.8,
    "bagging_freq"      : 3,
    "verbose"           : -1,
}
LGBM_ROUNDS_COLD     = 800
LGBM_EARLY_STOP_COLD = 50
LGBM_LOG_EVAL_COLD   = 100

# ── Dashboard thresholds ─────────────────────────────────────
FAST_PCT    = 0.25
PROMOTE_PCT = 0.20
REVISE_PCT  = 0.20

# ── SHAP keyword extraction ──────────────────────────────────
SHAP_TOP_DIMS  = 6
SHAP_TOP_WORDS = 5
MAX_KEYWORDS   = 12

# ── Numeric feature columns ──────────────────────────────────
WARM_NUMERIC_COLS = [
    "num_genres",
    "desc_length",
    "author_num_books",
    "publication_age",
    "title_length",
    "author_avg_rating",
    "log_ratings_count",
    "avg_review_score",
    "author_total_ratings",
]

COLD_NUMERIC_COLS = [
    "author_popularity",
    "genre_trend_score",
    "preorder_volume",
    "social_media_mentions",
    "early_reviews",
    "marketing_spend",
    "desc_length",
    "num_genres",
]
