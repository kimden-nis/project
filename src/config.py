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

WARM_DATA_PATH    = os.path.join(DATA_DIR, "books_data.csv")
COLD_DATA_PATH    = os.path.join(DATA_DIR, "prerelease_data_real.csv")
RATINGS_DATA_PATH = os.path.join(DATA_DIR, "Books_rating.csv")

# ── Embedding model ──────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Batch sizes ──────────────────────────────────────────────
EMBED_BATCH_CPU  = 64
EMBED_BATCH_GPU  = 256
VOCAB_BATCH_CPU  = 128
VOCAB_BATCH_GPU  = 512
EMBED_BATCH      = EMBED_BATCH_CPU
VOCAB_BATCH      = VOCAB_BATCH_CPU

# ── PCA dimensionality reduction ─────────────────────────────
PCA_COMPONENTS  = 128

# ── Popularity target ────────────────────────────────────────
POPULARITY_QUANTILE = 0.80
MIN_RATINGS_WARM    = 20

# ── Train / test splits ───────────────────────────────────────
TEST_SIZE   = 0.20     # warm model — random stratified split
RANDOM_SEED = 42

# ── Cold model — temporal split ───────────────────────────────
# WHY TEMPORAL SPLIT (not random):
#   A pre-release prediction model must be evaluated on books
#   that were "in the future" relative to its training data.
#   Random splitting leaks future information — a book from 2020
#   could end up in the training set, teaching the model patterns
#   it couldn't have known at the time of predicting 2015 books.
#
# CUTOFF YEAR = 2013:
#   Train: books published before 2013  (~8,500 books, 82%)
#   Test:  books published 2013+        (~4,000 books, 18%)
#
#   This gives a realistic evaluation: "the model was trained on
#   historical data, now predict which upcoming books will succeed."
#
# ESTIMATED SPLIT SIZES (from pub_year distribution):
#   Cutoff 2013: train=8,545  test=4,025  (18% test) ← chosen
#   Cutoff 2014: train=9,241  test=3,329  (15% test)
#   Cutoff 2015: train=9,904  test=2,666  (12% test)
#
# Books with missing pub_year are assigned to training (conservative).
COLD_CUTOFF_YEAR = 2013

# ── Calibration holdout splits ───────────────────────────────
# 15% of TRAINING data held out before SMOTE for Platt scaling.
CALIBRATION_SPLIT_WARM = 0.15
CALIBRATION_SPLIT_COLD = 0.15

# ── Model persistence ─────────────────────────────────────────
FORCE_RETRAIN = False

# ── LightGBM — WARM ──────────────────────────────────────────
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

# ── LightGBM — COLD ──────────────────────────────────────────
# With temporal split, training set is ~8,500 books (vs 22,431
# before). Slightly more conservative params than warm to account
# for smaller dataset.
LGBM_PARAMS_COLD = {
    "objective"         : "binary",
    "metric"            : "auc",
    "learning_rate"     : 0.05,
    "num_leaves"        : 25,
    "min_child_samples" : 40,
    "reg_alpha"         : 0.2,
    "reg_lambda"        : 1.5,
    "feature_fraction"  : 0.7,
    "bagging_fraction"  : 0.8,
    "bagging_freq"      : 5,
    "verbose"           : -1,
}
LGBM_ROUNDS_COLD     = 500
LGBM_EARLY_STOP_COLD = 50
LGBM_LOG_EVAL_COLD   = 50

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

# Real signals from build_cold_dataset.py
# col name               what it actually measures
# author_popularity    → author's avg ratings before this book
# genre_trend_score    → genre's avg ratings in prior 2 years
# preorder_volume      → review count in first 90 days (launch buzz)
# social_media_mentions→ mean score in first 90 days (quality signal)
# marketing_spend      → publisher's historical avg ratings reach
# early_reviews        → score std deviation in first 90 days
# author_prior_books   → number of prior books by this author
# desc_length          → description character count
# num_genres           → number of genre tags
COLD_NUMERIC_COLS = [
    "author_popularity",
    "genre_trend_score",
    "preorder_volume",
    "social_media_mentions",
    "marketing_spend",
    "early_reviews",
    "author_prior_books",
    "desc_length",
    "num_genres",
]
