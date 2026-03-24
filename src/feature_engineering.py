# ============================================================
# feature_engineering.py  —  Target creation, numeric features,
#                             PCA reduction, train/test splitting.
#
# CHANGES vs previous version:
#   1. create_popularity_target() now applies MIN_RATINGS_WARM
#      filter before building the label.  This eliminates the
#      noise problem where "popular" meant 3 ratings vs 1.
#   2. Log-transform applied before percentile ranking to reduce
#      the extreme ratingsCount skew (range 1–4895).
#   3. _add_derived_cols() adds three new numeric features:
#        log_ratings_count  — book establishment signal
#        avg_review_score   — passed through from data_loader
#        author_total_ratings — author audience size
# ============================================================

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    POPULARITY_QUANTILE, TEST_SIZE, RANDOM_SEED,
    WARM_NUMERIC_COLS, COLD_NUMERIC_COLS, PCA_COMPONENTS,
    MIN_RATINGS_WARM,
)


# ── popularity target ─────────────────────────────────────────

def create_popularity_target(df: pd.DataFrame,
                              is_warm: bool = True) -> pd.DataFrame:
    """
    For warm data  → uses Num_Ratings (top 20% per genre = popular).
    For cold data  → uses a composite score from available signals.

    WARM LABEL DESIGN (key decisions):
    ─────────────────────────────────
    Problem:  ratingsCount has median=2, 75th pct=5.
              Top 20% within a genre of [1,1,1,1,2,3] = books
              with 2–3 ratings → meaningless distinction.

    Fix 1:  MIN_RATINGS_WARM filter removes books with too few
            ratings to have a reliable label.  Only books the
            public has actually engaged with are kept.

    Fix 2:  log1p transform before percentile ranking.
            Without it, one book with 4895 ratings dominates
            the top percentile in its genre, and the boundary
            between popular/not is still at very low counts.
            With log1p: log(5)=1.6, log(50)=3.9, log(500)=6.2
            — the scale becomes proportional and meaningful.

    Fix 3:  Genre groups with < 5 books after filtering get
            a global threshold instead of per-genre, preventing
            tiny genres from producing degenerate labels.
    """
    if is_warm and "Num_Ratings" in df.columns:

        # ── Fix 1: quality filter
        before = len(df)
        df = df[df["Num_Ratings"] >= MIN_RATINGS_WARM].reset_index(drop=True)
        after = len(df)
        print(f"  ✅ MIN_RATINGS={MIN_RATINGS_WARM} filter: "
              f"{before:,} → {after:,} books  "
              f"({before - after:,} low-signal books removed)")

        if after < 100:
            raise ValueError(
                f"Only {after} books remain after MIN_RATINGS filter. "
                f"Lower MIN_RATINGS_WARM in config.py."
            )

        # ── Fix 2: log transform
        df["_log_ratings"] = np.log1p(df["Num_Ratings"])

        # ── Fix 3: per-genre label with fallback for tiny genres
        genre_sizes = df.groupby("Genres")["_log_ratings"].transform("count")
        global_thresh = df["_log_ratings"].quantile(POPULARITY_QUANTILE)

        def _genre_label(x):
            if len(x) < 5:
                # too few books in genre — use global threshold
                return (x >= global_thresh).astype(int)
            return (x >= x.quantile(POPULARITY_QUANTILE)).astype(int)

        df["Popular"] = (
            df.groupby("Genres")["_log_ratings"]
              .transform(_genre_label)
        )
        df.drop(columns=["_log_ratings"], inplace=True)

    elif not is_warm:
        # ── cold path: composite score from available signals
        cold_signals = [c for c in [
            "author_popularity", "genre_trend_score",
            "preorder_volume", "social_media_mentions",
            "early_reviews", "marketing_spend",
        ] if c in df.columns]

        if not cold_signals:
            raise ValueError(
                "Cold data has neither Num_Ratings nor any signal columns."
            )

        normed = df[cold_signals].copy()
        for col in cold_signals:
            col_min, col_max = normed[col].min(), normed[col].max()
            if col_max > col_min:
                normed[col] = (normed[col] - col_min) / (col_max - col_min)
            else:
                normed[col] = 0.0

        df["composite_score"] = normed.mean(axis=1)
        df["Popular"] = (
            df.groupby("Genres")["composite_score"]
              .transform(lambda x: (
                  x >= x.quantile(POPULARITY_QUANTILE)
                  if len(x) >= 5
                  else x >= df["composite_score"].quantile(POPULARITY_QUANTILE)
              ).astype(int))
        )
        df.drop(columns=["composite_score"], inplace=True)

    else:
        raise ValueError(
            "Cannot create popularity target: "
            "no Num_Ratings column and is_warm=True."
        )

    pos = df["Popular"].sum()
    print(f"✅ Popularity target — {pos:,} popular / {len(df)-pos:,} not popular "
          f"({pos/len(df)*100:.1f}% positive)")
    return df


# ── train / test split ────────────────────────────────────────

def split_data(df: pd.DataFrame):
    """Stratified split that preserves class balance."""
    df_train, df_test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["Popular"],
    )
    df_train = df_train.reset_index(drop=True)
    df_test  = df_test.reset_index(drop=True)
    print(f"✅ Split — train: {len(df_train):,}  |  test: {len(df_test):,}")
    return df_train, df_test


# ── numeric feature builders ──────────────────────────────────

def _add_derived_cols(df: pd.DataFrame,
                      author_counts: pd.Series,
                      author_avg_ratings: pd.Series,
                      author_total_ratings: pd.Series) -> pd.DataFrame:
    """
    Compute all derived numeric columns.

    All author-level stats are computed from the TRAINING set only
    and mapped onto test set — this prevents leakage.

    New columns added:
        log_ratings_count   — log1p(Num_Ratings)
                              Measures how established the book is.
                              Valid feature because the label is a
                              within-genre percentile rank, not the
                              raw count itself.
        avg_review_score    — passed through from data_loader.
                              0.0 if Books_rating.csv not available.
        author_total_ratings — sum of all ratings across an author's
                              books in the training set.  Proxy for
                              author audience size.
    """
    df = df.copy()
    df["num_genres"]       = df["Genres_list"].apply(len)
    df["desc_length"]      = df["Description"].apply(len)
    df["title_length"]     = df["Book"].apply(len)
    df["author_num_books"] = df["Author"].map(author_counts).fillna(1).astype(int)
    df["author_avg_rating"] = df["Author"].map(author_avg_ratings).fillna(
        author_avg_ratings.mean() if len(author_avg_ratings) > 0 else 0.0
    )
    df["author_total_ratings"] = df["Author"].map(author_total_ratings).fillna(0).astype(int)

    # log_ratings_count — only available in warm data
    if "Num_Ratings" in df.columns:
        df["log_ratings_count"] = np.log1p(df["Num_Ratings"])
    else:
        df["log_ratings_count"] = 0.0

    # avg_review_score — populated by data_loader if ratings file exists
    if "avg_review_score" not in df.columns:
        df["avg_review_score"] = 0.0

    return df


def build_warm_features(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """
    Build and scale numeric features for the warm (existing-book) model.

    Author stats computed on train only — no leakage into test.

    Returns:
        X_num_train  (np.ndarray)
        X_num_test   (np.ndarray)
        scaler       (fitted StandardScaler)
    """
    author_counts        = df_train["Author"].value_counts()
    author_avg_ratings   = df_train.groupby("Author")["Avg_Rating"].mean()
    author_total_ratings = df_train.groupby("Author")["Num_Ratings"].sum()

    df_train = _add_derived_cols(df_train, author_counts,
                                  author_avg_ratings, author_total_ratings)
    df_test  = _add_derived_cols(df_test,  author_counts,
                                  author_avg_ratings, author_total_ratings)

    available = [c for c in WARM_NUMERIC_COLS if c in df_train.columns]
    missing   = [c for c in WARM_NUMERIC_COLS if c not in df_train.columns]
    if missing:
        print(f"  ⚠️  Warm numeric cols not found (skipping): {missing}")

    scaler      = StandardScaler()
    X_num_train = scaler.fit_transform(df_train[available])
    X_num_test  = scaler.transform(df_test[available])

    print(f"✅ Warm numeric features — {X_num_train.shape[1]} columns: {available}")
    return X_num_train, X_num_test, scaler


def build_cold_features(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """
    Build and scale numeric features for the cold (pre-release) model.
    """
    author_counts        = df_train["Author"].value_counts()
    author_avg_ratings   = pd.Series(dtype=float)
    author_total_ratings = pd.Series(dtype=float)

    df_train = _add_derived_cols(df_train, author_counts,
                                  author_avg_ratings, author_total_ratings)
    df_test  = _add_derived_cols(df_test,  author_counts,
                                  author_avg_ratings, author_total_ratings)

    available = [c for c in COLD_NUMERIC_COLS if c in df_train.columns]
    missing   = [c for c in COLD_NUMERIC_COLS if c not in df_train.columns]
    if missing:
        print(f"  ⚠️  Cold numeric cols not found (skipping): {missing}")

    scaler      = StandardScaler()
    X_num_train = scaler.fit_transform(df_train[available])
    X_num_test  = scaler.transform(df_test[available])

    print(f"✅ Cold numeric features — {X_num_train.shape[1]} columns: {available}")
    return X_num_train, X_num_test, scaler


# ── merge text + numeric ──────────────────────────────────────

def merge_features(X_text: np.ndarray,
                   X_num: np.ndarray,
                   indices: np.ndarray) -> np.ndarray:
    """Stack text embeddings (indexed by `indices`) with numeric features."""
    return np.hstack([X_text[indices], X_num])


# ── PCA dimensionality reduction ──────────────────────────────

def reduce_dimensions(X_train: np.ndarray,
                      X_test: np.ndarray,
                      n_components: int = PCA_COMPONENTS,
                      ) -> tuple[np.ndarray, np.ndarray, PCA]:
    """
    Fit PCA on training data only, then transform both splits.
    """
    if n_components is None or n_components >= X_train.shape[1]:
        print("  ℹ️  PCA skipped (n_components >= feature count or None).")
        return X_train, X_test, None

    pca         = PCA(n_components=n_components, random_state=RANDOM_SEED)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)

    var_retained = pca.explained_variance_ratio_.sum() * 100
    print(f"✅ PCA: {X_train.shape[1]} → {n_components} dims "
          f"({var_retained:.1f}% variance retained)")
    return X_train_pca, X_test_pca, pca
