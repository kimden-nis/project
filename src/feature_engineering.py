# ============================================================
# feature_engineering.py  —  Target creation, numeric features,
#                             PCA reduction, train/test splitting.
#
# CHANGES vs previous version:
#   split_data_temporal() added for cold pipeline.
#
#   WHY TEMPORAL SPLIT FOR COLD:
#     Random splitting leaks future information into training.
#     A book published in 2020 could appear in the training set,
#     teaching the model patterns it couldn't have known when
#     predicting a 2015 book at release time.
#
#     Temporal split: train = pub_year < COLD_CUTOFF_YEAR
#                     test  = pub_year >= COLD_CUTOFF_YEAR
#
#     This mirrors real publisher use: the model is trained on
#     historical books and asked to predict upcoming releases.
# ============================================================

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    POPULARITY_QUANTILE, TEST_SIZE, RANDOM_SEED,
    WARM_NUMERIC_COLS, COLD_NUMERIC_COLS, PCA_COMPONENTS,
    MIN_RATINGS_WARM, COLD_CUTOFF_YEAR,
)


# ── popularity target ─────────────────────────────────────────

def create_popularity_target(df: pd.DataFrame,
                              is_warm: bool = True) -> pd.DataFrame:
    """
    Warm:  filter by MIN_RATINGS, log-transform, per-genre percentile.
    Cold:  use pre-computed Popular label (from build_cold_dataset.py)
           or fall back to composite score for synthetic data.
    """
    if is_warm and "Num_Ratings" in df.columns:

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

        df["_log_ratings"] = np.log1p(df["Num_Ratings"])
        global_thresh = df["_log_ratings"].quantile(POPULARITY_QUANTILE)

        def _genre_label(x):
            if len(x) < 5:
                return (x >= global_thresh).astype(int)
            return (x >= x.quantile(POPULARITY_QUANTILE)).astype(int)

        df["Popular"] = (
            df.groupby("Genres")["_log_ratings"]
              .transform(_genre_label)
        )
        df.drop(columns=["_log_ratings"], inplace=True)

    elif not is_warm:

        if "Popular" in df.columns:
            # Pre-computed by build_cold_dataset.py — use directly
            print(f"  ✅ Using pre-computed Popular label "
                  f"(from build_cold_dataset.py)")
        else:
            # Fallback: composite score for synthetic data
            print(f"  ℹ️  No pre-computed label — deriving from composite score")
            cold_signals = [c for c in [
                "author_popularity", "genre_trend_score",
                "preorder_volume", "social_media_mentions",
                "early_reviews", "marketing_spend",
            ] if c in df.columns]

            if not cold_signals:
                raise ValueError(
                    "Cold data has no Popular column and no signal columns."
                )

            normed = df[cold_signals].copy()
            for col in cold_signals:
                col_min, col_max = normed[col].min(), normed[col].max()
                normed[col] = (
                    (normed[col] - col_min) / (col_max - col_min)
                    if col_max > col_min else 0.0
                )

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
    print(f"✅ Popularity target — {pos:,} popular / "
          f"{len(df)-pos:,} not popular "
          f"({pos/len(df)*100:.1f}% positive)")
    return df


# ── random stratified split (warm) ───────────────────────────

def split_data(df: pd.DataFrame):
    """Stratified random split for warm pipeline."""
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


# ── temporal split (cold) ─────────────────────────────────────

def split_data_temporal(df: pd.DataFrame,
                         cutoff_year: int = COLD_CUTOFF_YEAR):
    """
    Time-based train/test split for the cold pipeline.

    Train: books with pub_year < cutoff_year
    Test:  books with pub_year >= cutoff_year

    WHY THIS IS CORRECT FOR PRE-RELEASE PREDICTION:
      The model must only be trained on information available
      BEFORE the test book's release. Random splitting would
      allow 2020 books to train the model used to evaluate 2015
      books — this is temporal leakage that inflates test AUC.

      With temporal split, the evaluation question becomes:
      "Given patterns in books released before {cutoff_year},
       can the model predict which {cutoff_year}+ books succeed?"
      This is exactly the real publisher use case.

    FALLBACK:
      Books with missing pub_year are assigned to training
      (conservative — avoids leaking future unknown books into test).
      If test set would be < 500 books, warns and falls back to
      random split to prevent evaluation on too few samples.
    """
    if "pub_year" not in df.columns:
        print(f"  ⚠️  pub_year column not found — falling back to random split")
        return split_data(df)

    # Books with missing year go to training (conservative)
    df = df.copy()
    df["pub_year"] = pd.to_numeric(df["pub_year"], errors="coerce").fillna(0)

    train_mask = df["pub_year"] < cutoff_year
    test_mask  = df["pub_year"] >= cutoff_year

    # Sanity check — missing-year books go to train
    no_year = df["pub_year"] == 0
    train_mask = train_mask | no_year
    test_mask  = test_mask & ~no_year

    df_train = df[train_mask].reset_index(drop=True)
    df_test  = df[test_mask].reset_index(drop=True)

    # Guard: if test is too small, fall back to random
    if len(df_test) < 500:
        print(f"  ⚠️  Temporal split gives only {len(df_test):,} test books "
              f"(cutoff={cutoff_year}) — falling back to random split")
        return split_data(df)

    # Guard: if either split has only one class, fall back to random
    if df_train["Popular"].nunique() < 2 or df_test["Popular"].nunique() < 2:
        print(f"  ⚠️  Temporal split produced single-class partition "
              f"— falling back to random split")
        return split_data(df)

    train_pos = df_train["Popular"].mean() * 100
    test_pos  = df_test["Popular"].mean()  * 100
    print(f"✅ Temporal split (cutoff={cutoff_year}):")
    print(f"   Train: {len(df_train):,} books  "
          f"(pub_year < {cutoff_year})  {train_pos:.1f}% popular")
    print(f"   Test:  {len(df_test):,} books  "
          f"(pub_year ≥ {cutoff_year})  {test_pos:.1f}% popular")

    return df_train, df_test


# ── numeric feature builders ──────────────────────────────────

def _add_derived_cols(df: pd.DataFrame,
                      author_counts: pd.Series,
                      author_avg_ratings: pd.Series,
                      author_total_ratings: pd.Series) -> pd.DataFrame:
    """
    Compute derived numeric columns.
    Author-level stats computed from training set only — no leakage.
    """
    df = df.copy()
    df["num_genres"]       = df["Genres_list"].apply(len)
    df["desc_length"]      = df["Description"].apply(len)
    df["title_length"]     = df["Book"].apply(len)
    df["author_num_books"] = df["Author"].map(author_counts).fillna(1).astype(int)
    df["author_avg_rating"] = df["Author"].map(author_avg_ratings).fillna(
        author_avg_ratings.mean() if len(author_avg_ratings) > 0 else 0.0
    )
    df["author_total_ratings"] = (
        df["Author"].map(author_total_ratings).fillna(0).astype(int)
    )

    if "Num_Ratings" in df.columns:
        df["log_ratings_count"] = np.log1p(df["Num_Ratings"])
    else:
        df["log_ratings_count"] = 0.0

    if "avg_review_score" not in df.columns:
        df["avg_review_score"] = 0.0

    return df


def build_warm_features(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """Build and scale numeric features for the warm model."""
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
    Build and scale numeric features for the cold model.
    All COLD_NUMERIC_COLS are pre-computed by build_cold_dataset.py.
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
    return np.hstack([X_text[indices], X_num])


# ── PCA dimensionality reduction ──────────────────────────────

def reduce_dimensions(X_train: np.ndarray,
                      X_test: np.ndarray,
                      n_components: int = PCA_COMPONENTS) -> tuple:
    if n_components is None or n_components >= X_train.shape[1]:
        print("  ℹ️  PCA skipped.")
        return X_train, X_test, None

    pca         = PCA(n_components=n_components, random_state=RANDOM_SEED)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)

    var_retained = pca.explained_variance_ratio_.sum() * 100
    print(f"✅ PCA: {X_train.shape[1]} → {n_components} dims "
          f"({var_retained:.1f}% variance retained)")
    return X_train_pca, X_test_pca, pca
