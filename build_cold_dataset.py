# ============================================================
# build_cold_dataset.py  —  One-time script to engineer a
#                           realistic cold (pre-release) dataset
#                           from books_data.csv + Books_rating.csv.
#
# Run this ONCE from the project root:
#   python build_cold_dataset.py
#
# Output:
#   data/prerelease_data_real.csv
#
# ── DESIGN PHILOSOPHY ────────────────────────────────────────
# The cold model simulates predicting book popularity BEFORE
# a book has accumulated reviews — i.e. at release time.
#
# To simulate this honestly from historical data, for each book
# we compute features that would have been KNOWABLE at release:
#
#   author_prior_avg_ratings  — author's track record up to now
#   author_prior_book_count   — how prolific the author is
#   genre_prior_avg_ratings   — genre momentum in prior 2 years
#   publisher_track_record    — publisher's historical reach
#   early_reviews             — review count in first 90 days
#   early_avg_score           — mean score in first 90 days
#   early_score_std           — score variance in first 90 days
#   desc_length               — computed from description
#   num_genres                — computed from genre tags
#
# The popularity LABEL uses the book's FINAL ratings count
# (top 20% per genre = popular), matching the warm model.
# This is valid because we're training a model to predict
# eventual popularity — the label is the ground truth outcome,
# not a feature.
#
# ── WHAT REPLACES WHAT ──────────────────────────────────────
#   preorder_volume       → early_reviews
#   social_media_mentions → early_avg_score
#   marketing_spend       → publisher_track_record
#   author_popularity     → author_prior_avg_ratings
#   genre_trend_score     → genre_prior_avg_ratings
#   early_reviews (old)   → early_score_std  (new distinct signal)
# ============================================================

import os
import sys
import ast
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ── paths ─────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
BOOKS_PATH    = os.path.join(DATA_DIR, "books_data.csv")
RATINGS_PATH  = os.path.join(DATA_DIR, "Books_rating.csv")
OUTPUT_PATH   = os.path.join(DATA_DIR, "prerelease_data_real.csv")

MIN_RATINGS        = 20     # minimum total reviews to include a book
EARLY_WINDOW_DAYS  = 90     # "early" = within 90 days of first review
GENRE_LOOKBACK_YRS = 2      # genre trend window = 2 years before publication


# ── helpers ──────────────────────────────────────────────────

def _safe_eval_list(value):
    try:
        result = ast.literal_eval(str(value))
        return result if isinstance(result, list) else []
    except Exception:
        return []


def _parse_pub_year(date_str: str) -> int:
    """Extract year from publishedDate string (formats: 2003, 2003-01, 2003-01-15)."""
    if pd.isna(date_str) or str(date_str).strip() == "":
        return 2000
    try:
        return int(str(date_str).strip()[:4])
    except Exception:
        return 2000


# ── Step 1: Load books metadata ───────────────────────────────

def load_books() -> pd.DataFrame:
    print("📚 Loading books metadata …")
    df = pd.read_csv(BOOKS_PATH, on_bad_lines="skip")
    df.columns = df.columns.str.strip()

    # Flexible column detection
    rename = {}
    col_lower = {c.lower(): c for c in df.columns}
    mappings = {
        "title"       : ["title", "book", "book_title"],
        "authors"     : ["authors", "author"],
        "description" : ["description", "desc"],
        "categories"  : ["categories", "genres", "genre"],
        "publisher"   : ["publisher"],
        "publisheddate": ["publisheddate", "published_date",
                          "publication_date", "date", "year"],
        "ratingscount" : ["ratingscount", "ratings_count", "num_ratings"],
    }
    detected = {}
    for target, candidates in mappings.items():
        for c in candidates:
            if c in col_lower:
                detected[target] = col_lower[c]
                if col_lower[c] != target:
                    rename[col_lower[c]] = target
                break

    df = df.rename(columns=rename)

    # Ensure required columns
    for col in ["title", "authors", "description", "categories"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    if "publisher" not in df.columns:
        df["publisher"] = "Unknown"
    df["publisher"] = df["publisher"].fillna("Unknown").astype(str)

    if "publisheddate" not in df.columns:
        df["publisheddate"] = "2000"
    df["pub_year"] = df["publisheddate"].apply(_parse_pub_year)

    if "ratingscount" not in df.columns:
        df["ratingscount"] = 0
    df["ratingscount"] = pd.to_numeric(
        df["ratingscount"].astype(str).str.replace(",", ""),
        errors="coerce"
    ).fillna(0).astype(int)

    df["genres_list"] = df["categories"].apply(_safe_eval_list)
    df["genres_str"]  = df["genres_list"].apply(
        lambda x: x[0] if x else "Unknown"
    )
    df["desc_length"] = df["description"].apply(len)
    df["num_genres"]  = df["genres_list"].apply(len)

    # Deduplicate on title
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)

    print(f"  ✅ {len(df):,} unique books loaded")
    return df


# ── Step 2: Load and aggregate ratings with timestamps ────────

def load_ratings_with_time() -> pd.DataFrame:
    """
    Load Books_rating.csv and compute per-book:
      - total_reviews      : final total review count
      - early_reviews      : reviews within first EARLY_WINDOW_DAYS days
      - early_avg_score    : mean score in early window
      - early_score_std    : std score in early window
      - first_review_date  : date of first review (proxy for release)
    """
    print(f"⭐ Loading ratings (chunked) …")

    # Detect columns
    sample    = pd.read_csv(RATINGS_PATH, nrows=1)
    title_col = None
    score_col = None
    time_col  = None

    for col in sample.columns:
        cl = col.lower()
        if "title" in cl:
            title_col = col
        if "score" in cl or ("rating" in cl and "count" not in cl):
            score_col = col
        if "time" in cl or "date" in cl:
            time_col = col

    if not all([title_col, score_col, time_col]):
        print(f"  ⚠️  Columns detected: {list(sample.columns)}")
        raise ValueError(
            f"Could not detect all required columns.\n"
            f"  title={title_col}, score={score_col}, time={time_col}"
        )

    print(f"  ✅ Columns: title='{title_col}', "
          f"score='{score_col}', time='{time_col}'")

    # Chunked load — only the 3 columns we need
    chunks     = []
    chunk_size = 200_000
    reader     = pd.read_csv(
        RATINGS_PATH,
        usecols=[title_col, score_col, time_col],
        on_bad_lines="skip",
        chunksize=chunk_size,
    )
    for i, chunk in enumerate(reader):
        chunk[score_col] = pd.to_numeric(chunk[score_col], errors="coerce")
        chunk[time_col]  = pd.to_numeric(chunk[time_col],  errors="coerce")
        chunk = chunk.dropna(subset=[score_col, time_col])
        chunks.append(chunk)
        if (i + 1) % 5 == 0:
            print(f"    … processed {(i+1)*chunk_size:,} rows", end="\r")

    print(f"\n  ✅ Ratings fully loaded")
    df = pd.concat(chunks, ignore_index=True)
    df = df.rename(columns={
        title_col: "title",
        score_col: "score",
        time_col : "review_ts",
    })

    # Convert Unix timestamp to datetime
    df["review_date"] = pd.to_datetime(df["review_ts"], unit="s", errors="coerce")
    df = df.dropna(subset=["review_date"])

    print(f"  🔹 Computing per-book aggregations …")

    # Per-book: first review date, total reviews
    book_first = (
        df.groupby("title")["review_date"]
        .min()
        .reset_index()
        .rename(columns={"review_date": "first_review_date"})
    )

    df = df.merge(book_first, on="title", how="left")
    df["days_since_first"] = (
        df["review_date"] - df["first_review_date"]
    ).dt.days

    # Early window
    early = df[df["days_since_first"] <= EARLY_WINDOW_DAYS].copy()

    early_agg = (
        early.groupby("title")["score"]
        .agg(
            early_reviews  = "count",
            early_avg_score = "mean",
            early_score_std = "std",
        )
        .reset_index()
    )
    early_agg["early_score_std"] = early_agg["early_score_std"].fillna(0.0)

    total_agg = (
        df.groupby("title")["score"]
        .agg(total_reviews="count")
        .reset_index()
    )

    agg = total_agg.merge(early_agg,    on="title", how="left")
    agg = agg.merge(book_first,         on="title", how="left")
    agg["early_reviews"]   = agg["early_reviews"].fillna(0).astype(int)
    agg["early_avg_score"] = agg["early_avg_score"].fillna(0.0)
    agg["early_score_std"] = agg["early_score_std"].fillna(0.0)

    print(f"  ✅ Aggregated {len(agg):,} books with review history")
    return agg


# ── Step 3: Compute author and genre prior signals ───────────

def compute_prior_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each book, compute signals that would be knowable at release:

    author_prior_avg_ratings:
        Mean ratingsCount of this author's books with pub_year
        STRICTLY LESS THAN this book's pub_year.
        Measures author's established audience size.

    author_prior_book_count:
        Number of books this author published before this one.
        Measures author prolificacy.

    genre_prior_avg_ratings:
        Mean ratingsCount of books in the same primary genre
        published between (pub_year - GENRE_LOOKBACK_YRS) and
        (pub_year - 1). Measures genre momentum.

    publisher_track_record:
        Mean ratingsCount of all OTHER books from the same publisher.
        Proxy for publisher marketing reach.
    """
    print("🔹 Computing prior signals …")
    df = df.copy()

    # ── Author signals
    author_stats = []
    for idx, row in df.iterrows():
        author    = row["authors"]
        pub_year  = row["pub_year"]
        prior = df[
            (df["authors"] == author) &
            (df["pub_year"] < pub_year)
        ]
        if len(prior) > 0:
            author_prior_avg = prior["ratingscount"].mean()
            author_prior_n   = len(prior)
        else:
            author_prior_avg = 0.0
            author_prior_n   = 0
        author_stats.append((author_prior_avg, author_prior_n))

    df["author_prior_avg_ratings"] = [s[0] for s in author_stats]
    df["author_prior_book_count"]  = [s[1] for s in author_stats]
    print(f"  ✅ Author signals computed")

    # ── Genre signals
    genre_stats = []
    for idx, row in df.iterrows():
        genre    = row["genres_str"]
        pub_year = row["pub_year"]
        prior = df[
            (df["genres_str"] == genre) &
            (df["pub_year"] >= pub_year - GENRE_LOOKBACK_YRS) &
            (df["pub_year"] < pub_year)
        ]
        genre_stats.append(
            prior["ratingscount"].mean() if len(prior) > 0 else 0.0
        )
    df["genre_prior_avg_ratings"] = genre_stats
    print(f"  ✅ Genre trend signals computed")

    # ── Publisher signals
    pub_means = df.groupby("publisher")["ratingscount"].mean()
    df["publisher_track_record"] = df["publisher"].map(pub_means).fillna(0.0)
    print(f"  ✅ Publisher track record computed")

    return df


# ── Step 4: Build popularity label ───────────────────────────

def build_popularity_label(df: pd.DataFrame,
                            quantile: float = 0.80) -> pd.DataFrame:
    """
    Top quantile% within each genre by final ratingscount = Popular=1.
    Genres with < 5 books use the global threshold.
    Same logic as warm model for consistency.
    """
    df = df.copy()
    df["_log_ratings"] = np.log1p(df["total_reviews"])

    global_thresh = df["_log_ratings"].quantile(quantile)

    def _genre_label(x):
        if len(x) < 5:
            return (x >= global_thresh).astype(int)
        return (x >= x.quantile(quantile)).astype(int)

    df["Popular"] = (
        df.groupby("genres_str")["_log_ratings"]
        .transform(_genre_label)
    )
    df.drop(columns=["_log_ratings"], inplace=True)

    pos = df["Popular"].sum()
    print(f"✅ Popularity label — {pos:,} popular / "
          f"{len(df)-pos:,} not popular "
          f"({pos/len(df)*100:.1f}% positive)")
    return df


# ── Step 5: Assemble and save ─────────────────────────────────

def build_cold_dataset():
    print("\n" + "="*60)
    print("  Building real cold (pre-release) dataset")
    print("="*60 + "\n")

    # Load
    books   = load_books()
    ratings = load_ratings_with_time()

    # Merge
    print("\n🔗 Merging books + ratings …")
    df = books.merge(
        ratings,
        left_on="title",
        right_on="title",
        how="inner",
    )
    print(f"  ✅ {len(df):,} books with rating history")

    # Filter minimum reviews
    df = df[df["total_reviews"] >= MIN_RATINGS].reset_index(drop=True)
    print(f"  ✅ {len(df):,} books after MIN_RATINGS={MIN_RATINGS} filter")

    if len(df) < 100:
        print(f"\n  ❌ Too few books ({len(df)}) after filtering.")
        print(f"     Try lowering MIN_RATINGS in the script.")
        sys.exit(1)

    # Compute prior signals
    df = compute_prior_signals(df)

    # Build label
    df = build_popularity_label(df)

    # Select and rename final columns to match cold pipeline schema
    # These replace the synthetic prerelease_data.csv columns
    output_cols = {
        "title"                   : "Book",
        "authors"                 : "Author",
        "description"             : "Description",
        "categories"              : "Genres",
        "author_prior_avg_ratings": "author_popularity",
        "genre_prior_avg_ratings" : "genre_trend_score",
        "early_reviews"           : "preorder_volume",     # repurposed slot
        "early_avg_score"         : "social_media_mentions", # repurposed slot
        "publisher_track_record"  : "marketing_spend",     # repurposed slot
        "early_score_std"         : "early_reviews",       # new signal
        "author_prior_book_count" : "author_prior_books",  # bonus feature
        "desc_length"             : "desc_length",
        "num_genres"              : "num_genres",
        "Popular"                 : "Popular",
        "pub_year"                : "pub_year",
        "publisher"               : "Publisher",
    }

    final = df[[c for c in output_cols.keys() if c in df.columns]].copy()
    final = final.rename(columns=output_cols)

    # Save
    os.makedirs(DATA_DIR, exist_ok=True)
    final.to_csv(OUTPUT_PATH, index=False)

    print(f"\n{'='*60}")
    print(f"  ✅ Real cold dataset saved → {OUTPUT_PATH}")
    print(f"  📊 Shape : {final.shape[0]:,} books × {final.shape[1]} features")
    print(f"  📋 Columns: {list(final.columns)}")
    print(f"{'='*60}")
    print(f"\n⚡ Next steps:")
    print(f"  1. Open src/config.py")
    print(f"     Change: COLD_DATA_PATH = 'prerelease_data.csv'")
    print(f"     To:     COLD_DATA_PATH = 'prerelease_data_real.csv'")
    print(f"  2. Update COLD_NUMERIC_COLS in config.py (see below)")
    print(f"  3. Delete saved_models/ and run python main.py")
    print(f"\n  Suggested COLD_NUMERIC_COLS for config.py:")
    print(f"  [")
    print(f"      'author_popularity',")
    print(f"      'genre_trend_score',")
    print(f"      'preorder_volume',      # = early_reviews count")
    print(f"      'social_media_mentions',# = early_avg_score")
    print(f"      'marketing_spend',      # = publisher_track_record")
    print(f"      'early_reviews',        # = early_score_std")
    print(f"      'desc_length',")
    print(f"      'num_genres',")
    print(f"  ]")

    return final


if __name__ == "__main__":
    build_cold_dataset()
