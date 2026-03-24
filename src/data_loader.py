# ============================================================
# data_loader.py  —  Load, validate, and clean both datasets.
#
# COLUMN PROVENANCE (important for future maintainers):
# ─────────────────────────────────────────────────────
# books_data.csv (Google Books API source):
#   ratingsCount  → Num_Ratings  (count of ratings, NOT an average)
#                   Values range 1–4895; confirmed by max > 5.
#                   Used by MIN_RATINGS_WARM filter and log_ratings_count.
#
# Books_rating.csv (Amazon reviews source, 3M rows):
#   count(review/score) per Title → Num_Ratings (OVERRIDES books_data value)
#   mean(review/score)  per Title → Avg_Rating  (star rating 0–5)
#   std(review/score)   per Title → review_score_std
#   pct review/score==5 per Title → pct_5star
#
# If Books_rating.csv is absent, Num_Ratings falls back to the
# books_data.csv ratingsCount value (still a count, just from a
# different source), and Avg_Rating falls back to 0.0.
# ============================================================

import ast
import os
import pandas as pd
from src.config import (
    WARM_DATA_PATH, COLD_DATA_PATH,
    RATINGS_DATA_PATH, RANDOM_SEED,
)


# ── helpers ──────────────────────────────────────────────────

def _safe_eval_list(value):
    """Parse a stringified list, return empty list on failure."""
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, list) else []
    except Exception:
        return []


def _to_int(series: pd.Series) -> pd.Series:
    """Strip commas / whitespace then cast to int."""
    return series.astype(str).str.replace(",", "").str.strip().astype(float).astype(int)


# ── ratings enrichment (optional) ────────────────────────────

def _load_ratings_agg() -> pd.DataFrame:
    """
    Load Books_rating.csv and aggregate per-book review stats.

    Returns a DataFrame with columns:
        Title, avg_review_score, review_score_std, pct_5star

    Returns an empty DataFrame if the file is not found.
    File is ~3GB — we load only the two columns we need and
    process in 100k-row chunks to stay memory-efficient.

    Expected column names in Books_rating.csv:
        'Title'        — book title (join key)
        'review/score' — individual star rating (1–5)
    """
    if not os.path.exists(RATINGS_DATA_PATH):
        print("  ℹ️  Books_rating.csv not found — avg_review_score will be 0.0")
        print("      To enrich warm data, download it from Kaggle:")
        print("      kaggle datasets download mohamedbakhet/amazon-books-reviews "
              "-f Books_rating.csv --path data\\")
        return pd.DataFrame()

    print(f"  🔹 Loading ratings from {RATINGS_DATA_PATH} (chunked) …")

    # ── detect actual column names (Amazon dataset uses 'review/score')
    sample     = pd.read_csv(RATINGS_DATA_PATH, nrows=1)
    score_col  = None
    title_col  = None
    for col in sample.columns:
        if "score" in col.lower() or "rating" in col.lower():
            score_col = col
        if "title" in col.lower():
            title_col = col

    if score_col is None or title_col is None:
        print(f"  ⚠️  Could not detect title/score columns in ratings file.")
        print(f"      Found columns: {list(sample.columns)}")
        return pd.DataFrame()

    print(f"  ✅ Detected columns: title='{title_col}', score='{score_col}'")

    # ── chunked aggregation — avoids loading 3GB at once
    chunks      = []
    chunk_size  = 100_000
    reader      = pd.read_csv(
        RATINGS_DATA_PATH,
        usecols=[title_col, score_col],
        on_bad_lines="skip",
        chunksize=chunk_size,
    )
    for i, chunk in enumerate(reader):
        chunk[score_col] = pd.to_numeric(chunk[score_col], errors="coerce")
        chunks.append(chunk.dropna(subset=[score_col]))
        if (i + 1) % 10 == 0:
            print(f"    … processed {(i+1)*chunk_size:,} rows", end="\r")

    print(f"\n  ✅ Ratings file fully loaded")
    all_ratings = pd.concat(chunks, ignore_index=True)

    # ── aggregate per book
    # Num_Ratings : count of individual reviews — real popularity proxy
    # Avg_Rating  : mean star score — quality signal (replaces books_data value)
    agg = (
        all_ratings
        .groupby(title_col)[score_col]
        .agg(
            Num_Ratings      = "count",                    # real review count
            Avg_Rating       = "mean",                     # mean star rating 0–5
            review_score_std = "std",
            pct_5star        = lambda x: (x == 5).mean(),
        )
        .reset_index()
        .rename(columns={title_col: "Book"})
    )
    agg["review_score_std"] = agg["review_score_std"].fillna(0.0)
    print(f"  ✅ Ratings aggregated — {len(agg):,} unique books")
    return agg


# ── warm data (existing books with ratings) ──────────────────

def load_warm_data() -> pd.DataFrame:
    df = pd.read_csv(WARM_DATA_PATH, on_bad_lines="skip")
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        "Title"         : "Book",
        "authors"       : "Author",
        "description"   : "Description",
        "categories"    : "Genres",
        "ratingsCount"  : "Num_Ratings",   # COUNT of ratings (confirmed: max=4895)
        "publishedDate" : "Publication_Date",
        "publisher"     : "Publisher",
    })

    for col in ["Book", "Author", "Publisher"]:
        df[col] = df[col].fillna("").astype(str)

    df["Description"] = df["Description"].fillna("").astype(str)

    # Genres
    df["Genres"]      = df["Genres"].fillna("['Unknown']").astype(str)
    df["Genres_list"] = df["Genres"].apply(_safe_eval_list)
    df["Genres_str"]  = df["Genres_list"].apply(lambda x: " ".join(x))

    # Num_Ratings from books_data.csv — used as fallback if Books_rating.csv absent
    df["Num_Ratings"] = pd.to_numeric(
        df["Num_Ratings"].astype(str).str.replace(",", ""),
        errors="coerce",
    ).fillna(0).astype(int)

    # Avg_Rating — books_data.csv has no average rating column.
    # Will be overwritten by Books_rating.csv merge below if available.
    df["Avg_Rating"] = 0.0

    # Publication age
    df["publication_age"] = (
        2025 - pd.to_datetime(df["Publication_Date"], errors="coerce")
        .dt.year.fillna(2020)
    ).clip(0, 200)

    # ── Merge Books_rating.csv aggregation
    # Overwrites both Num_Ratings (now real Amazon review count) and
    # Avg_Rating (now real mean star score) for matched books.
    # Unmatched books keep books_data.csv Num_Ratings and Avg_Rating=0.0.
    ratings_agg = _load_ratings_agg()
    if not ratings_agg.empty:
        df = df.merge(ratings_agg, on="Book", how="left", suffixes=("_gbooks", ""))

        # Num_Ratings: prefer Amazon count (more reliable); fall back to Google Books
        if "Num_Ratings_gbooks" in df.columns:
            df["Num_Ratings"] = df["Num_Ratings"].fillna(df["Num_Ratings_gbooks"])
            df.drop(columns=["Num_Ratings_gbooks"], inplace=True)
        df["Num_Ratings"] = df["Num_Ratings"].fillna(0).astype(int)

        # Avg_Rating: sourced entirely from Amazon reviews (Google Books had none)
        df["Avg_Rating"]       = df["Avg_Rating"].fillna(0.0)
        df["review_score_std"] = df["review_score_std"].fillna(0.0)
        df["pct_5star"]        = df["pct_5star"].fillna(0.0)

        matched = (df["Avg_Rating"] > 0).sum()
        print(f"  ✅ Ratings merged: {matched:,} / {len(df):,} books "
              f"have Avg_Rating ({matched/len(df)*100:.1f}%)")
    else:
        # Graceful fallback — pipeline runs without star rating signal
        df["review_score_std"] = 0.0
        df["pct_5star"]        = 0.0

    # avg_review_score kept as alias so config.py WARM_NUMERIC_COLS still works
    df["avg_review_score"] = df["Avg_Rating"]

    # Drop books with zero ratings — cannot form a meaningful popularity label
    df = df[df["Num_Ratings"] > 0].reset_index(drop=True)

    print(f"✅ Warm data loaded  — {len(df):,} books  "
          f"(Avg_Rating populated: {(df['Avg_Rating'] > 0).sum():,}  |  "
          f"Num_Ratings median: {int(df['Num_Ratings'].median())})")
    return df


# ── cold data (pre/post-release books, no rating history) ────

def load_cold_data() -> pd.DataFrame:
    """
    Load prerelease_data.csv.

    Expected columns (at minimum):
        Book, Author, Description, Genres,
        author_popularity, genre_trend_score,
        preorder_volume, social_media_mentions,
        early_reviews, marketing_spend
    """
    df = pd.read_csv(COLD_DATA_PATH)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    for col in ["Book", "Author", "Description", "Genres"]:
        if col not in df.columns:
            raise ValueError(f"[cold data] missing required column: '{col}'")
        df[col] = df[col].fillna("").astype(str)

    df["Genres_list"] = df["Genres"].apply(_safe_eval_list)
    df["Genres_str"]  = df["Genres_list"].apply(lambda x: " ".join(x))

    cold_numeric = [
        "author_popularity", "genre_trend_score",
        "preorder_volume", "social_media_mentions",
        "early_reviews", "marketing_spend",
    ]
    for col in cold_numeric:
        if col not in df.columns:
            print(f"  ⚠️  '{col}' not found in cold data — filling with 0")
            df[col] = 0
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    print(f"✅ Cold data loaded  — {len(df):,} books")
    return df
