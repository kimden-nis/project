# ============================================================
# data_loader.py  —  Load, validate, and clean both datasets.
#
# CHANGES vs previous version:
#   load_cold_data() — updated to handle prerelease_data_real.csv:
#     - author_prior_books added to numeric columns
#     - Popular column preserved if already present
#     - pub_year and Publisher handled gracefully
#     - Backwards compatible with synthetic prerelease_data.csv
#
# COLUMN PROVENANCE:
# ──────────────────
# books_data.csv (Google Books API):
#   ratingsCount → Num_Ratings (COUNT, not average)
#   publishedDate → Publication_Date
#
# Books_rating.csv (Amazon reviews, 3M rows):
#   count(review/score) per Title → Num_Ratings (overrides above)
#   mean(review/score)  per Title → Avg_Rating (star rating 0-5)
#
# prerelease_data_real.csv (built by build_cold_dataset.py):
#   author_popularity  → author_prior_avg_ratings
#   genre_trend_score  → genre_prior_avg_ratings
#   preorder_volume    → early_reviews count (first 90 days)
#   social_media_mentions → early_avg_score
#   marketing_spend    → publisher_track_record
#   early_reviews      → early_score_std
#   author_prior_books → author books published before this one
#   Popular            → pre-computed label (top 20% by total_reviews)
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
        result = ast.literal_eval(str(value))
        return result if isinstance(result, list) else []
    except Exception:
        return []


def _detect_column(df: pd.DataFrame, candidates: list):
    """Find first matching column name case-insensitively."""
    col_lower = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        match = col_lower.get(candidate.lower())
        if match is not None:
            return match
    return None


# ── ratings enrichment ────────────────────────────────────────

def _load_ratings_agg() -> pd.DataFrame:
    if not os.path.exists(RATINGS_DATA_PATH):
        print("  ℹ️  Books_rating.csv not found — Avg_Rating will be 0.0")
        return pd.DataFrame()

    print(f"  🔹 Loading ratings from {RATINGS_DATA_PATH} (chunked) …")

    sample    = pd.read_csv(RATINGS_DATA_PATH, nrows=1)
    score_col = None
    title_col = None
    for col in sample.columns:
        if "score" in col.lower() or "rating" in col.lower():
            score_col = col
        if "title" in col.lower():
            title_col = col

    if score_col is None or title_col is None:
        print(f"  ⚠️  Could not detect title/score columns.")
        return pd.DataFrame()

    print(f"  ✅ Detected columns: title='{title_col}', score='{score_col}'")

    chunks    = []
    reader    = pd.read_csv(
        RATINGS_PATH if False else RATINGS_DATA_PATH,
        usecols=[title_col, score_col],
        on_bad_lines="skip",
        chunksize=100_000,
    )
    for i, chunk in enumerate(reader):
        chunk[score_col] = pd.to_numeric(chunk[score_col], errors="coerce")
        chunks.append(chunk.dropna(subset=[score_col]))
        if (i + 1) % 10 == 0:
            print(f"    … processed {(i+1)*100_000:,} rows", end="\r")

    print(f"\n  ✅ Ratings file fully loaded")
    all_ratings = pd.concat(chunks, ignore_index=True)

    agg = (
        all_ratings
        .groupby(title_col)[score_col]
        .agg(
            Num_Ratings      = "count",
            Avg_Rating       = "mean",
            review_score_std = "std",
            pct_5star        = lambda x: (x == 5).mean(),
        )
        .reset_index()
        .rename(columns={title_col: "Book"})
    )
    agg["review_score_std"] = agg["review_score_std"].fillna(0.0)
    print(f"  ✅ Ratings aggregated — {len(agg):,} unique books")
    return agg


# ── warm data ─────────────────────────────────────────────────

def load_warm_data() -> pd.DataFrame:
    df = pd.read_csv(WARM_DATA_PATH, on_bad_lines="skip")
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df.columns = df.columns.str.strip()

    print(f"  📋 CSV columns detected: {list(df.columns)}")

    title_col   = _detect_column(df, ["Title", "title", "Book", "book_title"])
    author_col  = _detect_column(df, ["authors", "Authors", "author", "Author"])
    desc_col    = _detect_column(df, ["description", "Description", "desc"])
    genre_col   = _detect_column(df, ["categories", "Categories", "genres",
                                       "Genres", "genre", "Genre"])
    ratings_col = _detect_column(df, ["ratingsCount", "ratings_count",
                                       "RatingsCount", "Num_Ratings",
                                       "num_ratings", "ratings"])
    date_col    = _detect_column(df, ["publishedDate", "published_date",
                                       "Publication_Date", "publication_date",
                                       "PublishedDate", "date", "year"])
    pub_col     = _detect_column(df, ["publisher", "Publisher"])

    detection = {
        "Title": title_col, "Author": author_col, "Description": desc_col,
        "Genres": genre_col, "Ratings": ratings_col,
        "Date": date_col, "Publisher": pub_col,
    }
    missing = [k for k, v in detection.items() if v is None]
    if missing:
        print(f"  ⚠️  Could not detect: {missing} — filling with defaults")
    print(f"  ✅ Column mapping: { {k:v for k,v in detection.items() if v} }")

    rename_map = {}
    if title_col   and title_col   != "Book":            rename_map[title_col]   = "Book"
    if author_col  and author_col  != "Author":          rename_map[author_col]  = "Author"
    if desc_col    and desc_col    != "Description":     rename_map[desc_col]    = "Description"
    if genre_col   and genre_col   != "Genres":          rename_map[genre_col]   = "Genres"
    if ratings_col and ratings_col != "Num_Ratings":     rename_map[ratings_col] = "Num_Ratings"
    if date_col    and date_col    != "Publication_Date":rename_map[date_col]    = "Publication_Date"
    if pub_col     and pub_col     != "Publisher":       rename_map[pub_col]     = "Publisher"
    if rename_map:
        df = df.rename(columns=rename_map)

    for col in ["Book", "Author", "Publisher"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    if "Description" not in df.columns:
        df["Description"] = ""
    df["Description"] = df["Description"].fillna("").astype(str)

    if "Genres" not in df.columns:
        df["Genres"] = "['Unknown']"
    df["Genres"]      = df["Genres"].fillna("['Unknown']").astype(str)
    df["Genres_list"] = df["Genres"].apply(_safe_eval_list)
    df["Genres_str"]  = df["Genres_list"].apply(lambda x: " ".join(x))

    if "Num_Ratings" not in df.columns:
        df["Num_Ratings"] = 0
    df["Num_Ratings"] = pd.to_numeric(
        df["Num_Ratings"].astype(str).str.replace(",", ""),
        errors="coerce",
    ).fillna(0).astype(int)

    df["Avg_Rating"] = 0.0

    if "Publication_Date" in df.columns:
        df["publication_age"] = (
            2025 - pd.to_datetime(df["Publication_Date"], errors="coerce")
            .dt.year.fillna(2020)
        ).clip(0, 200)
    else:
        df["publication_age"] = 5

    ratings_agg = _load_ratings_agg()
    if not ratings_agg.empty:
        df = df.merge(ratings_agg, on="Book", how="left", suffixes=("_gbooks", ""))

        if "Num_Ratings_gbooks" in df.columns:
            df["Num_Ratings"] = df["Num_Ratings"].fillna(df["Num_Ratings_gbooks"])
            df.drop(columns=["Num_Ratings_gbooks"], inplace=True)
        df["Num_Ratings"]      = df["Num_Ratings"].fillna(0).astype(int)
        df["Avg_Rating"]       = df["Avg_Rating"].fillna(0.0)
        df["review_score_std"] = df.get("review_score_std", pd.Series(0.0, index=df.index)).fillna(0.0)
        df["pct_5star"]        = df.get("pct_5star",        pd.Series(0.0, index=df.index)).fillna(0.0)

        matched = (df["Avg_Rating"] > 0).sum()
        print(f"  ✅ Ratings merged: {matched:,} / {len(df):,} books "
              f"have Avg_Rating ({matched/len(df)*100:.1f}%)")
    else:
        df["review_score_std"] = 0.0
        df["pct_5star"]        = 0.0

    df["avg_review_score"] = df["Avg_Rating"]
    df = df[df["Num_Ratings"] > 0].reset_index(drop=True)

    print(f"✅ Warm data loaded  — {len(df):,} books  "
          f"(Avg_Rating populated: {(df['Avg_Rating'] > 0).sum():,}  |  "
          f"Num_Ratings median: {int(df['Num_Ratings'].median())})")
    return df


# ── cold data ─────────────────────────────────────────────────

def load_cold_data() -> pd.DataFrame:
    """
    Load cold (pre-release) dataset.

    Supports two formats:
      1. prerelease_data_real.csv (built by build_cold_dataset.py)
         Has pre-computed Popular label and real derived features.
      2. prerelease_data.csv (legacy synthetic data)
         No Popular label — will be computed by feature_engineering.

    Both formats require: Book, Author, Description, Genres.
    """
    df = pd.read_csv(COLD_DATA_PATH)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # ── required text columns
    for col in ["Book", "Author", "Description", "Genres"]:
        if col not in df.columns:
            raise ValueError(f"[cold data] missing required column: '{col}'")
        df[col] = df[col].fillna("").astype(str)

    df["Genres_list"] = df["Genres"].apply(_safe_eval_list)
    df["Genres_str"]  = df["Genres_list"].apply(lambda x: " ".join(x))

    # ── numeric cold signals (real or synthetic)
    cold_numeric = [
        "author_popularity", "genre_trend_score",
        "preorder_volume", "social_media_mentions",
        "marketing_spend", "early_reviews",
    ]
    for col in cold_numeric:
        if col not in df.columns:
            print(f"  ⚠️  '{col}' not found — filling with 0")
            df[col] = 0
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ── author_prior_books — new signal in real cold dataset
    if "author_prior_books" in df.columns:
        df["author_prior_books"] = pd.to_numeric(
            df["author_prior_books"], errors="coerce"
        ).fillna(0).astype(int)
    else:
        df["author_prior_books"] = 0

    # ── pre-computed label — preserve if present
    if "Popular" in df.columns:
        df["Popular"] = pd.to_numeric(df["Popular"], errors="coerce").fillna(0).astype(int)
        print(f"  ✅ Pre-computed Popular label found — "
              f"{df['Popular'].sum():,} popular / "
              f"{(df['Popular']==0).sum():,} not popular")

    # ── optional metadata columns
    if "pub_year" in df.columns:
        df["pub_year"] = pd.to_numeric(df["pub_year"], errors="coerce").fillna(2020).astype(int)
        df["publication_age"] = (2025 - df["pub_year"]).clip(0, 200)
    else:
        df["publication_age"] = 5

    if "Publisher" not in df.columns:
        df["Publisher"] = "Unknown"

    print(f"✅ Cold data loaded  — {len(df):,} books")
    return df
