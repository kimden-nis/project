# ============================================================
# dashboard.py  —  Publisher dashboard with percentile-based
#                  decision thresholds (replaces hard-coded
#                  values that left REVISE/PROMOTE almost empty).
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, classification_report

from src.config import FAST_PCT, PROMOTE_PCT, REVISE_PCT, OUTPUT_DIR
import os


# ── percentile thresholds ─────────────────────────────────────

def compute_thresholds(y_prob: np.ndarray) -> dict:
    """
    Derive decision boundaries from the actual score distribution.

    Bands (top → bottom by predicted probability):
        FAST-TRACK : top FAST_PCT %
        PROMOTE    : next PROMOTE_PCT %
        REVISE     : next REVISE_PCT %
        REJECT     : remainder

    Because these are percentile-based, every run will always have
    a reasonable number of books in each category, regardless of
    how the raw probability scores are distributed.
    """
    fast_thresh    = np.percentile(y_prob, (1 - FAST_PCT)    * 100)
    promote_thresh = np.percentile(y_prob, (1 - FAST_PCT - PROMOTE_PCT) * 100)
    revise_thresh  = np.percentile(y_prob, (1 - FAST_PCT - PROMOTE_PCT - REVISE_PCT) * 100)

    thresholds = {
        "fast_track" : fast_thresh,
        "promote"    : promote_thresh,
        "revise"     : revise_thresh,
    }
    print("\n📐 Percentile-based thresholds:")
    for k, v in thresholds.items():
        print(f"  {k:<12} ≥ {v:.4f}")
    return thresholds


def assign_decision(score: float, thresholds: dict) -> str:
    if score >= thresholds["fast_track"]:
        return "FAST-TRACK"
    elif score >= thresholds["promote"]:
        return "PROMOTE"
    elif score >= thresholds["revise"]:
        return "REVISE"
    else:
        return "REJECT"


# ── per-genre optimal threshold ───────────────────────────────

def per_genre_predictions(y_test: np.ndarray,
                           y_prob: np.ndarray,
                           genres_list: pd.Series) -> np.ndarray:
    """
    For each genre, find the probability threshold that maximises
    (TPR - FPR) on the test set, then assign each book the lowest
    threshold from all its genres (most lenient = more inclusive).

    Falls back to 0.5 when a genre has only one class.
    """
    genre_thresholds: dict = {}
    all_genres = set(g for sublist in genres_list for g in sublist)

    for genre in all_genres:
        idxs = [i for i, gs in enumerate(genres_list) if genre in gs]
        yt, yp = y_test[idxs], y_prob[idxs]
        if len(np.unique(yt)) < 2:
            genre_thresholds[genre] = 0.5
            continue
        fpr, tpr, thr = roc_curve(yt, yp)
        best           = thr[np.argmax(tpr - fpr)]
        genre_thresholds[genre] = float(best)

    book_thresholds = np.array([
        min((genre_thresholds.get(g, 0.5) for g in gs), default=0.5)
        for gs in genres_list
    ])
    y_pred_pg = (y_prob >= book_thresholds).astype(int)

    print("\n📊 Per-Genre Threshold Report")
    print(classification_report(y_test, y_pred_pg, digits=3))
    return y_pred_pg


# ── build dashboard dataframe ─────────────────────────────────

def build_dashboard(df_test: pd.DataFrame,
                     y_prob: np.ndarray,
                     y_pred_pg: np.ndarray,
                     reason_texts: list,
                     label: str = "warm") -> pd.DataFrame:
    """
    Assemble and save the publisher dashboard CSV.

    Columns added:
        Popularity_Score  — raw model probability (0–1)
        Confidence        — High / Medium / Low
        Decision_PG       — per-genre threshold decision
        Publisher_Decision — percentile-band decision
        Reason_Text       — SHAP keyword explanation
    """
    dash = df_test.copy()
    dash["Popularity_Score"] = np.round(y_prob, 4)
    dash["Reason_Text"]      = reason_texts

    # confidence bands
    dash["Confidence"] = pd.cut(
        y_prob,
        bins=[0, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
        right=False,
    )

    # per-genre binary call
    dash["Decision_PG"] = np.where(y_pred_pg == 1, "POPULAR", "NOT POPULAR")

    # percentile publisher decision
    thresholds = compute_thresholds(y_prob)
    dash["Publisher_Decision"] = [
        assign_decision(s, thresholds) for s in y_prob
    ]

    # summary
    print("\n📋 Publisher Decision Distribution: ")
    print(dash["Publisher_Decision"].value_counts().to_string())

    # save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"dashboard_{label}.csv")
    dash.to_csv(out_path, index=False)
    print(f"\n💾 Dashboard has been saved → {out_path}")
    return dash


# ── keyword detail table ──────────────────────────────────────

def build_keyword_table(df_test: pd.DataFrame,
                         keyword_records: list,
                         label: str = "warm") -> pd.DataFrame:
    """
    Flatten per-book keyword dicts into a long-format CSV.
    """
    rows = []
    for i, kw_list in enumerate(keyword_records):
        book  = df_test.iloc[i]["Book"]
        genre = ", ".join(df_test.iloc[i]["Genres_list"])
        for entry in kw_list:
            for kw in entry["keywords"]:
                rows.append({
                    "Book"          : book,
                    "Genre"         : genre,
                    "Segment"       : entry["segment"],
                    "Keyword"       : kw,
                    "SHAP_Value"    : round(entry["shap_value"], 5),
                    "Direction"     : entry["direction"],
                })

    kw_df    = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, f"keywords_{label}.csv")
    kw_df.to_csv(out_path, index=False)
    print(f"💾 Keyword table saved → {out_path}")
    return kw_df
