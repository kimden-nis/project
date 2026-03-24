# ============================================================
# explainability.py  —  SHAP values + keyword extraction.
#
# CHANGES vs previous version:
#   extract_keywords() now accepts VOCAB_IDF and applies it as a
#   multiplicative weight on the dimension scores BEFORE ranking.
#
#   WHY THIS FIXES GENERIC KEYWORDS:
#     Previously the top keywords for almost every book were:
#       love, life, world, time, people, great, good, day, man, years
#     These words have high embedding values on early PCA dimensions
#     because they are semantically central to all human language —
#     not because they are meaningful for this specific book.
#
#     IDF weight = log(N / (1 + doc_freq)).
#     A word in 90% of books has IDF ≈ 0.1 → nearly zeroed out.
#     A genre-specific word in 5% of books has IDF ≈ 3.0 → boosted.
#
#   The fix: multiply dim_scores by VOCAB_IDF before argsort.
#   This surfaces distinctive, genre-specific vocabulary instead
#   of universal filler words.
# ============================================================

import numpy as np
import lightgbm as lgb
import shap

from src.config import SHAP_TOP_DIMS, SHAP_TOP_WORDS, MAX_KEYWORDS


# ── compute SHAP values ───────────────────────────────────────

def compute_shap(model: lgb.Booster,
                 X_test: np.ndarray) -> np.ndarray:
    """
    Compute SHAP values for the positive class.
    Returns shape (N, num_features).
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    print(f"✅ SHAP values computed — shape {shap_values.shape}")
    return shap_values


# ── per-book keyword extraction ───────────────────────────────

def extract_keywords(book_local_idx: int,
                     shap_values: np.ndarray,
                     title_emb: np.ndarray,
                     desc_emb: np.ndarray,
                     genre_emb: np.ndarray,
                     real_book_idx: int,
                     VOCAB: list,
                     VOCAB_EMB: np.ndarray,
                     VOCAB_IDF: np.ndarray = None,
                     top_dims: int = SHAP_TOP_DIMS,
                     top_words: int = SHAP_TOP_WORDS) -> list:
    """
    For the book at book_local_idx in the test set, return the
    most influential keywords per SHAP dimension.

    IDF weighting (new):
        dim_scores are multiplied by VOCAB_IDF before ranking.
        This suppresses generic high-frequency words and surfaces
        vocabulary that is both dimensionally relevant AND distinctive
        to a subset of books (not universally common).

    Returns list of dicts:
        embedding_dim, shap_value, direction, segment, keywords
    """
    TITLE_DIM = title_emb.shape[1]
    DESC_DIM  = desc_emb.shape[1]
    GENRE_DIM = genre_emb.shape[1]
    TEXT_DIM  = TITLE_DIM + DESC_DIM + GENRE_DIM

    shap_book = shap_values[book_local_idx]
    shap_text = shap_book[:TEXT_DIM]

    sorted_dims = np.argsort(np.abs(shap_text))[::-1][:top_dims]

    results = []
    for dim in sorted_dims:
        if dim < TITLE_DIM:
            segment = "title"
        elif dim < TITLE_DIM + DESC_DIM:
            segment = "description"
        else:
            segment = "genre"

        vocab_dim  = int(dim) % VOCAB_EMB.shape[1]
        dim_scores = VOCAB_EMB[:, vocab_dim].copy()   # (V,)

        # flip for negative-direction dims so top words drove the decrease
        if shap_text[dim] < 0:
            dim_scores = -dim_scores

        # ── IDF weighting — NEW ──────────────────────────────
        # Multiply by IDF to suppress words appearing in most books.
        # Preserves relative ordering within each frequency tier
        # but demotes near-universal words close to zero.
        if VOCAB_IDF is not None:
            dim_scores = dim_scores * VOCAB_IDF

        top_word_idxs = np.argsort(dim_scores)[::-1][:top_words]
        keywords      = [VOCAB[i] for i in top_word_idxs]

        results.append({
            "embedding_dim" : int(dim),
            "shap_value"    : float(shap_text[dim]),
            "direction"     : "positive" if shap_text[dim] > 0 else "negative",
            "segment"       : segment,
            "keywords"      : keywords,
        })

    return results


# ── human-readable reason sentence ───────────────────────────

def build_reason_text(keyword_data: list,
                      is_popular: bool,
                      max_keywords: int = MAX_KEYWORDS) -> str:
    """Build a short human-readable explanation from keyword_data."""
    if not keyword_data:
        return "No strong textual signals detected."

    sorted_data = sorted(keyword_data, key=lambda x: abs(x["shap_value"]), reverse=True)
    seen        = set()
    ordered_kws = []
    for entry in sorted_data:
        for kw in entry["keywords"]:
            if kw not in seen:
                seen.add(kw)
                ordered_kws.append(kw)
            if len(ordered_kws) == max_keywords:
                break

    verdict = "popular" if is_popular else "not yet popular"
    return (
        f"This book is predicted {verdict} based on strong signals "
        f"related to: {', '.join(ordered_kws)}."
    )


# ── batch generation ─────────────────────────────────────────

def generate_explanations(df_test,
                           shap_values: np.ndarray,
                           test_indices: np.ndarray,
                           title_emb: np.ndarray,
                           desc_emb: np.ndarray,
                           genre_emb: np.ndarray,
                           VOCAB: list,
                           VOCAB_EMB: np.ndarray,
                           y_pred: np.ndarray,
                           VOCAB_IDF: np.ndarray = None) -> tuple:
    """
    Generate reason texts and detailed keyword data for all books
    in the test set.

    Returns
    -------
    reason_texts    : list[str]   — one sentence per book
    keyword_records : list[list]  — raw keyword dicts per book
    """
    reason_texts    = []
    keyword_records = []

    print("🔹 Generating explanations …")
    for local_idx in range(len(df_test)):
        real_idx = test_indices[local_idx]
        kw_data  = extract_keywords(
            local_idx, shap_values,
            title_emb, desc_emb, genre_emb,
            real_idx, VOCAB, VOCAB_EMB,
            VOCAB_IDF=VOCAB_IDF,
        )
        is_pop   = bool(y_pred[local_idx])
        reason   = build_reason_text(kw_data, is_pop)
        reason_texts.append(reason)
        keyword_records.append(kw_data)

        if (local_idx + 1) % 200 == 0 or local_idx == len(df_test) - 1:
            pct = (local_idx + 1) / len(df_test) * 100
            print(f"\r  Progress: {local_idx+1}/{len(df_test)} ({pct:.0f}%)", end="")

    print("\n✅ Explanations complete")
    return reason_texts, keyword_records
