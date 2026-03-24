# ============================================================
# embeddings.py  —  Sentence-transformer embeddings with
#                   disk caching, metadata validation, and
#                   IDF-weighted vocabulary index.
#
# CHANGES vs previous version:
#   _encode_cached() now writes and validates a JSON sidecar
#   file alongside every .npy cache.
#
#   The sidecar stores:
#     n_rows     — number of rows in the embedding matrix
#     fingerprint — SHA-256 of the first 20 texts (order + content)
#     timestamp  — when the cache was built
#     source     — human-readable label (e.g. "warm/title")
#
#   On every load the cache is validated against the CURRENT df:
#     1. Row count must match len(df)
#     2. Fingerprint must match hash of current first-20 texts
#
#   If either check fails the stale cache is deleted and
#   recomputed automatically — no manual file deletion needed.
#
#   WHY THIS MATTERS:
#     Previously the pipeline silently used a (49,752, 768) cache
#     for a 22,431-book dataset, giving every book the embedding
#     of a completely different book. The model achieved 0.98 AUC
#     purely on numeric features while text features were noise.
#     This validation makes that class of bug impossible.
# ============================================================

import os
import re
import json
import hashlib
import numpy as np
import pandas as pd
from datetime import datetime
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL, CACHE_DIR,
    EMBED_BATCH, VOCAB_BATCH,
)

try:
    from nltk.corpus import stopwords
    _EN_STOP = set(stopwords.words("english"))
    _AR_STOP = set(stopwords.words("arabic"))
except Exception:
    _EN_STOP, _AR_STOP = set(), set()

_STOPWORDS = _EN_STOP | _AR_STOP


# ── load model ────────────────────────────────────────────────

def load_embedding_model() -> SentenceTransformer:
    print(f"🔹 Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("✅ Embedding model ready")
    return model


# ── cache metadata helpers ────────────────────────────────────

def _meta_path(cache_path: str) -> str:
    """Return the sidecar JSON path for a given .npy cache file."""
    return cache_path.replace(".npy", "_meta.json")


def _fingerprint(texts: list, n: int = 20) -> str:
    """
    SHA-256 of the first `n` texts joined with a null separator.
    Detects both content changes and reordering.
    """
    sample = "\x00".join(texts[:n])
    return hashlib.sha256(sample.encode("utf-8")).hexdigest()


def _save_meta(cache_path: str, texts: list, label: str) -> None:
    """Write a sidecar JSON file recording cache provenance."""
    meta = {
        "n_rows"      : len(texts),
        "fingerprint" : _fingerprint(texts),
        "source"      : label,
        "timestamp"   : datetime.now().isoformat(timespec="seconds"),
    }
    with open(_meta_path(cache_path), "w") as f:
        json.dump(meta, f, indent=2)


def _validate_cache(cache_path: str, texts: list) -> bool:
    """
    Return True if the cached .npy is valid for the current `texts`.

    Checks:
      1. Both .npy and _meta.json exist.
      2. Row count matches len(texts).
      3. Fingerprint of first-20 texts matches.

    Any failure returns False — caller will delete and recompute.
    """
    meta_file = _meta_path(cache_path)

    # ── file existence
    if not os.path.exists(cache_path) or not os.path.exists(meta_file):
        return False

    # ── load metadata
    try:
        with open(meta_file) as f:
            meta = json.load(f)
    except Exception:
        return False

    # ── row count
    if meta.get("n_rows") != len(texts):
        print(f"  ⚠️  Cache row count mismatch: "
              f"cached={meta.get('n_rows'):,}  current={len(texts):,}")
        return False

    # ── fingerprint (order + content of first 20 texts)
    if meta.get("fingerprint") != _fingerprint(texts):
        print(f"  ⚠️  Cache fingerprint mismatch — book order or content changed.")
        return False

    return True


def _invalidate_cache(cache_path: str) -> None:
    """Delete a stale cache file and its sidecar."""
    for path in [cache_path, _meta_path(cache_path)]:
        if os.path.exists(path):
            os.remove(path)


# ── encode with validated cache ───────────────────────────────

def _encode_cached(texts: list,
                   cache_path: str,
                   model: SentenceTransformer,
                   label: str) -> np.ndarray:
    """
    Load embeddings from cache if valid, otherwise recompute.

    Validation checks row count AND a fingerprint of the first
    20 texts — catches both size mismatches and order changes.
    """
    if _validate_cache(cache_path, texts):
        emb = np.load(cache_path)
        print(f"  ✅ Loaded cached {label} embeddings  "
              f"({emb.shape})  [validated ✓]")
        return emb

    # Cache missing, stale, or failed validation — recompute
    if os.path.exists(cache_path):
        print(f"  🔄 Stale cache detected for {label} — recomputing …")
        _invalidate_cache(cache_path)
    else:
        print(f"  🔹 Computing {label} embeddings …")

    emb = model.encode(
        texts,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    np.save(cache_path, emb)
    _save_meta(cache_path, texts, label)
    print(f"  ✅ Saved {label} embeddings to cache  ({emb.shape})")
    return emb


# ── main embedding function ───────────────────────────────────

def compute_embeddings(df: pd.DataFrame,
                       model: SentenceTransformer,
                       prefix: str = "warm"):
    """
    Compute (or load from validated cache) title, description,
    and genre embeddings for every row in `df`.

    Returns
    -------
    X_text    : (N, 3*D) stacked embedding matrix
    title_emb : (N, D)
    desc_emb  : (N, D)
    genre_emb : (N, D)
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    title_emb = _encode_cached(
        df["Book"].tolist(),
        os.path.join(CACHE_DIR, f"{prefix}_title.npy"),
        model, f"{prefix}/title",
    )
    desc_emb = _encode_cached(
        df["Description"].tolist(),
        os.path.join(CACHE_DIR, f"{prefix}_desc.npy"),
        model, f"{prefix}/description",
    )
    genre_emb = _encode_cached(
        df["Genres_str"].tolist(),
        os.path.join(CACHE_DIR, f"{prefix}_genre.npy"),
        model, f"{prefix}/genre",
    )

    X_text = np.hstack([title_emb, desc_emb, genre_emb])
    print(f"✅ Text feature matrix — shape {X_text.shape}")
    return X_text, title_emb, desc_emb, genre_emb


# ── vocabulary index with IDF ─────────────────────────────────

def build_vocabulary(df: pd.DataFrame,
                     model: SentenceTransformer):
    """
    Build a vocabulary of meaningful words, pre-compute embeddings,
    and compute IDF weights for distinctive keyword extraction.

    IDF = log(N / (1 + doc_freq))
    High-IDF words are rare and genre-specific.
    Low-IDF words appear in almost every book (love, life, world).

    Returns
    -------
    VOCAB     : list[str]     — unique filtered words
    VOCAB_EMB : (V, D)        — one embedding vector per word
    VOCAB_IDF : (V,) float32  — IDF weight per word
    """
    vocab_path     = os.path.join(CACHE_DIR, "vocab_words.npy")
    vocab_emb_path = os.path.join(CACHE_DIR, "vocab_emb.npy")
    vocab_idf_path = os.path.join(CACHE_DIR, "vocab_idf.npy")

    if (os.path.exists(vocab_path) and
            os.path.exists(vocab_emb_path) and
            os.path.exists(vocab_idf_path)):
        VOCAB     = np.load(vocab_path, allow_pickle=True).tolist()
        VOCAB_EMB = np.load(vocab_emb_path)
        VOCAB_IDF = np.load(vocab_idf_path)
        print(f"✅ Loaded cached vocabulary — {len(VOCAB):,} words")
        return VOCAB, VOCAB_EMB, VOCAB_IDF

    print("🔹 Building vocabulary …")
    all_text = (
        df["Book"].astype(str) + " " +
        df["Description"].astype(str) + " " +
        df["Genres_str"].astype(str)
    ).tolist()

    N              = len(all_text)
    vocab_set      = set()
    word_doc_count = {}

    for text in all_text:
        words_in_doc = set()
        for word in re.findall(r"[a-zA-Z]+", text.lower()):
            if word not in _STOPWORDS and len(word) > 2:
                vocab_set.add(word)
                words_in_doc.add(word)
        for word in words_in_doc:
            word_doc_count[word] = word_doc_count.get(word, 0) + 1

    VOCAB = sorted(vocab_set)

    # IDF: log(N / (1 + doc_freq))
    VOCAB_IDF = np.array(
        [np.log(N / (1 + word_doc_count.get(w, 1))) for w in VOCAB],
        dtype=np.float32,
    )

    VOCAB_EMB = model.encode(
        VOCAB,
        batch_size=VOCAB_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    np.save(vocab_path,     np.array(VOCAB))
    np.save(vocab_emb_path, VOCAB_EMB)
    np.save(vocab_idf_path, VOCAB_IDF)
    print(f"✅ Vocabulary built and cached — {len(VOCAB):,} words")
    return VOCAB, VOCAB_EMB, VOCAB_IDF
