# ============================================================
# visualization.py  —  All matplotlib / seaborn plots.
#
# CHANGES vs original:
#   1. plot_score_distribution() — KDE falls back to histogram
#      or rug plot for small/low-variance bands (cold data with
#      14–26 books per band causes singular covariance crash).
#   2. plot_shap_summary() — accepts pca + numeric_cols args
#      and renders human-readable labels instead of pc_0, pc_2.
#   3. build_shap_labels() — new helper that maps each PCA
#      component to its dominant source segment using loadings.
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import roc_curve, auc

from src.config import OUTPUT_DIR

sns.set_theme(style="whitegrid", palette="viridis")


def _save(fig: plt.Figure, filename: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📈 Saved → {path}")


# ── 1. Publisher decision distribution ───────────────────────

def plot_decisions(dashboard: pd.DataFrame, label: str = "warm"):
    order  = ["FAST-TRACK", "PROMOTE", "REVISE", "REJECT"]
    counts = dashboard["Publisher_Decision"].value_counts().reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=(7, 4))
    colors  = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]
    bars    = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", width=0.6)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5, str(val),
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title(f"Publisher Decisions  [{label}]", fontsize=14, pad=12)
    ax.set_ylabel("Number of Books")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    _save(fig, f"decisions_{label}.png")


# ── 2. Genre breakdown of FAST-TRACK books ───────────────────

def plot_genre_fasttrack(dashboard: pd.DataFrame, label: str = "warm", top_n: int = 15):
    fast = dashboard[dashboard["Publisher_Decision"] == "FAST-TRACK"].copy()
    if fast.empty:
        print("  ⚠️  No FAST-TRACK books to plot.")
        return

    genre_counts = (
        fast.explode("Genres_list")["Genres_list"]
        .value_counts()
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        x=genre_counts.values,
        y=genre_counts.index,
        hue=genre_counts.index,
        ax=ax,
        palette="viridis",
        legend=False,
    )
    ax.set_title(f"Top Genres in FAST-TRACK books  [{label}]", fontsize=13)
    ax.set_xlabel("Count")
    ax.set_ylabel("")
    fig.tight_layout()
    _save(fig, f"genre_fasttrack_{label}.png")


# ── 3. Score_distribution by decision band ───────────────────

def plot_score_distribution(dashboard: pd.DataFrame, label: str = "warm"):
    """
    Plot score distribution per decision band.

    Uses KDE when there are enough distinct values (>= 3 unique
    scores with non-zero variance).  Falls back gracefully for
    small or low-variance bands — e.g. cold data with only
    14-26 books per band where scores may be near-identical,
    causing KDE's covariance matrix to be singular (LinAlgError).
    """
    order  = ["FAST-TRACK", "PROMOTE", "REVISE", "REJECT"]
    colors = {"FAST-TRACK": "#2ecc71", "PROMOTE": "#3498db",
               "REVISE": "#f39c12", "REJECT": "#e74c3c"}

    fig, ax = plt.subplots(figsize=(8, 4))
    plotted = []

    for dec in order:
        subset = dashboard[dashboard["Publisher_Decision"] == dec]["Popularity_Score"]
        if subset.empty:
            continue

        n_unique = subset.nunique()
        has_var  = subset.std() > 1e-6

        if n_unique >= 3 and has_var:
            try:
                subset.plot.kde(ax=ax, label=dec, color=colors[dec], linewidth=2)
                plotted.append(dec)
            except Exception:
                # KDE still fails — fall back to histogram
                ax.hist(subset, bins=10, density=True, alpha=0.4,
                        color=colors[dec], label=f"{dec} (hist)")
                plotted.append(dec)
        else:
            # Too few unique values — use vertical rug lines
            for val in subset:
                ax.axvline(val, color=colors[dec], alpha=0.4, linewidth=1)
            ax.axvline(subset.iloc[0], color=colors[dec], linewidth=2,
                       label=f"{dec} (n={len(subset)})")
            plotted.append(dec)

    ax.set_title(f"Popularity Score Distribution by Decision  [{label}]", fontsize=13)
    ax.set_xlabel("Popularity Score")
    ax.set_xlim(0, 1)
    if plotted:
        ax.legend()
    fig.tight_layout()
    _save(fig, f"score_dist_{label}.png")


# ── 4. ROC curve ─────────────────────────────────────────────

def plot_roc(y_test: np.ndarray,
             y_prob: np.ndarray,
             label: str = "warm"):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#3498db", lw=2,
            label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title(f"ROC Curve  [{label}]", fontsize=13)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    _save(fig, f"roc_{label}.png")


# ── 5. SHAP top-feature bar chart ────────────────────────────

# Human-readable names for numeric features shown to publishers
_NUMERIC_READABLE = {
    "num_genres"           : "Genre Count",
    "desc_length"          : "Description Length",
    "author_num_books"     : "Author Prolificacy",
    "publication_age"      : "Publication Age",
    "title_length"         : "Title Length",
    "author_avg_rating"    : "Author Reputation",
    "log_ratings_count"    : "Review Volume",
    "avg_review_score"     : "Avg Star Rating",
    "author_total_ratings" : "Author Reach",
    "author_popularity"    : "Author Popularity",
    "genre_trend_score"    : "Genre Trend Score",
    "preorder_volume"      : "Pre-order Volume",
    "social_media_mentions": "Social Media Buzz",
    "early_reviews"        : "Early Reviews",
    "marketing_spend"      : "Marketing Spend",
}


def build_shap_labels(pca,
                      numeric_cols: list,
                      n_pca_dims: int = 128) -> list:
    """
    Convert opaque PCA component indices into publisher-readable labels.

    The pre-PCA feature matrix is structured as:
        [title_emb : 768 dims]
        [desc_emb  : 768 dims]
        [genre_emb : 768 dims]
        [numeric   : N   dims]

    For each PC, we sum absolute loadings within each segment
    and assign the PC to the dominant segment. Numeric-dominant
    PCs are named after their single most-loaded numeric feature.
    """
    if pca is None:
        return [f"Feature {i}" for i in range(n_pca_dims)]

    components = np.abs(pca.components_)   # (n_pca, total_dims)
    total_dims = components.shape[1]
    n_numeric  = len(numeric_cols)

    emb_dim   = (total_dims - n_numeric) // 3
    title_end = emb_dim
    desc_end  = emb_dim * 2
    genre_end = emb_dim * 3

    segment_counters = {"Title": 0, "Description": 0, "Genre": 0}
    labels = []

    for pc_idx in range(n_pca_dims):
        loadings = components[pc_idx]

        title_load   = loadings[:title_end].sum()
        desc_load    = loadings[title_end:desc_end].sum()
        genre_load   = loadings[desc_end:genre_end].sum()
        numeric_load = loadings[genre_end:].sum() if n_numeric > 0 else 0.0

        dominant = max(
            [("Title",       title_load),
             ("Description", desc_load),
             ("Genre",       genre_load),
             ("Numeric",     numeric_load)],
            key=lambda x: x[1]
        )[0]

        if dominant == "Numeric" and n_numeric > 0:
            top_idx  = int(np.argmax(loadings[genre_end:]))
            if top_idx < len(numeric_cols):
                col      = numeric_cols[top_idx]
                readable = _NUMERIC_READABLE.get(col, col.replace("_", " ").title())
                labels.append(readable)
            else:
                labels.append(f"Numeric Signal {pc_idx}")
        else:
            segment_counters[dominant] += 1
            labels.append(f"{dominant} Signal {segment_counters[dominant]}")

    return labels


def plot_shap_summary(shap_values: np.ndarray,
                      feature_names: list,
                      label: str = "warm",
                      top_n: int = 20,
                      pca=None,
                      numeric_cols: list = None):
    """
    Plot top-N SHAP feature importances with human-readable labels.

    Colours by source segment:
        Blue   — Title language
        Green  — Description language
        Purple — Genre signals
        Orange — Numeric features
    """
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx       = np.argsort(mean_abs_shap)[::-1][:top_n]
    top_vals      = mean_abs_shap[top_idx]

    # Build readable labels
    if pca is not None and numeric_cols is not None:
        all_labels = build_shap_labels(pca, numeric_cols, n_pca_dims=len(feature_names))
        top_names  = [all_labels[i] for i in top_idx]
    else:
        top_names  = [feature_names[i] if i < len(feature_names)
                      else f"feat_{i}" for i in top_idx]

    # Deduplicate_repeated labels
    seen         = {}
    unique_names = []
    for name in top_names:
        if name in seen:
            seen[name] += 1
            unique_names.append(f"{name} ({seen[name]})")
        else:
            seen[name] = 1
            unique_names.append(name)

    # Colour by segment
    seg_colors = {
        "Title"      : "#3498db",
        "Description": "#2ecc71",
        "Genre"      : "#9b59b6",
    }
    palette = []
    for name in unique_names:
        if name.startswith("Title"):
            palette.append(seg_colors["Title"])
        elif name.startswith("Description"):
            palette.append(seg_colors["Description"])
        elif name.startswith("Genre"):
            palette.append(seg_colors["Genre"])
        else:
            palette.append("#e67e22")   # orange for numeric

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(unique_names[::-1], top_vals[::-1],
            color=palette[::-1], edgecolor="white")

    ax.set_title(f"Top {top_n} Predictive Signals  [{label}]", fontsize=13, pad=12)
    ax.set_xlabel("Mean |SHAP value|  (higher = more influential)")
    ax.set_ylabel("")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=seg_colors["Title"],       label="Title language"),
        Patch(facecolor=seg_colors["Description"], label="Description language"),
        Patch(facecolor=seg_colors["Genre"],       label="Genre signals"),
        Patch(facecolor="#e67e22",                 label="Numeric features"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    fig.tight_layout()
    _save(fig, f"shap_importance_{label}.png")


# ── 6. Popularity forecast: score trend across score bins ────

def plot_forecast(dashboard: pd.DataFrame, label: str = "warm"):
    """Bin books by predicted score and show count trend per bin."""
    dash_copy        = dashboard.copy()
    dash_copy["Bin"] = pd.cut(
        dash_copy["Popularity_Score"],
        bins=10,
        labels=[f"{i*10}–{(i+1)*10}%" for i in range(10)],
    )
    bin_counts = dash_copy["Bin"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(range(len(bin_counts)), bin_counts.values,
                    alpha=0.4, color="#3498db")
    ax.plot(range(len(bin_counts)), bin_counts.values,
            color="#3498db", lw=2, marker="o")
    ax.set_xticks(range(len(bin_counts)))
    ax.set_xticklabels(bin_counts.index, rotation=30, ha="right")
    ax.set_title(f"Book Count per Popularity Score Band  [{label}]", fontsize=13)
    ax.set_ylabel("Number of Books")
    ax.set_xlabel("Popularity Score Range")
    fig.tight_layout()
    _save(fig, f"forecast_{label}.png")
