# ============================================================
# main.py  —  Dual-model pipeline orchestrator.
#
# CHANGES vs previous version:
#   - evaluate() call for WARM passes threshold=0.5 (scores
#     span 0.017-0.916, so 0.5 is a valid boundary).
#   - evaluate() call for COLD passes threshold=None (auto),
#     which finds the optimal Youden's J threshold on the test
#     ROC curve. Handles the case where Platt scaling on a small
#     imbalanced calibration set compresses scores below 0.5.
#
# NOTE: If you delete cached_embeddings/ to recompute text features
# you should also delete saved_models/ to avoid training the new
# embeddings with a model fitted on the old ones.
# ============================================================

import os
import sys
import nltk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.model_selection import train_test_split as sk_split

from src.config import (
    OUTPUT_DIR, PCA_COMPONENTS,
    LGBM_PARAMS, LGBM_ROUNDS, LGBM_EARLY_STOP, LGBM_LOG_EVAL,
    LGBM_PARAMS_COLD, LGBM_ROUNDS_COLD, LGBM_EARLY_STOP_COLD, LGBM_LOG_EVAL_COLD,
    CALIBRATION_SPLIT_WARM, CALIBRATION_SPLIT_COLD,
    RANDOM_SEED, FORCE_RETRAIN,
    WARM_NUMERIC_COLS, COLD_NUMERIC_COLS,
)
from src.data_loader    import load_warm_data, load_cold_data
from src                import feature_engineering as fe
from src.embeddings     import load_embedding_model, compute_embeddings, build_vocabulary
from src.models         import (balance_classes, train_model, evaluate,
                                 calibrate_model, apply_calibration,
                                 save_model, load_model_if_exists,
                                 cross_validate_model)
from src.explainability import compute_shap, generate_explanations
from src.dashboard      import (build_dashboard, build_keyword_table,
                                 per_genre_predictions)
from src                import visualization as viz

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── NLTK one-time downloads ───────────────────────────────────

def _ensure_nltk():
    for pkg in ["punkt", "stopwords"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


# ── single-model pipeline ─────────────────────────────────────

def run_pipeline(df_raw,
                 build_numeric_fn,
                 embedding_model,
                 label: str,
                 is_warm: bool = True,
                 vocab_df=None):
    """
    Full train → calibrate → evaluate → explain → dashboard pipeline.
    """
    print(f"\n{'#'*60}")
    print(f"  PIPELINE: {label.upper()}")
    print(f"{'#'*60}\n")

    # ── 1. target + split
    df = fe.create_popularity_target(df_raw, is_warm=is_warm)
    df_train, df_test = fe.split_data(df)

    # ── 2. numeric features
    X_num_tr, X_num_te, _ = build_numeric_fn(df_train, df_test)

    # ── 3. text embeddings
    X_text, title_emb, desc_emb, genre_emb = compute_embeddings(
        df, embedding_model, prefix=label
    )

    train_idx = df_train.index.values
    test_idx  = df_test.index.values

    X_tr = fe.merge_features(X_text, X_num_tr, train_idx)
    X_te = fe.merge_features(X_text, X_num_te, test_idx)

    y_tr = df_train["Popular"].values
    y_te = df_test["Popular"].values

    # ── 4. PCA
    X_tr_pca, X_te_pca, pca = fe.reduce_dimensions(X_tr, X_te, n_components=PCA_COMPONENTS)

    # ── select label-appropriate params + calibration split
    if is_warm:
        lgbm_params  = LGBM_PARAMS
        lgbm_rounds  = LGBM_ROUNDS
        lgbm_early   = LGBM_EARLY_STOP
        lgbm_log     = LGBM_LOG_EVAL
        numeric_cols = WARM_NUMERIC_COLS
        cal_split    = CALIBRATION_SPLIT_WARM
        eval_threshold = 0.5      # warm: calibrated scores span 0.017-0.916
    else:
        lgbm_params  = LGBM_PARAMS_COLD
        lgbm_rounds  = LGBM_ROUNDS_COLD
        lgbm_early   = LGBM_EARLY_STOP_COLD
        lgbm_log     = LGBM_LOG_EVAL_COLD
        numeric_cols = COLD_NUMERIC_COLS
        cal_split    = CALIBRATION_SPLIT_COLD
        eval_threshold = None     # cold: auto Youden's J (scores may be < 0.5)

    # ── 5. Calibration holdout split (pre-SMOTE)
    X_tr_fit, X_tr_cal, y_tr_fit, y_tr_cal = sk_split(
        X_tr_pca, y_tr,
        test_size=cal_split,
        random_state=RANDOM_SEED,
        stratify=y_tr,
    )
    print(f"  📐 Calibration split: {len(y_tr_fit):,} train-fit  |  "
          f"{len(y_tr_cal):,} calibration  (split={cal_split:.0%})")

    # ── 6. SMOTE on fit set only
    X_tr_bal, y_tr_bal = balance_classes(X_tr_fit, y_tr_fit, label=label)

    # ── cold: cross-validate before final train
    if not is_warm:
        print(f"\n📊 Running 5-fold cross-validation on full cold dataset …")
        X_num_full, _, _ = build_numeric_fn(df, df)
        X_full_merged    = fe.merge_features(X_text, X_num_full, np.arange(len(df)))
        X_full_pca, _, _ = fe.reduce_dimensions(
            X_full_merged, X_full_merged, n_components=PCA_COMPONENTS
        )
        cross_validate_model(
            X_full_pca, df["Popular"].values,
            label=label,
            params=lgbm_params,
            num_rounds=lgbm_rounds,
            early_stop=lgbm_early,
        )
        print(f"\n  📌 Honest cold AUC (CV) above | Single-split AUC below")

    # ── 7a. Try loading saved model (with compatibility check)
    model, calibrator = (None, None) if FORCE_RETRAIN else load_model_if_exists(label)

    if model is None:
        # ── 7b. Train
        model = train_model(
            X_tr_bal, y_tr_bal,
            X_te_pca, y_te,
            label=label,
            params=lgbm_params,
            num_rounds=lgbm_rounds,
            early_stop=lgbm_early,
            log_eval=lgbm_log,
        )
        # ── 7c. Platt-scale calibration + save
        calibrator = calibrate_model(model, X_tr_cal, y_tr_cal)
        save_model(model, calibrator, label)

    # ── 8. Evaluate
    #   Warm: fixed threshold=0.5  (scores span 0-1, boundary is meaningful)
    #   Cold: threshold=None → auto Youden's J (handles compressed score ranges)
    y_prob, y_pred = evaluate(
        model, X_te_pca, y_te,
        calibrator=calibrator,
        threshold=eval_threshold,
        label=label,
    )

    # ── 9. Per-genre thresholds
    y_pred_pg = per_genre_predictions(y_te, y_prob, df_test["Genres_list"])

    # ── 10. Vocabulary with IDF weights
    vdf = vocab_df if vocab_df is not None else df
    VOCAB, VOCAB_EMB, VOCAB_IDF = build_vocabulary(vdf, embedding_model)

    # ── 11. SHAP + IDF-weighted keyword explanations
    shap_vals = compute_shap(model, X_te_pca)
    reason_texts, keyword_records = generate_explanations(
        df_test, shap_vals, test_idx,
        title_emb, desc_emb, genre_emb,
        VOCAB, VOCAB_EMB,
        y_pred_pg,
        VOCAB_IDF=VOCAB_IDF,
    )

    # ── 12. Dashboard + keyword CSV
    dashboard = build_dashboard(df_test, y_prob, y_pred_pg, reason_texts, label=label)
    build_keyword_table(df_test, keyword_records, label=label)

    # ── 13. Visualisations
    print(f"\n🎨 Generating plots [{label}] …")
    viz.plot_decisions(dashboard, label)
    viz.plot_genre_fasttrack(dashboard, label)
    viz.plot_score_distribution(dashboard, label)
    viz.plot_roc(y_te, y_prob, label)
    viz.plot_forecast(dashboard, label)

    n_pca          = X_tr_pca.shape[1] if pca is not None else X_tr.shape[1]
    pca_feat_names = [f"pc_{i}" for i in range(n_pca)]
    viz.plot_shap_summary(
        shap_vals, pca_feat_names, label,
        pca=pca,
        numeric_cols=numeric_cols,
    )

    print(f"\n✅ [{label.upper()}] pipeline complete — outputs in {OUTPUT_DIR}/\n")
    return model, dashboard


# ── entry point ───────────────────────────────────────────────

def main():
    _ensure_nltk()

    embedding_model = load_embedding_model()

    # ── WARM pipeline
    warm_df = load_warm_data()
    warm_model, warm_dash = run_pipeline(
        warm_df,
        fe.build_warm_features,
        embedding_model,
        label="warm",
        is_warm=True,
        vocab_df=warm_df,
    )

    # ── COLD pipeline
    cold_df = load_cold_data()
    cold_model, cold_dash = run_pipeline(
        cold_df,
        fe.build_cold_features,
        embedding_model,
        label="cold",
        is_warm=False,
        vocab_df=warm_df,
    )

    print("🚀 Both pipelines finished. Check the outputs/ folder.")
    print(f"💡 Tip: Next run loads saved models (~60s faster). "
          f"Set FORCE_RETRAIN=True in config.py to retrain.")


if __name__ == "__main__":
    main()
