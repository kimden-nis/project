# ============================================================
# main.py  —  Dual-model pipeline orchestrator.
#
# CHANGES vs previous version:
#   Cold pipeline uses split_data_temporal() instead of split_data().
#   This replaces random splitting with a time-based split:
#     Train: pub_year < COLD_CUTOFF_YEAR (2013)
#     Test:  pub_year >= COLD_CUTOFF_YEAR
#
#   Also: cold CV now runs on the TRAINING portion only
#   (pub_year < 2013) to avoid leaking test-period books.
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
                                 calibrate_model, save_model,
                                 load_model_if_exists, cross_validate_model)
from src.explainability import compute_shap, generate_explanations
from src.dashboard      import (build_dashboard, build_keyword_table,
                                 per_genre_predictions)
from src                import visualization as viz

os.makedirs(OUTPUT_DIR, exist_ok=True)


def _ensure_nltk():
    for pkg in ["punkt", "stopwords"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


def run_pipeline(df_raw,
                 build_numeric_fn,
                 embedding_model,
                 label: str,
                 is_warm: bool = True,
                 vocab_df=None):

    print(f"\n{'#'*60}")
    print(f"  PIPELINE: {label.upper()}")
    print(f"{'#'*60}\n")

    # ── 1. popularity target
    df = fe.create_popularity_target(df_raw, is_warm=is_warm)

    # ── 2. train/test split
    #   Warm: random stratified split
    #   Cold: temporal split (train=pre-2013, test=2013+)
    if is_warm:
        df_train, df_test = fe.split_data(df)
        cal_split    = CALIBRATION_SPLIT_WARM
        lgbm_params  = LGBM_PARAMS
        lgbm_rounds  = LGBM_ROUNDS
        lgbm_early   = LGBM_EARLY_STOP
        lgbm_log     = LGBM_LOG_EVAL
        numeric_cols = WARM_NUMERIC_COLS
        eval_thresh  = 0.5
    else:
        df_train, df_test = fe.split_data_temporal(df)
        cal_split    = CALIBRATION_SPLIT_COLD
        lgbm_params  = LGBM_PARAMS_COLD
        lgbm_rounds  = LGBM_ROUNDS_COLD
        lgbm_early   = LGBM_EARLY_STOP_COLD
        lgbm_log     = LGBM_LOG_EVAL_COLD
        numeric_cols = COLD_NUMERIC_COLS
        eval_thresh  = 0.5

    # ── 3. numeric features
    X_num_tr, X_num_te, _ = build_numeric_fn(df_train, df_test)

    # ── 4. text embeddings (validated cache)
    X_text, title_emb, desc_emb, genre_emb = compute_embeddings(
        df, embedding_model, prefix=label
    )

    train_idx = df_train.index.values
    test_idx  = df_test.index.values

    X_tr = fe.merge_features(X_text, X_num_tr, train_idx)
    X_te = fe.merge_features(X_text, X_num_te, test_idx)

    y_tr = df_train["Popular"].values
    y_te = df_test["Popular"].values

    # ── 5. PCA
    X_tr_pca, X_te_pca, pca = fe.reduce_dimensions(
        X_tr, X_te, n_components=PCA_COMPONENTS
    )

    # ── 6. calibration holdout split (pre-SMOTE)
    X_tr_fit, X_tr_cal, y_tr_fit, y_tr_cal = sk_split(
        X_tr_pca, y_tr,
        test_size=cal_split,
        random_state=RANDOM_SEED,
        stratify=y_tr,
    )
    print(f"  📐 Calibration split: {len(y_tr_fit):,} train-fit  |  "
          f"{len(y_tr_cal):,} calibration  (split={cal_split:.0%})")

    # ── 7. SMOTE on fit set
    X_tr_bal, y_tr_bal = balance_classes(X_tr_fit, y_tr_fit, label=label)

    # ── 8. cold CV — run on training portion only (no test leakage)
    if not is_warm:
        print(f"\n📊 Running 5-fold CV on cold training set "
              f"(pub_year < 2013) …")
        X_num_tr_full, _, _ = build_numeric_fn(df_train, df_train)
        X_tr_full_merged    = fe.merge_features(
            X_text, X_num_tr_full, train_idx
        )
        X_tr_full_pca, _, _ = fe.reduce_dimensions(
            X_tr_full_merged, X_tr_full_merged, n_components=PCA_COMPONENTS
        )
        cross_validate_model(
            X_tr_full_pca, y_tr,
            label=label,
            params=lgbm_params,
            num_rounds=lgbm_rounds,
            early_stop=lgbm_early,
        )
        print(f"\n  📌 CV AUC above = honest estimate | "
              f"Single-split AUC below = test on 2013+ books")

    # ── 9. load saved model or train
    model, calibrator = (None, None) if FORCE_RETRAIN \
                        else load_model_if_exists(label)

    if model is None:
        model = train_model(
            X_tr_bal, y_tr_bal,
            X_te_pca, y_te,
            label=label,
            params=lgbm_params,
            num_rounds=lgbm_rounds,
            early_stop=lgbm_early,
            log_eval=lgbm_log,
        )
        calibrator = calibrate_model(model, X_tr_cal, y_tr_cal)
        save_model(model, calibrator, label)

    # ── 10. evaluate
    y_prob_raw, y_prob, y_pred = evaluate(
        model, X_te_pca, y_te,
        calibrator=calibrator,
        threshold=eval_thresh,
        label=label,
    )

    # ── 11. per-genre thresholds
    y_pred_pg = per_genre_predictions(y_te, y_prob, df_test["Genres_list"])

    # ── 12. vocabulary + IDF
    vdf = vocab_df if vocab_df is not None else df
    VOCAB, VOCAB_EMB, VOCAB_IDF = build_vocabulary(vdf, embedding_model)

    # ── 13. SHAP + explanations
    shap_vals = compute_shap(model, X_te_pca)
    reason_texts, keyword_records = generate_explanations(
        df_test, shap_vals, test_idx,
        title_emb, desc_emb, genre_emb,
        VOCAB, VOCAB_EMB, y_pred_pg,
        VOCAB_IDF=VOCAB_IDF,
    )

    # ── 14. dashboard + keywords
    dashboard = build_dashboard(
        df_test, y_prob, y_pred_pg, reason_texts, label=label
    )
    build_keyword_table(df_test, keyword_records, label=label)

    # ── 15. visualisations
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
        pca=pca, numeric_cols=numeric_cols,
    )

    print(f"\n✅ [{label.upper()}] pipeline complete — outputs in {OUTPUT_DIR}/\n")
    return model, dashboard


def main():
    _ensure_nltk()
    embedding_model = load_embedding_model()

    warm_df = load_warm_data()
    run_pipeline(
        warm_df, fe.build_warm_features, embedding_model,
        label="warm", is_warm=True, vocab_df=warm_df,
    )

    cold_df = load_cold_data()
    run_pipeline(
        cold_df, fe.build_cold_features, embedding_model,
        label="cold", is_warm=False, vocab_df=warm_df,
    )

    print("🚀 Both pipelines finished. Check the outputs/ folder.")
    print("💡 Next run loads saved models (~60s faster). "
          "Set FORCE_RETRAIN=True in config.py to retrain.")


if __name__ == "__main__":
    main()
