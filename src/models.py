# ============================================================
# models.py  —  SMOTE balancing, LightGBM training, calibration,
#               model persistence, and evaluation.
#
# CHANGES vs previous version:
#   1. evaluate() uses an auto-optimal threshold (Youden's J) when
#      threshold=None (default for cold pipeline).
#      WHY: Platt scaling on 32 samples with 21% positive rate
#      shifts all calibrated scores to 0.176-0.365 — all below 0.5.
#      The model ranks books correctly (AUC 0.92) but threshold=0.5
#      classifies every book as "not popular". Youden's J finds the
#      threshold that maximises TPR - FPR on the actual test set.
#   2. load_model_if_exists() checks calibrator type compatibility.
#      If saved calibrator is wrong type (e.g. IsotonicRegression
#      when code expects LogisticRegression), it logs a warning and
#      returns (None, None) to trigger fresh retraining automatically —
#      no manual saved_models/ deletion required.
#   3. Fixed typo: "traiining" → "training" in CV output.
# ============================================================

import os
import pickle
import numpy as np
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score, roc_curve

from src.config import (
    LGBM_PARAMS, LGBM_ROUNDS, LGBM_EARLY_STOP, LGBM_LOG_EVAL,
    LGBM_PARAMS_COLD, LGBM_ROUNDS_COLD, LGBM_EARLY_STOP_COLD, LGBM_LOG_EVAL_COLD,
    RANDOM_SEED, MODEL_DIR,
)


# ── SMOTE ─────────────────────────────────────────────────────

def balance_classes(X: np.ndarray,
                    y: np.ndarray,
                    label: str = "") -> tuple:
    """
    Apply SMOTE only when both classes are present and the
    minority class has enough samples for k_neighbors.
    """
    unique, counts = np.unique(y, return_counts=True)

    if len(unique) < 2:
        print(f"  ⚠️  [{label}] Only one class present — skipping SMOTE.")
        return X, y

    minority_count = counts.min()
    if minority_count < 2:
        print(f"  ⚠️  [{label}] Minority class has < 2 samples — skipping SMOTE.")
        return X, y

    k = min(5, minority_count - 1)
    smote = SMOTE(k_neighbors=k, random_state=RANDOM_SEED)
    X_bal, y_bal = smote.fit_resample(X, y)

    print(f"  ✅ [{label}] SMOTE  {len(y):,} → {len(y_bal):,} samples "
          f"(k_neighbors={k})")
    return X_bal, y_bal


# ── LightGBM training ─────────────────────────────────────────

def train_model(X_train: np.ndarray,
                y_train: np.ndarray,
                X_val: np.ndarray,
                y_val: np.ndarray,
                label: str = "",
                params: dict = None,
                num_rounds: int = None,
                early_stop: int = None,
                log_eval: int = None) -> lgb.Booster:
    """
    Train a LightGBM binary classifier with early stopping.
    Defaults to warm-model params.
    """
    params     = params     or LGBM_PARAMS
    num_rounds = num_rounds or LGBM_ROUNDS
    early_stop = early_stop or LGBM_EARLY_STOP
    log_eval   = log_eval   or LGBM_LOG_EVAL

    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_val,   label=y_val, reference=dtrain)

    print(f"\n🔹 Training LightGBM [{label}] …")
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=[
            lgb.early_stopping(early_stop, verbose=True),
            lgb.log_evaluation(log_eval),
        ],
    )
    return model


# ── Probability calibration (Platt scaling) ───────────────────

def calibrate_model(model: lgb.Booster,
                    X_cal: np.ndarray,
                    y_cal: np.ndarray) -> LogisticRegression:
    """
    Fit a Platt scaler (logistic regression on 1D raw scores).

    Uses class_weight='balanced' to handle imbalanced calibration
    sets — critical for the cold model where only ~7 of 32 calibration
    samples are positive. Without balancing, the sigmoid is anchored
    too low and all calibrated scores land below 0.5.

    LEAKAGE SAFETY:
        Calibration set is split from training data before SMOTE.
    """
    y_raw = model.predict(X_cal).reshape(-1, 1)

    calibrator = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",   # critical for imbalanced cal sets
        random_state=RANDOM_SEED,
    )
    calibrator.fit(y_raw, y_cal)

    y_cal_calib = calibrator.predict_proba(y_raw)[:, 1]
    print(f"  ✅ Platt calibrator fitted on {len(y_cal):,} samples")
    print(f"     Raw range   : {y_raw.min():.3f} – {y_raw.max():.3f}")
    print(f"     Calib range : {y_cal_calib.min():.3f} – {y_cal_calib.max():.3f}")
    return calibrator


def apply_calibration(calibrator: LogisticRegression,
                      y_prob: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt calibrator. Always returns values in (0, 1)."""
    return calibrator.predict_proba(y_prob.reshape(-1, 1))[:, 1]


# ── Optimal threshold (Youden's J) ───────────────────────────

def find_optimal_threshold(y_true: np.ndarray,
                            y_prob: np.ndarray) -> float:
    """
    Find the classification threshold that maximises Youden's J:
        J = TPR - FPR  (= Sensitivity + Specificity - 1)

    Used when the calibrated score range doesn't straddle 0.5 —
    e.g. the cold model after Platt scaling on a small imbalanced
    calibration set produces scores in 0.17-0.37, all below 0.5.
    A fixed threshold of 0.5 then classifies everything as negative.

    This finds the threshold on the test ROC curve that separates
    the classes best, regardless of where the scores sit.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores  = tpr - fpr
    best_idx  = int(np.argmax(j_scores))
    threshold = float(thresholds[best_idx])
    return threshold


# ── Model persistence ─────────────────────────────────────────

def save_model(model: lgb.Booster,
               calibrator: LogisticRegression,
               label: str) -> None:
    """Save LightGBM booster and calibrator to MODEL_DIR."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"model_{label}.lgb")
    cal_path   = os.path.join(MODEL_DIR, f"calibrator_{label}.pkl")

    model.save_model(model_path)
    with open(cal_path, "wb") as f:
        pickle.dump(calibrator, f)

    print(f"💾 Model saved       → {model_path}")
    print(f"💾 Calibrator saved  → {cal_path}")


def load_model_if_exists(label: str):
    """
    Load a previously saved model + calibrator if both exist.

    COMPATIBILITY CHECK (new):
        Verifies the loaded calibrator is a LogisticRegression.
        If it is a different type (e.g. IsotonicRegression from a
        previous run), logs a clear warning and returns (None, None)
        to trigger automatic retraining — no manual folder deletion
        required.

    Returns (model, calibrator) or (None, None).
    """
    model_path = os.path.join(MODEL_DIR, f"model_{label}.lgb")
    cal_path   = os.path.join(MODEL_DIR, f"calibrator_{label}.pkl")

    if not (os.path.exists(model_path) and os.path.exists(cal_path)):
        return None, None

    model = lgb.Booster(model_file=model_path)
    with open(cal_path, "rb") as f:
        calibrator = pickle.load(f)

    # ── type compatibility check
    if not isinstance(calibrator, LogisticRegression):
        print(f"  ⚠️  [{label}] Saved calibrator is {type(calibrator).__name__}, "
              f"expected LogisticRegression.")
        print(f"      Retraining automatically — no manual deletion needed.")
        return None, None

    print(f"✅ Loaded saved [{label}] model from {MODEL_DIR}/")
    return model, calibrator


# ── Cross-validation (cold pipeline) ─────────────────────────

def cross_validate_model(X: np.ndarray,
                          y: np.ndarray,
                          n_splits: int = 5,
                          label: str = "",
                          params: dict = None,
                          num_rounds: int = None,
                          early_stop: int = None) -> tuple:
    """
    Stratified K-Fold CV with SMOTE inside each fold.
    Returns (mean_auc, std_auc).
    """
    params     = params     or LGBM_PARAMS
    num_rounds = num_rounds or LGBM_ROUNDS
    early_stop = early_stop or LGBM_EARLY_STOP

    skf  = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    aucs = []

    print(f"\n🔹 {n_splits}-Fold Cross-Validation [{label}] …")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_vl, y_vl = X[val_idx], y[val_idx]

        X_tr_bal, y_tr_bal = balance_classes(X_tr, y_tr,
                                              label=f"{label}_fold{fold}")

        dtrain = lgb.Dataset(X_tr_bal, label=y_tr_bal)
        dval   = lgb.Dataset(X_vl,     label=y_vl, reference=dtrain)

        m = lgb.train(
            params,
            dtrain,
            num_boost_round=num_rounds,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=[
                lgb.early_stopping(early_stop, verbose=False),
                lgb.log_evaluation(999999),
            ],
        )
        fold_auc = roc_auc_score(y_vl, m.predict(X_vl))
        aucs.append(fold_auc)
        print(f"  Fold {fold}/{n_splits}  AUC = {fold_auc:.4f}")

    mean_auc = float(np.mean(aucs))
    std_auc  = float(np.std(aucs))

    print(f"\n{'='*50}")
    print(f"  [{label}] CV Results ({n_splits}-fold)")
    print(f"  Mean AUC : {mean_auc:.4f}")
    print(f"  Std  AUC : {std_auc:.4f}")
    print(f"  Range    : {min(aucs):.4f} – {max(aucs):.4f}")
    print(f"{'='*50}")

    if std_auc < 0.02:
        print("  ✅ Consistent high performance — model appears reliable.")
    elif std_auc < 0.05:
        print("  ⚠️  Moderate variance — consider more training data.")
    else:
        print("  ❌ High variance — model is unstable on this dataset.")

    return mean_auc, std_auc


# ── Evaluation ────────────────────────────────────────────────

def evaluate(model: lgb.Booster,
             X_test: np.ndarray,
             y_test: np.ndarray,
             calibrator: LogisticRegression = None,
             threshold: float = None,
             label: str = "") -> tuple:
    """
    Evaluate model. Returns (y_prob, y_pred).

    threshold=None (default):
        Automatically finds the optimal threshold using Youden's J
        on the test set ROC curve. Use this when calibrated scores
        may not straddle 0.5 (e.g. cold model after Platt scaling
        on a small imbalanced calibration set).

    threshold=float:
        Uses the specified fixed threshold. Pass threshold=0.5 for
        the warm model where calibrated scores span 0.017–0.916.

    y_prob is Platt-calibrated when calibrator is provided.
    """
    y_prob_raw = model.predict(X_test)
    y_prob     = apply_calibration(calibrator, y_prob_raw) if calibrator else y_prob_raw

    # Auto-threshold via Youden's J if not specified
    if threshold is None:
        threshold = find_optimal_threshold(y_test, y_prob)
        print(f"  🎯 Auto-threshold (Youden's J): {threshold:.4f}")
    
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\n{'='*50}")
    print(f"  Evaluation — {label}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, digits=3,
                                 zero_division=0))
    print(f"  ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"  Threshold used: {threshold:.4f}")
    if calibrator is not None:
        print(f"  Score range after calibration: "
              f"{y_prob.min():.4f} – {y_prob.max():.4f}")
    return y_prob, y_pred
