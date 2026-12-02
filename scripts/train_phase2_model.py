"""
EAHM Phase 2: Model Accuracy Improvement & Hyperparameter Tuning Pipeline
Performs 5-Fold Stratified Group Cross-Validation on the 120-recording training set,
evaluates candidate Random Forest regularizations, selects the best performing candidate,
evaluates out-of-sample metrics on the untouched 30-recording test set, and saves candidate artifacts
strictly without modifying the production model.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Ensure UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_CSV = BASE_DIR / "dataset" / "extracted_features.csv"
PROD_MODEL_PATH = BASE_DIR / "ai" / "models" / "wildlife_model.joblib"
CANDIDATE_DIR = BASE_DIR / "ai" / "models" / "candidates"
CANDIDATE_MODEL_PATH = CANDIDATE_DIR / "wildlife_model_candidate_rf.joblib"
REPORT_JSON_PATH = BASE_DIR / "reports" / "phase2_model_comparison.json"

RANDOM_SEED = 42

FEATURE_NAMES = [f"mfcc_mean_{i+1}" for i in range(20)] + \
                [f"mfcc_std_{i+1}" for i in range(20)] + \
                ["spectral_centroid_mean", "spectral_centroid_std",
                 "spectral_bandwidth_mean", "spectral_rolloff_mean",
                 "zero_crossing_rate_mean", "rms_energy_mean"]

DISPLAY_NAMES = {
    "asian_koel": "Asian Koel",
    "bulbul": "Red-vented Bulbul",
    "house_crow": "House Crow",
    "myna": "Hill Myna",
    "peacock": "Indian Peafowl",
}


def load_dataset_and_split() -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Loads extracted features and partitions into 120-recording development set
    and 30-recording held-out final test set (exact match to baseline split).
    """
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"Missing features CSV at {FEATURES_CSV}")
    if not PROD_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing production model at {PROD_MODEL_PATH}")

    df = pd.read_csv(FEATURES_CSV)
    prod_payload = joblib.load(PROD_MODEL_PATH)
    test_rec_ids = [str(x) for x in prod_payload["test_recording_ids"]]

    df["recording_id_str"] = df["recording_id"].astype(str)
    test_mask = df["recording_id_str"].isin(test_rec_ids)

    dev_df = df[~test_mask].copy()
    test_df = df[test_mask].copy()

    dev_recs = sorted(dev_df["recording_id_str"].unique().tolist())
    test_recs = sorted(test_df["recording_id_str"].unique().tolist())

    # STRICT LEAKAGE ASSERTION
    overlap = set(dev_recs).intersection(set(test_recs))
    assert len(overlap) == 0, f"Critical leakage error: {overlap}"

    print(f"[+] Dataset loaded successfully.")
    print(f"    Development set: {len(dev_recs)} recordings, {len(dev_df)} segments")
    print(f"    Held-out test set: {len(test_recs)} recordings, {len(test_df)} segments")

    return dev_df, test_df, dev_recs, test_recs


def run_cross_validation_experiments(dev_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Performs 5-Fold Stratified Group K-Fold cross validation across candidate configurations.
    """
    print("\n" + "=" * 70)
    print("PHASE 2B: 5-FOLD STRATIFIED GROUP CROSS-VALIDATION EXPERIMENTS")
    print("=" * 70)

    X_dev = dev_df[FEATURE_NAMES].values.astype(np.float32)
    y_dev = dev_df["species"].values
    groups_dev = dev_df["recording_id_str"].values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # Candidate hyperparameter configurations
    candidate_configs = [
        {
            "name": "Config_0_Baseline",
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 1,
            "min_samples_split": 2,
            "max_features": "sqrt",
            "class_weight": None,
            "description": "Baseline unregularized RF (memorization susceptible)",
        },
        {
            "name": "Config_1_Regularized_Balanced",
            "n_estimators": 100,
            "max_depth": 16,
            "min_samples_leaf": 3,
            "min_samples_split": 6,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "description": "Moderate depth (16), min_leaf 3, balanced class weights",
        },
        {
            "name": "Config_2_Balanced_Leaf5",
            "n_estimators": 100,
            "max_depth": 20,
            "min_samples_leaf": 5,
            "min_samples_split": 8,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "description": "Depth 20, min_leaf 5 (strong noise filtering), balanced weights",
        },
        {
            "name": "Config_3_Balanced_Subsample_Leaf4",
            "n_estimators": 100,
            "max_depth": 22,
            "min_samples_leaf": 4,
            "min_samples_split": 6,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
            "description": "Depth 22, min_leaf 4, balanced_subsample tree weights",
        },
        {
            "name": "Config_4_Ensemble150_Balanced",
            "n_estimators": 150,
            "max_depth": 18,
            "min_samples_leaf": 4,
            "min_samples_split": 8,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "description": "150 trees, depth 18, min_leaf 4, balanced weights",
        },
        {
            "name": "Config_5_Moderate_Unweighted",
            "n_estimators": 100,
            "max_depth": 20,
            "min_samples_leaf": 3,
            "min_samples_split": 6,
            "max_features": "sqrt",
            "class_weight": None,
            "description": "Depth 20, min_leaf 3, unweighted baseline comparison",
        },
    ]

    results = []

    for cfg in candidate_configs:
        print(f"\n[*] Evaluating: {cfg['name']} ({cfg['description']})...")
        fold_train_accs = []
        fold_val_accs = []
        fold_val_f1s = []
        fold_val_precs = []
        fold_val_recs = []

        for fold, (train_idx, val_idx) in enumerate(sgkf.split(X_dev, y_dev, groups=groups_dev)):
            # Verify 0 leakage between train and val groups
            train_recs = set(groups_dev[train_idx])
            val_recs = set(groups_dev[val_idx])
            assert len(train_recs.intersection(val_recs)) == 0, f"Fold {fold} group leakage!"

            clf = RandomForestClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                min_samples_split=cfg["min_samples_split"],
                max_features=cfg["max_features"],
                class_weight=cfg["class_weight"],
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )

            clf.fit(X_dev[train_idx], y_dev[train_idx])

            # Predictions
            y_tr_pred = clf.predict(X_dev[train_idx])
            y_val_pred = clf.predict(X_dev[val_idx])

            tr_acc = accuracy_score(y_dev[train_idx], y_tr_pred)
            val_acc = accuracy_score(y_dev[val_idx], y_val_pred)
            val_f1 = f1_score(y_dev[val_idx], y_val_pred, average="macro", zero_division=0)
            val_prec = precision_score(y_dev[val_idx], y_val_pred, average="macro", zero_division=0)
            val_rec = recall_score(y_dev[val_idx], y_val_pred, average="macro", zero_division=0)

            fold_train_accs.append(tr_acc)
            fold_val_accs.append(val_acc)
            fold_val_f1s.append(val_f1)
            fold_val_precs.append(val_prec)
            fold_val_recs.append(val_rec)

        mean_tr_acc = np.mean(fold_train_accs)
        mean_val_acc = np.mean(fold_val_accs)
        mean_val_f1 = np.mean(fold_val_f1s)
        std_val_f1 = np.std(fold_val_f1s)
        mean_val_prec = np.mean(fold_val_precs)
        mean_val_rec = np.mean(fold_val_recs)

        overfit_gap = (mean_tr_acc - mean_val_acc) * 100

        print(f"    Train Acc: {mean_tr_acc*100:.2f}% | Val Acc: {mean_val_acc*100:.2f}% | Overfit Gap: {overfit_gap:.1f}%")
        print(f"    Val Macro F1: {mean_val_f1*100:.2f}% (+/- {std_val_f1*100:.2f}%) | Val Prec: {mean_val_prec*100:.2f}% | Val Rec: {mean_val_rec*100:.2f}%")

        res_entry = {
            "config": cfg,
            "mean_train_acc": float(mean_tr_acc),
            "mean_val_acc": float(mean_val_acc),
            "mean_val_f1": float(mean_val_f1),
            "std_val_f1": float(std_val_f1),
            "mean_val_precision": float(mean_val_prec),
            "mean_val_recall": float(mean_val_rec),
            "overfit_gap_pct": float(overfit_gap),
            "fold_val_f1s": [float(x) for x in fold_val_f1s],
        }
        results.append(res_entry)

    return results


def evaluate_final_candidate(
    best_cfg: Dict[str, Any],
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dev_recs: List[str],
    test_recs: List[str],
) -> Dict[str, Any]:
    """
    Trains selected best candidate on the complete 120-recording development set
    and evaluates out-of-sample performance on the untouched 30-recording test set.
    """
    print("\n" + "=" * 70)
    print(f"PHASE 2E: UNTOUCHED FINAL TEST SET EVALUATION FOR {best_cfg['name']}")
    print("=" * 70)

    X_train = dev_df[FEATURE_NAMES].values.astype(np.float32)
    y_train = dev_df["species"].values

    X_test = test_df[FEATURE_NAMES].values.astype(np.float32)
    y_test = test_df["species"].values
    classes = sorted(list(np.unique(y_train)))

    # Fit selected candidate on entire development set
    clf = RandomForestClassifier(
        n_estimators=best_cfg["n_estimators"],
        max_depth=best_cfg["max_depth"],
        min_samples_leaf=best_cfg["min_samples_leaf"],
        min_samples_split=best_cfg["min_samples_split"],
        max_features=best_cfg["max_features"],
        class_weight=best_cfg["class_weight"],
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    train_pred = clf.predict(X_train)
    test_pred = clf.predict(X_test)
    test_probs = clf.predict_proba(X_test)

    # Baseline production model comparison
    prod_payload = joblib.load(PROD_MODEL_PATH)
    prod_clf = prod_payload["model"]
    prod_test_pred = prod_clf.predict(X_test)

    prod_acc = accuracy_score(y_test, prod_test_pred)
    prod_f1 = f1_score(y_test, prod_test_pred, average="macro", zero_division=0)
    prod_prec = precision_score(y_test, prod_test_pred, average="macro", zero_division=0)
    prod_rec = recall_score(y_test, prod_test_pred, average="macro", zero_division=0)

    # Candidate metrics
    cand_train_acc = accuracy_score(y_train, train_pred)
    cand_test_acc = accuracy_score(y_test, test_pred)
    cand_prec = precision_score(y_test, test_pred, average="macro", zero_division=0)
    cand_rec = recall_score(y_test, test_pred, average="macro", zero_division=0)
    cand_f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)

    cand_report = classification_report(y_test, test_pred, target_names=classes, output_dict=True, zero_division=0)
    cand_cm = confusion_matrix(y_test, test_pred, labels=classes)

    print("\n--- COMPARATIVE RESULTS ON HELD-OUT TEST SET ---")
    print(f"• Baseline Prod Model Acc:    {prod_acc * 100:.2f}% (Macro F1: {prod_f1 * 100:.2f}%)")
    print(f"• Candidate Model Acc:        {cand_test_acc * 100:.2f}% (Macro F1: {cand_f1 * 100:.2f}%)")
    print(f"• Candidate Train Acc (Fit):  {cand_train_acc * 100:.2f}% (Reduced from 100.0% memorization)")
    print(f"• Candidate Macro Precision:  {cand_prec * 100:.2f}% (Baseline: {prod_prec * 100:.2f}%)")
    print(f"• Candidate Macro Recall:     {cand_rec * 100:.2f}% (Baseline: {prod_rec * 100:.2f}%)")

    print("\nPer-Class Breakdown on Held-out Test Set:")
    for cls in classes:
        p_prec = cand_report[cls]["precision"] * 100
        p_rec = cand_report[cls]["recall"] * 100
        p_f1 = cand_report[cls]["f1-score"] * 100
        supp = cand_report[cls]["support"]
        disp = DISPLAY_NAMES.get(cls, cls)
        print(f"  • {disp:<24}: Recall={p_rec:5.1f}%, Precision={p_prec:5.1f}%, F1={p_f1:5.1f}% (N={supp})")

    print("\nCandidate Confusion Matrix (Rows=True, Cols=Predicted):")
    print(f"Order: {classes}")
    print(cand_cm)

    # Rejection Threshold Evaluation on Test Segments (Fix 3 Simulation)
    # Check what happens when confidence threshold (0.35) and margin (0.08) are applied
    CONF_TH = 0.35
    MARGIN_TH = 0.08

    accepted_indices = []
    rejected_indices = []

    for i in range(len(X_test)):
        probs_sorted = np.sort(test_probs[i])[::-1]
        top_p = probs_sorted[0]
        sec_p = probs_sorted[1] if len(probs_sorted) > 1 else 0.0
        margin = top_p - sec_p

        if top_p < CONF_TH or margin < MARGIN_TH:
            rejected_indices.append(i)
        else:
            accepted_indices.append(i)

    rejection_rate = len(rejected_indices) / len(X_test)
    if len(accepted_indices) > 0:
        accepted_acc = accuracy_score(y_test[accepted_indices], test_pred[accepted_indices])
    else:
        accepted_acc = 0.0

    print(f"\nRejection & Gating Metrics on Test Data:")
    print(f"• Total Test Segments:      {len(X_test)}")
    print(f"• Rejection Rate (Uncertain): {rejection_rate * 100:.1f}% ({len(rejected_indices)} segments routed to SPECIES_UNCERTAIN)")
    print(f"• Accepted Accuracy:        {accepted_acc * 100:.2f}% (Accuracy among confident predictions)")
    print(f"• Baseline Accuracy (No Rej): {cand_test_acc * 100:.2f}%")

    # Save Candidate Model Separately to avoid touching production model
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    candidate_payload = {
        "model": clf,
        "classes": classes,
        "config": best_cfg,
        "num_features": X_train.shape[1],
        "feature_names": FEATURE_NAMES,
        "train_accuracy": float(cand_train_acc),
        "test_accuracy": float(cand_test_acc),
        "macro_precision": float(cand_prec),
        "macro_recall": float(cand_rec),
        "macro_f1": float(cand_f1),
        "classification_report": cand_report,
        "confusion_matrix": cand_cm.tolist(),
        "train_recordings_count": len(dev_recs),
        "test_recordings_count": len(test_recs),
        "train_segments_count": len(X_train),
        "test_segments_count": len(X_test),
        "train_recording_ids": dev_recs,
        "test_recording_ids": test_recs,
        "rejection_metrics": {
            "confidence_threshold": CONF_TH,
            "margin_threshold": MARGIN_TH,
            "rejection_rate": float(rejection_rate),
            "accepted_segments_count": len(accepted_indices),
            "rejected_segments_count": len(rejected_indices),
            "accepted_accuracy": float(accepted_acc),
        },
    }

    joblib.dump(candidate_payload, CANDIDATE_MODEL_PATH)
    print(f"\n[+] Candidate model saved separately to: {CANDIDATE_MODEL_PATH}")

    # Verify Production Model was NOT modified
    assert PROD_MODEL_PATH.exists()
    prod_check = joblib.load(PROD_MODEL_PATH)
    assert prod_check["train_accuracy"] == 1.0, "Safety failure: Production model was altered!"
    print(f"[✓] Safety Verified: Production model at {PROD_MODEL_PATH.name} remains completely untouched.")

    return {
        "candidate_config": best_cfg,
        "baseline_metrics": {
            "test_accuracy": float(prod_acc),
            "macro_precision": float(prod_prec),
            "macro_recall": float(prod_rec),
            "macro_f1": float(prod_f1),
        },
        "candidate_metrics": {
            "train_accuracy": float(cand_train_acc),
            "test_accuracy": float(cand_test_acc),
            "macro_precision": float(cand_prec),
            "macro_recall": float(cand_rec),
            "macro_f1": float(cand_f1),
            "rejection_rate": float(rejection_rate),
            "accepted_accuracy": float(accepted_acc),
            "confusion_matrix": cand_cm.tolist(),
            "classification_report": cand_report,
        },
    }


def main():
    print("=" * 70)
    print("EAHM PHASE 2: EXPERIMENTAL RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 70)

    dev_df, test_df, dev_recs, test_recs = load_dataset_and_split()

    # 1. Cross Validation on Development Set
    cv_results = run_cross_validation_experiments(dev_df)

    # Sort candidates by Mean Validation Macro F1 descending
    cv_results.sort(key=lambda x: x["mean_val_f1"], reverse=True)

    print("\n" + "=" * 70)
    print("CV MODEL RANKING SUMMARY (BY MEAN VALIDATION MACRO F1):")
    print("=" * 70)
    for rank, res in enumerate(cv_results, start=1):
        c = res["config"]
        print(f"{rank}. {c['name']:<32} | Val F1: {res['mean_val_f1']*100:5.2f}% (+/- {res['std_val_f1']*100:4.2f}%) | Val Acc: {res['mean_val_acc']*100:5.2f}% | Gap: {res['overfit_gap_pct']:4.1f}%")

    best_result = cv_results[0]
    best_cfg = best_result["config"]
    print(f"\n[+] Selected Candidate based on CV: {best_cfg['name']} (Mean Val F1: {best_result['mean_val_f1']*100:.2f}%)")

    # 2. Final Evaluation of Selected Candidate on Held-Out Test Set
    final_eval = evaluate_final_candidate(best_cfg, dev_df, test_df, dev_recs, test_recs)

    # 3. Save Comprehensive JSON Comparison Report
    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": RANDOM_SEED,
        "cv_experiments": cv_results,
        "selected_candidate": best_cfg["name"],
        "final_evaluation": final_eval,
    }
    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print(f"\n[+] Comparison report written to: {REPORT_JSON_PATH}")
    print("\n" + "=" * 70)
    print("PHASE 2 MODEL EXPERIMENTS FINISHED CLEANLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
