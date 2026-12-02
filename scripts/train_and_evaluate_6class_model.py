"""
Eco-Acoustic Health Monitor - 6-Class Model Training & Comprehensive 3-Way Evaluation
Trains the regularized 6-class candidate Random Forest, saves to candidates folder,
and evaluates against:
  Model A: Existing Production Model (5-class baseline)
  Model B: Saved Phase 2 Candidate Model (5-class regularized)
  Model C: New 6-Class Candidate Model (6-class regularized)
Includes:
  - 5-Fold Stratified Group CV on training split
  - Held-out test evaluation (accuracy, macro F1, per-class P/R/F1)
  - Background precision & recall
  - False positive bird detections on background audio
  - Noise robustness evaluation (bird calls mixed with rain, wind, engine at +10dB and +5dB SNR)
  - Out-of-distribution unknown animal evaluation (dog, cat)
  - Rejection gate performance (accuracy, coverage, rejection rate)
"""

import json
import os
import sys
from pathlib import Path
import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai.models.wildlife_model import extract_acoustic_features

PROD_MODEL_PATH = BASE_DIR / "ai" / "models" / "wildlife_model.joblib"
PHASE2_CANDIDATE_PATH = BASE_DIR / "ai" / "models" / "candidates" / "wildlife_model_candidate_rf.joblib"
CANDIDATE_6CLASS_PATH = BASE_DIR / "ai" / "models" / "candidates" / "wildlife_model_candidate_6class_rf.joblib"

FEATURES_6CLASS_CSV = BASE_DIR / "dataset" / "extracted_features_6class.csv"
REPORTS_DIR = BASE_DIR / "reports"
OUTPUT_REPORT_PATH = REPORTS_DIR / "phase2_6class_evaluation_report.json"

FEATURE_NAMES = [f"mfcc_mean_{i+1}" for i in range(20)] + \
                [f"mfcc_std_{i+1}" for i in range(20)] + \
                ["spectral_centroid_mean", "spectral_centroid_std",
                 "spectral_bandwidth_mean", "spectral_rolloff_mean",
                 "zero_crossing_rate_mean", "rms_energy_mean"]

TARGET_SR = 16000
WINDOW_SEC = 5.0
CONF_THRESH = 0.35
MARGIN_THRESH = 0.08


def apply_rejection_gate(probs, class_labels):
    """
    Applies the Phase 1 confidence and margin threshold.
    Returns: status ('ACCEPTED' or 'REJECTED'), predicted_class, top_conf, margin, reason
    """
    sorted_indices = np.argsort(probs)[::-1]
    top_idx = sorted_indices[0]
    second_idx = sorted_indices[1] if len(sorted_indices) > 1 else None

    top_conf = probs[top_idx]
    second_conf = probs[second_idx] if second_idx is not None else 0.0
    margin = top_conf - second_conf
    predicted_class = class_labels[top_idx]

    if top_conf < CONF_THRESH:
        return "REJECTED", predicted_class, top_conf, margin, f"Confidence {top_conf:.3f} < {CONF_THRESH:.2f}"
    elif margin < MARGIN_THRESH:
        return "REJECTED", predicted_class, top_conf, margin, f"Margin {margin:.3f} < {MARGIN_THRESH:.2f}"
    else:
        return "ACCEPTED", predicted_class, top_conf, margin, "Sufficient confidence & margin"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 80)
    print("ECO-ACOUSTIC HEALTH MONITOR: 6-CLASS MODEL EXPERIMENT & 3-WAY EVALUATION")
    print("=" * 80)

    # 1. Load data
    df = pd.read_csv(FEATURES_6CLASS_CSV)
    df["recording_id_str"] = df["recording_id"].astype(str)

    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    print(f"\n[+] Dataset Partitioning:")
    print(f"    Train Segments: {len(train_df)} across {train_df['recording_id_str'].nunique()} recordings")
    print(f"    Test Segments:  {len(test_df)} across {test_df['recording_id_str'].nunique()} recordings")
    print(f"    Classes: {sorted(df['species'].unique().tolist())}")

    X_train = train_df[FEATURE_NAMES].values.astype(np.float32)
    y_train = train_df["species"].values
    groups_train = train_df["recording_id_str"].values

    X_test = test_df[FEATURE_NAMES].values.astype(np.float32)
    y_test = test_df["species"].values
    groups_test = test_df["recording_id_str"].values

    # Check for leakage
    train_recs = set(groups_train)
    test_recs = set(groups_test)
    overlap = train_recs.intersection(test_recs)
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED! Overlapping recordings: {overlap}"
    print(f"    ✓ Zero-Leakage check passed: 0 overlapping recordings between train and test.")

    # 2. Stratified Group Cross-Validation on Train Split
    print("\n" + "-" * 70)
    print("STEP 1: 5-FOLD STRATIFIED GROUP CV ON 6-CLASS TRAINING SET")
    print("-" * 70)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs = []
    fold_f1s = []

    for fold, (trn_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups=groups_train), 1):
        clf_fold = RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=4,
            min_samples_split=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        clf_fold.fit(X_train[trn_idx], y_train[trn_idx])
        preds_val = clf_fold.predict(X_train[val_idx])
        acc_v = accuracy_score(y_train[val_idx], preds_val)
        f1_v = f1_score(y_train[val_idx], preds_val, average="macro", zero_division=0)
        fold_accs.append(acc_v)
        fold_f1s.append(f1_v)
        print(f"  Fold {fold}: Val Accuracy = {acc_v*100:.2f}%, Val Macro F1 = {f1_v*100:.2f}%")

    mean_cv_acc = np.mean(fold_accs)
    mean_cv_f1 = np.mean(fold_f1s)
    print(f"  Mean 5-Fold CV Accuracy: {mean_cv_acc*100:.2f}% (±{np.std(fold_accs)*100:.2f}%)")
    print(f"  Mean 5-Fold CV Macro F1: {mean_cv_f1*100:.2f}% (±{np.std(fold_f1s)*100:.2f}%)")

    # 3. Train full 6-Class candidate model on training split
    print("\n" + "-" * 70)
    print("STEP 2: TRAINING 6-CLASS CANDIDATE RANDOM FOREST")
    print("-" * 70)
    model_6class = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=4,
        min_samples_split=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model_6class.fit(X_train, y_train)

    # Save candidate model separately
    classes_6 = sorted(model_6class.classes_.tolist())
    candidate_6_payload = {
        "model": model_6class,
        "classes": classes_6,
        "feature_names": FEATURE_NAMES,
        "cv_accuracy": float(mean_cv_acc),
        "cv_macro_f1": float(mean_cv_f1),
        "train_recording_ids": sorted(list(train_recs)),
        "test_recording_ids": sorted(list(test_recs)),
        "config": {
            "n_estimators": 150,
            "max_depth": 18,
            "min_samples_leaf": 4,
            "min_samples_split": 8,
            "class_weight": "balanced",
            "classes_count": 6
        }
    }
    CANDIDATE_6CLASS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate_6_payload, CANDIDATE_6CLASS_PATH)
    print(f"  ✓ Saved 6-Class candidate model to: {CANDIDATE_6CLASS_PATH}")

    # 4. Load Models A & B for 3-way evaluation
    print("\n" + "-" * 70)
    print("STEP 3: 3-WAY COMPARATIVE EVALUATION ON HELD-OUT TEST SET")
    print("-" * 70)

    prod_payload = joblib.load(PROD_MODEL_PATH)
    cand5_payload = joblib.load(PHASE2_CANDIDATE_PATH)

    model_a = prod_payload["model"]
    classes_a = prod_payload["classes"]

    model_b = cand5_payload["model"]
    classes_b = cand5_payload["classes"]

    model_c = model_6class
    classes_c = classes_6

    # Test subsets:
    # A: All test segments (427 segments: 406 birds, 21 background)
    # B: Bird-only test segments (406 segments)
    # C: Background-only test segments (21 segments)
    bird_mask = y_test != "background"
    bg_mask = y_test == "background"

    X_test_birds = X_test[bird_mask]
    y_test_birds = y_test[bird_mask]

    X_test_bg = X_test[bg_mask]
    y_test_bg = y_test[bg_mask]

    print(f"  Held-out Test Counts:")
    print(f"    • Total Test Segments: {len(y_test)}")
    print(f"    • Bird Test Segments:  {len(y_test_birds)} (across 30 recordings)")
    print(f"    • Background Test Segs: {len(y_test_bg)} (across 8 recordings)")

    # Predictions & probabilities for all 3 models
    preds_a_all = model_a.predict(X_test)
    probs_a_all = model_a.predict_proba(X_test)

    preds_b_all = model_b.predict(X_test)
    probs_b_all = model_b.predict_proba(X_test)

    preds_c_all = model_c.predict(X_test)
    probs_c_all = model_c.predict_proba(X_test)

    # 4A. Bird-only Evaluation (5 original species)
    preds_a_birds = model_a.predict(X_test_birds)
    preds_b_birds = model_b.predict(X_test_birds)
    preds_c_birds = model_c.predict(X_test_birds)

    acc_a_birds = accuracy_score(y_test_birds, preds_a_birds)
    acc_b_birds = accuracy_score(y_test_birds, preds_b_birds)
    # For Model C, if it predicted background for a bird, it's incorrect
    acc_c_birds = accuracy_score(y_test_birds, preds_c_birds)

    f1_a_birds = f1_score(y_test_birds, preds_a_birds, average="macro", zero_division=0)
    f1_b_birds = f1_score(y_test_birds, preds_b_birds, average="macro", zero_division=0)
    f1_c_birds = f1_score(y_test_birds, preds_c_birds, labels=classes_a, average="macro", zero_division=0)

    print("\n--- BIRD-ONLY HELD-OUT PERFORMANCE (406 segments) ---")
    print(f"Model A (Prod 5-Class RF):       Accuracy = {acc_a_birds*100:.2f}%, Macro F1 = {f1_a_birds*100:.2f}%")
    print(f"Model B (Phase 2 Candidate RF):  Accuracy = {acc_b_birds*100:.2f}%, Macro F1 = {f1_b_birds*100:.2f}%")
    print(f"Model C (New 6-Class Candidate): Accuracy = {acc_c_birds*100:.2f}%, Macro F1 = {f1_c_birds*100:.2f}%")

    # 4B. Background Performance & False-Positive Bird Detections
    print("\n--- BACKGROUND TEST AUDIO EVALUATION (21 segments) ---")
    # Model A & B cannot predict 'background', so every prediction is a FALSE POSITIVE bird detection
    fp_a = len(preds_a_all[bg_mask])
    fp_b = len(preds_b_all[bg_mask])

    # Model C predictions on background
    preds_c_bg = preds_c_all[bg_mask]
    bg_correct_c = sum(1 for p in preds_c_bg if p == "background")
    bg_recall_c = bg_correct_c / len(preds_c_bg)
    fp_c = len(preds_c_bg) - bg_correct_c

    print(f"Model A (Prod 5-Class RF):       False-Positive Bird Detections: {fp_a}/{len(preds_c_bg)} (100.0% false alert rate)")
    print(f"Model B (Phase 2 Candidate RF):  False-Positive Bird Detections: {fp_b}/{len(preds_c_bg)} (100.0% false alert rate)")
    print(f"Model C (New 6-Class Candidate): Correct Background: {bg_correct_c}/{len(preds_c_bg)} ({bg_recall_c*100:.1f}%), False Bird Detections: {fp_c}/{len(preds_c_bg)} ({fp_c/len(preds_c_bg)*100:.1f}%)")

    # 4C. Overall 6-Class Evaluation for Model C
    acc_c_overall = accuracy_score(y_test, preds_c_all)
    f1_c_overall = f1_score(y_test, preds_c_all, average="macro", zero_division=0)
    print(f"\nModel C Overall 6-Class Held-Out Performance (All 427 segments):")
    print(f"  • Overall Accuracy: {acc_c_overall*100:.2f}%")
    print(f"  • Overall Macro F1: {f1_c_overall*100:.2f}%")

    # Per-class metrics for Model C
    report_c = classification_report(y_test, preds_c_all, output_dict=True, zero_division=0)
    print("\nPer-Class Breakdown (Model C - 6-Class):")
    for cls in classes_c:
        p = report_c[cls]["precision"] * 100
        r = report_c[cls]["recall"] * 100
        f1 = report_c[cls]["f1-score"] * 100
        sup = int(report_c[cls]["support"])
        print(f"  • {cls:<12}: Precision = {p:5.1f}%, Recall = {r:5.1f}%, F1 = {f1:5.1f}% (N={sup})")

    # Confusion matrix
    cm_c = confusion_matrix(y_test, preds_c_all, labels=classes_c)
    print("\nConfusion Matrix (Model C - 6-Class):")
    print(f"{'':<14} " + " ".join([f"{c[:4]:>6}" for c in classes_c]))
    for idx, true_c in enumerate(classes_c):
        row_str = " ".join([f"{cm_c[idx, j]:6d}" for j in range(len(classes_c))])
        print(f"{true_c:<14} {row_str}")

    # 5. Noise Robustness: Bird Calls Mixed with Rain, Wind, Engine
    print("\n" + "-" * 70)
    print("STEP 4: NOISE ROBUSTNESS EVALUATION (BIRD CALLS + NOISE)")
    print("-" * 70)

    # We select 10 clean test segments from birds (2 per species)
    # and mix with background noise at +10dB and +5dB SNR
    noise_types = ["rain", "wind", "engine"]
    bg_files = {
        "rain": BASE_DIR / "dataset" / "background" / "rain_1-17367-A-10.wav",
        "wind": BASE_DIR / "dataset" / "background" / "wind_1-137296-A-16.wav",
        "engine": BASE_DIR / "dataset" / "background" / "engine_1-18527-A-44.wav"
    }

    # Pick representative bird audio files from test set
    test_bird_recordings = {
        "peacock": BASE_DIR / "dataset" / "peacock" / "XC1096392.mp3",
        "asian_koel": BASE_DIR / "dataset" / "asian_koel" / "XC1173494.mp3",
        "house_crow": BASE_DIR / "dataset" / "house_crow" / "XC1107579.mp3",
        "bulbul": BASE_DIR / "dataset" / "bulbul" / "XC1104093.mp3",
        "myna": BASE_DIR / "dataset" / "myna" / "XC783988.mp3"
    }

    noise_results = []
    window_samples = int(WINDOW_SEC * TARGET_SR)

    for sp_name, sp_path in test_bird_recordings.items():
        if not sp_path.exists():
            continue
        y_bird, _ = librosa.load(str(sp_path), sr=TARGET_SR, mono=True)
        if len(y_bird) < window_samples:
            continue
        y_bird = librosa.util.normalize(y_bird[:window_samples])

        # Baseline clean prediction
        f_clean, _ = extract_acoustic_features(y_bird, sr=TARGET_SR)
        p_clean_a = model_a.predict([f_clean])[0]
        p_clean_b = model_b.predict([f_clean])[0]
        p_clean_c = model_c.predict([f_clean])[0]

        for n_type, n_path in bg_files.items():
            if not n_path.exists():
                continue
            y_noise, _ = librosa.load(str(n_path), sr=TARGET_SR, mono=True)
            if len(y_noise) < window_samples:
                continue
            y_noise = y_noise[:window_samples]
            # Normalize noise
            y_noise = y_noise / (np.std(y_noise) + 1e-6)

            for snr_db in [10, 5]:
                # Calculate noise scaling factor for target SNR
                bird_rms = np.std(y_bird)
                desired_noise_rms = bird_rms / (10 ** (snr_db / 20.0))
                y_mixed = y_bird + y_noise * desired_noise_rms
                y_mixed_norm = librosa.util.normalize(y_mixed)

                f_mixed, _ = extract_acoustic_features(y_mixed_norm, sr=TARGET_SR)
                pred_a = model_a.predict([f_mixed])[0]
                pred_b = model_b.predict([f_mixed])[0]
                pred_c = model_c.predict([f_mixed])[0]

                noise_results.append({
                    "species": sp_name,
                    "noise": n_type,
                    "snr_db": snr_db,
                    "true_label": sp_name,
                    "pred_a": pred_a,
                    "pred_b": pred_b,
                    "pred_c": pred_c,
                    "correct_a": pred_a == sp_name,
                    "correct_b": pred_b == sp_name,
                    "correct_c": pred_c == sp_name
                })

    df_noise = pd.DataFrame(noise_results)
    print(f"Total synthetic noise mixture evaluations: {len(df_noise)}")
    for snr in [10, 5]:
        sub = df_noise[df_noise["snr_db"] == snr]
        acc_a = sub["correct_a"].mean() * 100
        acc_b = sub["correct_b"].mean() * 100
        acc_c = sub["correct_c"].mean() * 100
        print(f"  SNR +{snr:2d} dB: Model A = {acc_a:5.1f}%, Model B = {acc_b:5.1f}%, Model C = {acc_c:5.1f}% accuracy")

    # 6. Out-of-Distribution Unknown Animals (Dog, Cat)
    print("\n" + "-" * 70)
    print("STEP 5: OUT-OF-DISTRIBUTION UNKNOWN ANIMAL EVALUATION")
    print("-" * 70)
    unknown_files = [
        ("Dog", BASE_DIR / "dataset" / "unknown_animals" / "unknown_dog_1-100032-A-0.wav"),
        ("Cat", BASE_DIR / "dataset" / "unknown_animals" / "unknown_cat_1-34094-A-5.wav")
    ]
    unknown_results = []
    for u_name, u_path in unknown_files:
        if not u_path.exists():
            continue
        y_u, _ = librosa.load(str(u_path), sr=TARGET_SR, mono=True)
        y_u_norm = librosa.util.normalize(y_u[:window_samples])
        f_u, _ = extract_acoustic_features(y_u_norm, sr=TARGET_SR)

        prob_a = model_a.predict_proba([f_u])[0]
        prob_b = model_b.predict_proba([f_u])[0]
        prob_c = model_c.predict_proba([f_u])[0]

        stat_a, pred_a, c_a, m_a, r_a = apply_rejection_gate(prob_a, classes_a)
        stat_b, pred_b, c_b, m_b, r_b = apply_rejection_gate(prob_b, classes_b)
        stat_c, pred_c, c_c, m_c, r_c = apply_rejection_gate(prob_c, classes_c)

        print(f"  {u_name}:")
        print(f"    • Model A (Prod): Predicted '{pred_a}' (Conf: {c_a:.3f}, Margin: {m_a:.3f}) -> Rejection Gate: {stat_a}")
        print(f"    • Model B (Cand): Predicted '{pred_b}' (Conf: {c_b:.3f}, Margin: {m_b:.3f}) -> Rejection Gate: {stat_b}")
        print(f"    • Model C (6-Cl): Predicted '{pred_c}' (Conf: {c_c:.3f}, Margin: {m_c:.3f}) -> Rejection Gate: {stat_c}")
        unknown_results.append({
            "animal": u_name,
            "model_a": {"pred": pred_a, "conf": float(c_a), "gate": stat_a},
            "model_b": {"pred": pred_b, "conf": float(c_b), "gate": stat_b},
            "model_c": {"pred": pred_c, "conf": float(c_c), "gate": stat_c}
        })

    # 7. Rejection Gate Performance on Full Held-Out Test Set
    print("\n" + "-" * 70)
    print("STEP 6: REJECTION GATE PERFORMANCE (Conf >= 0.35, Margin >= 0.08)")
    print("-" * 70)

    def evaluate_gate_on_dataset(model, classes, X, y):
        probs = model.predict_proba(X)
        accepted_correct = 0
        accepted_total = 0
        rejected_total = 0
        rejection_reasons = {}

        for i in range(len(y)):
            p = probs[i]
            true_l = y[i]
            status, pred_l, conf, margin, reason = apply_rejection_gate(p, classes)
            if status == "ACCEPTED":
                accepted_total += 1
                if pred_l == true_l:
                    accepted_correct += 1
            else:
                rejected_total += 1
                reason_type = "Low Confidence" if "Confidence" in reason else "Low Margin"
                rejection_reasons[reason_type] = rejection_reasons.get(reason_type, 0) + 1

        coverage = accepted_total / len(y) * 100
        acc_accepted = (accepted_correct / accepted_total * 100) if accepted_total > 0 else 0.0
        rejection_rate = rejected_total / len(y) * 100

        return {
            "total_segments": len(y),
            "accepted_count": accepted_total,
            "accepted_accuracy": round(acc_accepted, 2),
            "coverage_pct": round(coverage, 2),
            "rejected_count": rejected_total,
            "rejection_rate_pct": round(rejection_rate, 2),
            "rejection_reasons": rejection_reasons
        }

    gate_a = evaluate_gate_on_dataset(model_a, classes_a, X_test, y_test)
    gate_b = evaluate_gate_on_dataset(model_b, classes_b, X_test, y_test)
    gate_c = evaluate_gate_on_dataset(model_c, classes_c, X_test, y_test)

    print(f"Model A (Prod 5-Class RF):")
    print(f"  • Accepted Accuracy: {gate_a['accepted_accuracy']}% | Coverage: {gate_a['coverage_pct']}% | Rejection Rate: {gate_a['rejection_rate_pct']}% | Reasons: {gate_a['rejection_reasons']}")
    print(f"Model B (Phase 2 Candidate RF):")
    print(f"  • Accepted Accuracy: {gate_b['accepted_accuracy']}% | Coverage: {gate_b['coverage_pct']}% | Rejection Rate: {gate_b['rejection_rate_pct']}% | Reasons: {gate_b['rejection_reasons']}")
    print(f"Model C (New 6-Class Candidate):")
    print(f"  • Accepted Accuracy: {gate_c['accepted_accuracy']}% | Coverage: {gate_c['coverage_pct']}% | Rejection Rate: {gate_c['rejection_rate_pct']}% | Reasons: {gate_c['rejection_reasons']}")

    # 8. Save structured results to reports
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    full_report = {
        "model_a_production": {
            "path": str(PROD_MODEL_PATH),
            "classes": classes_a,
            "bird_test_accuracy": round(float(acc_a_birds * 100), 2),
            "bird_test_macro_f1": round(float(f1_a_birds * 100), 2),
            "background_false_positive_rate": 100.0,
            "gate": gate_a
        },
        "model_b_phase2_candidate": {
            "path": str(PHASE2_CANDIDATE_PATH),
            "classes": classes_b,
            "bird_test_accuracy": round(float(acc_b_birds * 100), 2),
            "bird_test_macro_f1": round(float(f1_b_birds * 100), 2),
            "background_false_positive_rate": 100.0,
            "gate": gate_b
        },
        "model_c_6class_candidate": {
            "path": str(CANDIDATE_6CLASS_PATH),
            "classes": classes_c,
            "cv_accuracy": round(float(mean_cv_acc * 100), 2),
            "cv_macro_f1": round(float(mean_cv_f1 * 100), 2),
            "bird_test_accuracy": round(float(acc_c_birds * 100), 2),
            "bird_test_macro_f1": round(float(f1_c_birds * 100), 2),
            "overall_test_accuracy": round(float(acc_c_overall * 100), 2),
            "overall_test_macro_f1": round(float(f1_c_overall * 100), 2),
            "background_recall": round(float(bg_recall_c * 100), 2),
            "background_precision": round(float(report_c["background"]["precision"] * 100), 2),
            "background_false_positive_detections": fp_c,
            "classification_report": report_c,
            "confusion_matrix": cm_c.tolist(),
            "gate": gate_c
        },
        "noise_mixture_results": df_noise.to_dict(orient="records"),
        "unknown_animals": unknown_results
    }

    with open(OUTPUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print(f"\n[+] Full comparative evaluation report saved to: {OUTPUT_REPORT_PATH}")
    print("\n" + "=" * 80)
    print("ALL EVALUATION SUITES COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
