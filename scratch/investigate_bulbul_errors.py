"""
Deep Investigation into Red-vented Bulbul Misclassification.
Analyzes:
1. Which specific Bulbul recordings are in the test set.
2. Per-recording segment counts, durations, and predictions.
3. Feature distribution comparison (Bulbul vs Asian Koel vs Hill Myna):
   - Spectral Centroid Mean & Std
   - Spectral Bandwidth
   - Spectral Rolloff
   - Zero Crossing Rate
   - RMS Energy
   - MFCC profiles
4. Root causes of the 90 Koel and 35 Myna misclassifications.
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
PROD_MODEL_PATH = BASE_DIR / "ai" / "models" / "wildlife_model.joblib"
FEATURES_CSV = BASE_DIR / "dataset" / "extracted_features.csv"
DATASET_DIR = BASE_DIR / "dataset"

print("=" * 70)
print("INVESTIGATING RED-VENTED BULBUL CLASSIFICATION ERRORS")
print("=" * 70)

# Load data and model
payload = joblib.load(PROD_MODEL_PATH)
clf = payload["model"]
classes = payload["classes"]
feature_names = payload["feature_names"]
test_rec_ids = [str(x) for x in payload["test_recording_ids"]]

df = pd.read_csv(FEATURES_CSV)
df["recording_id_str"] = df["recording_id"].astype(str)

# 1. Filter for Bulbul test recordings
bulbul_test_df = df[(df["species"] == "bulbul") & (df["recording_id_str"].isin(test_rec_ids))].copy()
bulbul_train_df = df[(df["species"] == "bulbul") & (~df["recording_id_str"].isin(test_rec_ids))].copy()

bulbul_test_recs = bulbul_test_df["recording_id_str"].unique().tolist()
print(f"[+] Total Bulbul test recordings: {len(bulbul_test_recs)}")
print(f"[+] Recording IDs: {bulbul_test_recs}")

# 2. Inspect per-recording predictions
X_b_test = bulbul_test_df[feature_names].values.astype(np.float32)
y_b_test = bulbul_test_df["species"].values
preds_b_test = clf.predict(X_b_test)
bulbul_test_df["predicted"] = preds_b_test

print("\n--- PER-RECORDING PERFORMANCE FOR BULBUL TEST SET ---")
for rec_id in bulbul_test_recs:
    rec_subset = bulbul_test_df[bulbul_test_df["recording_id_str"] == rec_id]
    num_segs = len(rec_subset)
    pred_counts = rec_subset["predicted"].value_counts().to_dict()
    correct = pred_counts.get("bulbul", 0)
    acc = correct / num_segs * 100
    
    # Check max duration
    max_sec = rec_subset["end_sec"].max()
    print(f"\nRecording ID: {rec_id}")
    print(f"  • Segments: {num_segs} ({max_sec:.1f} seconds total audio)")
    print(f"  • Predictions breakdown: {pred_counts}")
    print(f"  • Accuracy on this recording: {acc:.1f}% ({correct}/{num_segs})")

# 3. Overall Bulbul test confusion
overall_counts = bulbul_test_df["predicted"].value_counts().to_dict()
print(f"\nTotal Bulbul test predictions across all 151 segments:")
print(f"  {overall_counts}")

# 4. Feature distribution comparison (Bulbul vs Koel vs Myna)
key_features = [
    "spectral_centroid_mean", "spectral_centroid_std",
    "spectral_bandwidth_mean", "spectral_rolloff_mean",
    "zero_crossing_rate_mean", "rms_energy_mean",
    "mfcc_mean_1", "mfcc_mean_2", "mfcc_mean_3", "mfcc_mean_4"
]

print("\n--- FEATURE COMPARISON: BULBUL vs ASIAN KOEL vs HILL MYNA (FULL DATASET) ---")
feature_summary = df[df["species"].isin(["bulbul", "asian_koel", "myna"])].groupby("species")[key_features].mean()
print(feature_summary.T)

# 5. Check misclassified Bulbul segments vs correct Bulbul segments
print("\n--- MISCLASSIFIED BULBUL TEST SEGMENTS vs CORRECT BULBUL TEST SEGMENTS ---")
b_correct = bulbul_test_df[bulbul_test_df["predicted"] == "bulbul"]
b_as_koel = bulbul_test_df[bulbul_test_df["predicted"] == "asian_koel"]
b_as_myna = bulbul_test_df[bulbul_test_df["predicted"] == "myna"]

comparison_df = pd.DataFrame({
    "Correct Bulbul (N=25)": b_correct[key_features].mean(),
    "Bulbul->Koel (N=88)": b_as_koel[key_features].mean(),
    "Bulbul->Myna (N=38)": b_as_myna[key_features].mean(),
    "True Koel Mean": df[df["species"] == "asian_koel"][key_features].mean(),
    "True Myna Mean": df[df["species"] == "myna"][key_features].mean(),
})
print(comparison_df.round(2))

print("\n" + "=" * 70)
print("BULBUL INVESTIGATION COMPLETE")
print("=" * 70)
