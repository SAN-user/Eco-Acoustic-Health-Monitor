"""
Extract 46-dimensional Librosa acoustic features for the 6th background class
and combine with the original 5-species dataset into dataset/extracted_features_6class.csv.
The original dataset/extracted_features.csv is kept 100% untouched.
"""

import json
import sys
from pathlib import Path
import librosa
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai.models.wildlife_model import extract_acoustic_features

ORIG_CSV_PATH = BASE_DIR / "dataset" / "extracted_features.csv"
OUTPUT_6CLASS_CSV = BASE_DIR / "dataset" / "extracted_features_6class.csv"
BACKGROUND_DIR = BASE_DIR / "dataset" / "background"
METADATA_FILE = BACKGROUND_DIR / "metadata.json"

WINDOW_SEC = 5.0
HOP_SEC = 2.5
TARGET_SR = 16000

FEATURE_NAMES = [f"mfcc_mean_{i+1}" for i in range(20)] + \
                [f"mfcc_std_{i+1}" for i in range(20)] + \
                ["spectral_centroid_mean", "spectral_centroid_std",
                 "spectral_bandwidth_mean", "spectral_rolloff_mean",
                 "zero_crossing_rate_mean", "rms_energy_mean"]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 70)
    print("STEP 2: FEATURE EXTRACTION FOR 6-CLASS EXPERIMENT")
    print("=" * 70)

    # 1. Load existing 5-species feature dataframe
    df_orig = pd.read_csv(ORIG_CSV_PATH)
    print(f"[+] Loaded existing 5-species features: {len(df_orig)} segments across 5 classes.")
    print(f"    Species breakdown:\n{df_orig['species'].value_counts()}")

    # 2. Load background metadata
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        bg_metadata = json.load(f)

    print(f"\n[+] Extracting features from {len(bg_metadata)} background audio files...")
    window_samples = int(WINDOW_SEC * TARGET_SR)
    hop_samples = int(HOP_SEC * TARGET_SR)

    bg_rows = []
    failed_files = 0

    for item in bg_metadata:
        file_p = BACKGROUND_DIR / item["filename"]
        rec_id = item["src_file"]  # Unique recording ID (e.g. Freesound ID or SYNTH_...)
        cat = item["category"]

        if not file_p.exists():
            print(f"   [!] File missing: {file_p}")
            failed_files += 1
            continue

        try:
            y, sr = librosa.load(str(file_p), sr=TARGET_SR, mono=True)
            if y is None or len(y) < 2048:
                print(f"   [!] File too short: {file_p.name}")
                failed_files += 1
                continue

            # In the original pipeline, y is normalized before segment slicing
            # For pure digital silence, y is all zeros so normalization is handled safely
            max_abs = np.max(np.abs(y))
            if max_abs > 1e-6:
                y_norm = librosa.util.normalize(y)
            else:
                y_norm = y

            total_samples = len(y_norm)
            if total_samples <= window_samples:
                segments = [(0, total_samples)]
            else:
                segments = []
                start = 0
                while start + window_samples <= total_samples:
                    segments.append((start, start + window_samples))
                    start += hop_samples

            for seg_idx, (start, end) in enumerate(segments):
                seg_waveform = y_norm[start:end]
                if len(seg_waveform) < 2048:
                    continue

                feat_vec, _ = extract_acoustic_features(seg_waveform, sr=sr)
                if len(feat_vec) != 46:
                    continue

                row = {
                    "recording_id": str(rec_id),
                    "species": "background",
                    "filename": item["filename"],
                    "segment_index": seg_idx,
                    "start_sec": round(start / float(sr), 2),
                    "end_sec": round(end / float(sr), 2),
                    "subcategory": cat,
                    "split": item.get("split", "train")
                }
                for f_name, f_val in zip(FEATURE_NAMES, feat_vec):
                    row[f_name] = float(f_val)

                bg_rows.append(row)

        except Exception as e:
            print(f"   ❌ Extraction error for {file_p.name}: {e}")
            failed_files += 1

    df_bg = pd.DataFrame(bg_rows)
    print(f"\n[+] Extracted {len(df_bg)} background segments from {len(bg_metadata) - failed_files} files.")
    print(f"    Background segments by category:\n{df_bg['subcategory'].value_counts()}")
    print(f"    Background segments by split:\n{df_bg['split'].value_counts()}")

    # 3. Combine with original 5-species dataset
    # Add empty subcategory and split columns to df_orig for clean concatenation
    df_orig["recording_id"] = df_orig["recording_id"].astype(str)
    df_orig["subcategory"] = "wildlife"
    
    # We know the test recording IDs from the existing models
    import joblib
    prod_payload = joblib.load(BASE_DIR / "ai" / "models" / "wildlife_model.joblib")
    test_rec_ids = set(str(x) for x in prod_payload["test_recording_ids"])
    df_orig["split"] = df_orig["recording_id"].apply(lambda x: "test" if x in test_rec_ids else "train")

    combined_df = pd.concat([df_orig, df_bg], ignore_index=True)
    combined_df.to_csv(OUTPUT_6CLASS_CSV, index=False)
    print(f"\n[+] Saved 6-class features dataset to: {OUTPUT_6CLASS_CSV}")
    print(f"    Total combined segments: {len(combined_df)}")
    print(f"    Species breakdown:\n{combined_df['species'].value_counts()}")
    print(f"    Split breakdown:\n{combined_df.groupby(['species', 'split'])['recording_id'].nunique()}")

    print("\n" + "=" * 70)
    print("STEP 2 COMPLETE: 6-CLASS FEATURE EXTRACTION SUCCESSFUL")
    print("=" * 70)


if __name__ == "__main__":
    main()
