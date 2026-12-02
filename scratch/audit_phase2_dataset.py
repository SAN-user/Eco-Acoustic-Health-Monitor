"""
Phase 2A Dataset & Feature Extraction Audit Script.
Inspects:
- Exact file counts, file sizes, audio formats, durations per species.
- Metadata in dataset/metadata.json (Xeno-Canto recordist, location, license, quality).
- Segment-level distribution in dataset/extracted_features.csv.
- Checks for duplicate recording IDs or audio files across species.
- Grouping integrity and segment duration statistics.
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure UTF-8 stdout
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
METADATA_FILE = DATASET_DIR / "metadata.json"
FEATURES_CSV = DATASET_DIR / "extracted_features.csv"
MODEL_PATH = BASE_DIR / "ai" / "models" / "wildlife_model.joblib"

print("=" * 70)
print("PHASE 2A: DATASET AND METADATA AUDIT")
print("=" * 70)

# 1. Directory & Audio Files
species_dirs = [d for d in DATASET_DIR.iterdir() if d.is_dir()]
print(f"Species directories found: {[d.name for d in species_dirs]}")

file_stats = {}
all_rec_ids = {}

for sdir in sorted(species_dirs):
    sp = sdir.name
    audio_files = sorted(list(sdir.glob("*.mp3")) + list(sdir.glob("*.wav")))
    file_stats[sp] = {
        "count": len(audio_files),
        "files": [f.name for f in audio_files],
        "stems": [f.stem for f in audio_files]
    }
    for f in audio_files:
        stem = f.stem
        if stem in all_rec_ids:
            all_rec_ids[stem].append(sp)
        else:
            all_rec_ids[stem] = [sp]

print("\n1. Recording Counts per Class Folder:")
for sp, data in file_stats.items():
    print(f"  • {sp:<15}: {data['count']} audio files")

# Check for duplicates across classes
duplicates_across = {k: v for k, v in all_rec_ids.items() if len(v) > 1}
print(f"\n2. Duplicate Recordings Across Species Classes: {len(duplicates_across)}")
if duplicates_across:
    print(f"   Duplicate recording IDs: {duplicates_across}")
else:
    print("   [Clean] No recording IDs appear in more than one species folder.")

# 2. Metadata Inspection
if METADATA_FILE.exists():
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    print(f"\n3. Metadata File Inspection ({METADATA_FILE.name}):")
    print(f"   Total entries: {len(meta_data)}")
    if isinstance(meta_data, list) and len(meta_data) > 0:
        sample = meta_data[0]
        print(f"   Sample keys: {list(sample.keys())}")
        
        # Check quality distribution, locations, recordists
        qualities = [item.get("recording_quality", "N/A") for item in meta_data]
        countries = [item.get("country", item.get("location", "N/A")) for item in meta_data]
        recordists = [item.get("recordist", item.get("author", "N/A")) for item in meta_data]
        
        print(f"   Quality field values: {pd.Series(qualities).value_counts().to_dict()}")
        print(f"   Unique recordists: {len(set(recordists))}")
        print(f"   Top recordists: {pd.Series(recordists).value_counts().head(5).to_dict()}")
    elif isinstance(meta_data, dict):
        print(f"   Top-level keys: {list(meta_data.keys())[:10]}")
else:
    print("\n3. Metadata file not found!")

# 3. Features CSV & Segment Distribution
if FEATURES_CSV.exists():
    df = pd.read_csv(FEATURES_CSV)
    print(f"\n4. Extracted Features CSV ({FEATURES_CSV.name}):")
    print(f"   Total rows (segments): {len(df)}")
    print(f"   Total columns: {len(df.columns)}")
    print(f"   Unique recording_id count: {df['recording_id'].nunique()}")
    
    # Class breakdown
    seg_breakdown = df.groupby("species").agg(
        recordings=("recording_id", "nunique"),
        segments=("recording_id", "count"),
        min_start=("start_sec", "min"),
        max_end=("end_sec", "max")
    )
    print("\n   Class Breakdown in CSV:")
    print(seg_breakdown)
    
    # Check segment duration
    df["seg_dur"] = df["end_sec"] - df["start_sec"]
    print(f"\n   Segment Duration Stats (seconds):")
    print(df["seg_dur"].describe().to_dict())
    
    # Imbalance Ratio
    seg_counts = df["species"].value_counts()
    max_segs = seg_counts.max()
    min_segs = seg_counts.min()
    print(f"\n   Segment Imbalance Ratio: {max_segs} / {min_segs} = {max_segs / min_segs:.2f}x")
    print(f"   (Max segments: {seg_counts.idxmax()}={max_segs}, Min segments: {seg_counts.idxmin()}={min_segs})")

# 4. Check Current Model Payload Splits
if MODEL_PATH.exists():
    import joblib
    payload = joblib.load(MODEL_PATH)
    print(f"\n5. Existing Serialized Model Split Stats:")
    print(f"   Train recordings: {payload.get('train_recordings_count')} | Test recordings: {payload.get('test_recordings_count')}")
    print(f"   Train segments:   {payload.get('train_segments_count')} | Test segments:   {payload.get('test_segments_count')}")
    print(f"   Train recs per class: {payload.get('train_recs_per_class')}")
    print(f"   Test recs per class:  {payload.get('test_recs_per_class')}")
    print(f"   Train segs per class: {payload.get('train_segs_per_class')}")
    print(f"   Test segs per class:  {payload.get('test_segs_per_class')}")

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)
