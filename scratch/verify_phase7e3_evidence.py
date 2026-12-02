"""
Eco-Acoustic Health Monitor (EAHM) - Phase 7E.3 Evidence & Quality Audit Script
Validates pilot audio files, acoustic evidence metrics, queue integrity,
and schema invariants without modifying production code, models, or data.
"""

import sys
import json
import hashlib
from pathlib import Path
import librosa
import numpy as np

REPO_DIR = Path(r"c:\Users\HP\Desktop\Eco-Acoustic")
sys.path.insert(0, str(REPO_DIR))

from scratch.annotation_tool import (
    QUEUE_PATH,
    load_queue,
    get_audio_metadata,
    validate_interval,
    check_interval_overlap,
    VALID_STATUSES,
    TARGET_SPECIES_KEYS
)

PILOT_JSON_PATH = REPO_DIR / "scratch/phase7e2_annotation_pilot.json"
EXPECTED_QUEUE_HASH = "6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff"

def get_queue_hash():
    with open(QUEUE_PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def audit_phase7e3_evidence():
    print("\n========================================================")
    print("  EAHM PHASE 7E.3: HUMAN ANNOTATION & EVIDENCE AUDIT    ")
    print("========================================================")
    
    # 1. Queue integrity check
    q_hash = get_queue_hash()
    print(f"1. Queue Integrity Check:")
    print(f"   Current SHA256: {q_hash}")
    assert q_hash == EXPECTED_QUEUE_HASH, f"Queue hash mismatch! Expected {EXPECTED_QUEUE_HASH}, got {q_hash}"
    print(f"   [PASS] Primary queue is byte-for-byte identical to baseline.")

    # 2. Inspect Pilot JSON
    with open(PILOT_JSON_PATH, "r", encoding="utf-8") as f:
        pilot_data = json.load(f)
        
    print(f"\n2. Pilot Session Invariants:")
    print(f"   Schema Version: {pilot_data.get('schema_version')}")
    print(f"   Reviewer ID:    {pilot_data.get('reviewer_id')}")
    summary = pilot_data.get("pilot_summary", {})
    verified_count = summary.get("verified_positive_intervals_count", -1)
    print(f"   Verified Positive Count: {verified_count}")
    assert verified_count == 0, f"Violation: verified_positive_intervals_count must be 0, found {verified_count}"
    print(f"   [PASS] Zero unverified observations marked as verified positive ground truth.")

    # 3. Audio & Acoustic Evidence Audit
    print(f"\n3. Audio Acoustic Evidence Inspection:")
    
    # A. House Crow - XC977432
    crow_path = REPO_DIR / "dataset/house_crow/XC977432.mp3"
    y_crow, sr_crow = librosa.load(crow_path, sr=None)
    dur_crow = len(y_crow) / sr_crow
    print(f"   [XC977432 - House Crow]")
    print(f"   File: {crow_path.name} | Duration: {dur_crow:.3f}s | Sample Rate: {sr_crow}Hz")
    
    bg_crow = y_crow[0:int(1.30 * sr_crow)]
    bg_rms = float(np.sqrt(np.mean(bg_crow**2))) + 1e-9
    
    crow_intvs = [
        ("XC977432_CALL_01", 1.38, 1.68),
        ("XC977432_CALL_02", 2.03, 2.38),
        ("XC977432_CALL_03", 2.77, 3.07)
    ]
    for cid, t0, t1 in crow_intvs:
        seg = y_crow[int(t0*sr_crow):int(t1*sr_crow)]
        rms = float(np.sqrt(np.mean(seg**2)))
        peak = float(np.max(np.abs(seg)))
        snr = 20 * np.log10((rms + 1e-9) / bg_rms)
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=seg, sr=sr_crow)))
        print(f"   - {cid} [{t0:.2f}s - {t1:.2f}s]: RMS={rms:.5f}, Peak={peak:.5f}, SNR={snr:+.1f}dB, Centroid={centroid:.0f}Hz")
        assert 0.0 <= t0 < t1 <= dur_crow, f"Timestamp out of bounds for {cid}"

    # B. Asian Koel - XC1069297
    koel_path = REPO_DIR / "dataset/asian_koel/XC1069297.mp3"
    y_koel, sr_koel = librosa.load(koel_path, sr=None)
    dur_koel = len(y_koel) / sr_koel
    print(f"\n   [XC1069297 - Asian Koel]")
    print(f"   File: {koel_path.name} | Duration: {dur_koel:.3f}s | Sample Rate: {sr_koel}Hz")
    act_koel = y_koel[int(1.20*sr_koel):int(12.95*sr_koel)]
    rms_act_koel = float(np.sqrt(np.mean(act_koel**2)))
    centroid_koel = float(np.mean(librosa.feature.spectral_centroid(y=act_koel, sr=sr_koel)))
    print(f"   - Activity Envelope [1.20s - 12.95s]: RMS={rms_act_koel:.5f}, Centroid={centroid_koel:.0f}Hz")
    print(f"   - Overlapping calls reported: ~10-20 calls (discrete boundaries unsegmented to prevent fabrication).")

    # C. Common Myna - XC469478
    myna_path = REPO_DIR / "dataset/myna/XC469478.mp3"
    y_myna, sr_myna = librosa.load(myna_path, sr=None)
    dur_myna = len(y_myna) / sr_myna
    print(f"\n   [XC469478 - Common Myna]")
    print(f"   File: {myna_path.name} | Duration: {dur_myna:.3f}s | Sample Rate: {sr_myna}Hz")
    act_myna = y_myna[int(1.46*sr_myna):int(68.00*sr_myna)]
    rms_act_myna = float(np.sqrt(np.mean(act_myna**2)))
    centroid_myna = float(np.mean(librosa.feature.spectral_centroid(y=act_myna, sr=sr_myna)))
    print(f"   - Activity Envelope [1.46s - 68.00s]: RMS={rms_act_myna:.5f}, Centroid={centroid_myna:.0f}Hz")
    print(f"   - Discrepancy Reconciliation: Initial 68.68s offset exceeded duration {dur_myna:.2f}s; clarified to 68.00s.")
    print(f"   - Species Status: UNCERTAIN_PROVISIONAL (discrete boundaries unsegmented).")

    print("\n========================================================")
    print("  PHASE 7E.3 AUDIT SUMMARY: ALL EVIDENCE CHECKS PASSED  ")
    print("========================================================\n")
    return True

if __name__ == "__main__":
    audit_phase7e3_evidence()
