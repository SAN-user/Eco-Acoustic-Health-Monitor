"""
Eco-Acoustic Health Monitor (EAHM) - Phase 7E.4 Asian Koel Review Workflow Validation
Validates recording duration, Audacity parser contract, anti-fabrication guards,
and queue integrity without mutating production code or datasets.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import librosa

REPO_DIR = Path(r"c:\Users\HP\Desktop\Eco-Acoustic")
sys.path.insert(0, str(REPO_DIR))

from scratch.annotation_tool import (
    QUEUE_PATH,
    load_queue,
    parse_audacity_labels,
    validate_interval,
    VALID_STATUSES,
    TARGET_SPECIES_KEYS
)

PILOT_JSON_PATH = REPO_DIR / "scratch/phase7e2_annotation_pilot.json"
EXPECTED_QUEUE_HASH = "6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff"
KOEL_AUDIO_PATH = REPO_DIR / "dataset/asian_koel/XC1069297.mp3"

def get_queue_hash():
    with open(QUEUE_PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def validate_koel_review_workflow():
    print("\n========================================================")
    print("  EAHM PHASE 7E.4: ASIAN KOEL REVIEW WORKFLOW AUDIT     ")
    print("========================================================")
    
    # 1. Queue integrity check
    q_hash = get_queue_hash()
    print(f"1. Queue Integrity Check:")
    print(f"   SHA256: {q_hash}")
    assert q_hash == EXPECTED_QUEUE_HASH, f"Queue integrity violation! Expected {EXPECTED_QUEUE_HASH}, got {q_hash}"
    print(f"   [PASS] Primary queue is 100% byte-for-byte identical to baseline.")
    
    # 2. Confirm audio duration from actual file
    assert KOEL_AUDIO_PATH.exists(), f"Missing audio file: {KOEL_AUDIO_PATH}"
    dur_exact = float(librosa.get_duration(path=str(KOEL_AUDIO_PATH)))
    sr = int(librosa.get_samplerate(str(KOEL_AUDIO_PATH)))
    print(f"\n2. Physical Audio Properties ({KOEL_AUDIO_PATH.name}):")
    print(f"   Exact Duration: {dur_exact:.6f}s")
    print(f"   Sample Rate:    {sr} Hz")
    print(f"   File Size:      {os.path.getsize(KOEL_AUDIO_PATH)} bytes")
    assert 12.94 <= dur_exact <= 12.96, f"Unexpected audio duration: {dur_exact}s"
    print(f"   [PASS] Physical duration confirmed: 12.947s (~12.95s).")

    # 3. Check Audacity parser capability and contract
    print(f"\n3. Audacity Label Parser Capability Audit:")
    import inspect
    sig = inspect.signature(parse_audacity_labels)
    params = list(sig.parameters.keys())
    print(f"   Function signature: parse_audacity_labels{sig}")
    expected_params = ["label_input", "recording_id", "reviewer_id", "recording_duration_sec", "default_label", "default_status"]
    for p in expected_params:
        assert p in params, f"Missing parameter '{p}' in parse_audacity_labels"
    print(f"   [PASS] All expected parameters present: {expected_params}")

    # Test parser with compliant candidate labels (ensuring status remains CANDIDATE_AWAITING_REVIEW)
    test_labels = "1.25\t1.65\tasian_koel\n1.80\t2.25\tkoel\n"
    records, errors = parse_audacity_labels(
        label_input=test_labels,
        recording_id="XC1069297",
        reviewer_id="human_reviewer_test",
        recording_duration_sec=round(dur_exact, 2),
        default_status="CANDIDATE_AWAITING_REVIEW"
    )
    assert len(errors) == 0, f"Unexpected parser errors: {errors}"
    assert len(records) == 2, f"Expected 2 records, got {len(records)}"
    for r in records:
        assert r["annotation_status"] == "CANDIDATE_AWAITING_REVIEW", f"Status must be candidate, got {r['annotation_status']}"
        assert r["recording_id"] == "XC1069297"
    print(f"   [PASS] Compliant label parsing functional; sets CANDIDATE_AWAITING_REVIEW status.")

    # Test parser error bounds rejection
    exceed_label = "1.25\t13.50\tasian_koel\n"
    bad_recs, bad_errs = parse_audacity_labels(
        label_input=exceed_label,
        recording_id="XC1069297",
        reviewer_id="human_reviewer_test",
        recording_duration_sec=round(dur_exact, 2),
        default_status="CANDIDATE_AWAITING_REVIEW"
    )
    assert len(bad_errs) == 1 and "exceeds file duration" in bad_errs[0], f"Failed to reject exceeding duration: {bad_errs}"
    print(f"   [PASS] Out-of-bounds timestamp (13.50s > 12.95s) strictly rejected.")

    # 4. Invariant checks on Pilot JSON
    print(f"\n4. Pilot Session Invariants Check ({PILOT_JSON_PATH.name}):")
    with open(PILOT_JSON_PATH, "r", encoding="utf-8") as f:
        pilot_data = json.load(f)
        
    summary = pilot_data.get("pilot_summary", {})
    verified_positives = summary.get("verified_positive_intervals_count", -1)
    assert verified_positives == 0, f"Verified positives must be 0, found {verified_positives}"
    print(f"   [PASS] Verified positive count is strictly {verified_positives}.")

    koel_entry = next((r for r in pilot_data.get("selected_recordings", []) if r.get("recording_id") == "XC1069297"), None)
    assert koel_entry is not None, "XC1069297 missing from selected_recordings"
    koel_obs = koel_entry.get("human_listening_observation", {})
    assert koel_obs.get("discrete_call_intervals_provided") is False, "Violation: discrete calls must remain unprovided"
    assert koel_obs.get("independent_verification") is False, "Violation: independent verification must be False"
    print(f"   [PASS] XC1069297 observation preserved as unsegmented provisional envelope without synthetic calls.")

    print("\n========================================================")
    print("  PHASE 7E.4 WORKFLOW AUDIT: ALL CHECKS PASSED          ")
    print("========================================================\n")
    return True

if __name__ == "__main__":
    validate_koel_review_workflow()
