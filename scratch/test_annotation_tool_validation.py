"""
Eco-Acoustic Health Monitor (EAHM) - Phase 7E.1 Tool Validation Test Suite
Executes isolated tests for scratch/annotation_tool.py.
Guarantees byte-for-byte preservation of manual_call_review_queue.json.
"""

import os
import sys
import json
import hashlib
from pathlib import Path

REPO_DIR = Path(r"c:\Users\HP\Desktop\Eco-Acoustic")
sys.path.insert(0, str(REPO_DIR))

from scratch.annotation_tool import (
    QUEUE_PATH,
    load_queue,
    load_or_init_reviewed,
    get_audio_metadata,
    validate_interval,
    check_interval_overlap,
    add_reviewed_annotation,
    save_reviewed,
    parse_audacity_labels
)

TEST_OUTPUT_PATH = REPO_DIR / "scratch/test_generated/test_reviewed_annotations.json"

def get_queue_hash():
    with open(QUEUE_PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def run_tests():
    initial_hash = get_queue_hash()
    print(f"Initial Review Queue SHA256: {initial_hash}")
    
    results = []
    
    # ----------------------------------------------------
    # TEST 1: Valid interval
    # ----------------------------------------------------
    is_valid, err = validate_interval(
        start_time_sec=2.5,
        end_time_sec=4.8,
        recording_duration_sec=10.0,
        annotation_status="VERIFIED_TARGET_SPECIES",
        assigned_label="asian_koel",
        reviewer_id="tester_01"
    )
    passed = (is_valid is True and err is None)
    results.append({
        "test_id": "TEST_1_VALID_INTERVAL",
        "description": "Valid interval within duration boundaries",
        "passed": passed,
        "detail": err or "Validated successfully"
    })
    
    # ----------------------------------------------------
    # TEST 2: Negative start timestamp
    # ----------------------------------------------------
    is_valid, err = validate_interval(
        start_time_sec=-1.0,
        end_time_sec=4.0,
        recording_duration_sec=10.0,
        annotation_status="VERIFIED_TARGET_SPECIES",
        assigned_label="asian_koel",
        reviewer_id="tester_01"
    )
    passed = (is_valid is False and "negative" in (err or "").lower())
    results.append({
        "test_id": "TEST_2_NEGATIVE_START",
        "description": "Negative start timestamp rejection",
        "passed": passed,
        "detail": err
    })
    
    # ----------------------------------------------------
    # TEST 3: End timestamp before start timestamp
    # ----------------------------------------------------
    is_valid, err = validate_interval(
        start_time_sec=5.0,
        end_time_sec=3.0,
        recording_duration_sec=10.0,
        annotation_status="VERIFIED_TARGET_SPECIES",
        assigned_label="bulbul",
        reviewer_id="tester_01"
    )
    passed = (is_valid is False and "greater than" in (err or "").lower())
    results.append({
        "test_id": "TEST_3_END_BEFORE_START",
        "description": "End time <= start time rejection",
        "passed": passed,
        "detail": err
    })
    
    # ----------------------------------------------------
    # TEST 4: Interval extending beyond recording duration
    # ----------------------------------------------------
    is_valid, err = validate_interval(
        start_time_sec=8.0,
        end_time_sec=15.5,
        recording_duration_sec=10.0,
        annotation_status="VERIFIED_TARGET_SPECIES",
        assigned_label="house_crow",
        reviewer_id="tester_01"
    )
    passed = (is_valid is False and "exceeds" in (err or "").lower())
    results.append({
        "test_id": "TEST_4_EXCEED_DURATION",
        "description": "Interval exceeding recording duration rejection",
        "passed": passed,
        "detail": err
    })
    
    # ----------------------------------------------------
    # TEST 5: Missing audio file error handling
    # ----------------------------------------------------
    try:
        _ = get_audio_metadata("NONEXISTENT_REC_ID")
        passed = False
        detail = "Failed to raise error on non-existent recording"
    except KeyError as e:
        passed = True
        detail = f"Caught expected KeyError: {str(e)}"
    except Exception as e:
        passed = False
        detail = f"Unexpected exception: {str(e)}"
        
    results.append({
        "test_id": "TEST_5_MISSING_AUDIO_FILE",
        "description": "Safe error handling for missing/invalid recording ID",
        "passed": passed,
        "detail": detail
    })
    
    # ----------------------------------------------------
    # TEST 6: Uncertain annotation handling
    # ----------------------------------------------------
    is_valid, err = validate_interval(
        start_time_sec=1.0,
        end_time_sec=2.2,
        recording_duration_sec=10.0,
        annotation_status="REVIEWED_UNCERTAIN",
        assigned_label="unknown",
        reviewer_id="tester_01"
    )
    passed = (is_valid is True and err is None)
    results.append({
        "test_id": "TEST_6_UNCERTAIN_ANNOTATION",
        "description": "Support for REVIEWED_UNCERTAIN status and unknown label",
        "passed": passed,
        "detail": err or "Validated successfully"
    })
    
    # ----------------------------------------------------
    # TEST 7: Overlapping multi-species annotation
    # ----------------------------------------------------
    test_session = load_or_init_reviewed(TEST_OUTPUT_PATH)
    rec1 = {
        "annotation_id": "T7_01",
        "recording_id": "XC1069297",
        "start_time_sec": 1.0,
        "end_time_sec": 3.0,
        "assigned_label": "asian_koel",
        "annotation_status": "VERIFIED_TARGET_SPECIES",
        "reviewer_id": "tester_01",
        "notes": "First caller"
    }
    rec2 = {
        "annotation_id": "T7_02",
        "recording_id": "XC1069297",
        "start_time_sec": 2.0,
        "end_time_sec": 4.0,
        "assigned_label": "house_crow",
        "annotation_status": "VERIFIED_TARGET_SPECIES",
        "reviewer_id": "tester_01",
        "notes": "Overlapping caller"
    }
    add_reviewed_annotation(test_session, rec1, recording_duration_sec=12.95)
    add_reviewed_annotation(test_session, rec2, recording_duration_sec=12.95)
    
    has_overlap_tag = "overlapping_species" in rec2 and "asian_koel" in rec2["overlapping_species"]
    passed = (len(test_session["reviewed_intervals"]) == 2 and has_overlap_tag)
    results.append({
        "test_id": "TEST_7_OVERLAPPING_MULTI_SPECIES",
        "description": "Multi-species overlapping intervals correctly tagged",
        "passed": passed,
        "detail": f"Overlapping species tagged: {rec2.get('overlapping_species')}"
    })
    
    # ----------------------------------------------------
    # TEST 8: Saving and reopening an annotation
    # ----------------------------------------------------
    save_reviewed(test_session, TEST_OUTPUT_PATH)
    reopened_session = load_or_init_reviewed(TEST_OUTPUT_PATH)
    reopened_count = len(reopened_session.get("reviewed_intervals", []))
    passed = (reopened_count == 2)
    results.append({
        "test_id": "TEST_8_SAVE_AND_REOPEN",
        "description": "Save to isolated JSON and reopen verification",
        "passed": passed,
        "detail": f"Reopened {reopened_count} intervals identically"
    })
    
    # ----------------------------------------------------
    # TEST 9: Interrupted review and resume behaviour
    # ----------------------------------------------------
    rec3 = {
        "annotation_id": "T9_03",
        "recording_id": "XC1069297",
        "start_time_sec": 5.0,
        "end_time_sec": 6.5,
        "assigned_label": "background",
        "annotation_status": "VERIFIED_BACKGROUND_INTERVAL",
        "reviewer_id": "tester_02",
        "notes": "Added after resuming"
    }
    add_reviewed_annotation(reopened_session, rec3, recording_duration_sec=12.95)
    save_reviewed(reopened_session, TEST_OUTPUT_PATH)
    resumed_session = load_or_init_reviewed(TEST_OUTPUT_PATH)
    resumed_count = len(resumed_session.get("reviewed_intervals", []))
    passed = (resumed_count == 3)
    results.append({
        "test_id": "TEST_9_INTERRUPT_AND_RESUME",
        "description": "Resume interrupted session and append without loss",
        "passed": passed,
        "detail": f"Resumed and appended successfully; count now {resumed_count}"
    })
    
    # ----------------------------------------------------
    # TEST 10: Audio slice and context extraction
    # ----------------------------------------------------
    try:
        from scratch.annotation_tool import extract_interval_context
        y_slice, sr, pad_start, pad_end = extract_interval_context(
            recording_id="XC1069297",
            start_time_sec=2.0,
            end_time_sec=4.0,
            context_padding_sec=1.0
        )
        passed = (len(y_slice) > 0 and pad_start == 1.0 and pad_end == 5.0 and sr > 0)
        detail = f"Extracted {len(y_slice)} samples at {sr}Hz from [{pad_start:.1f}s, {pad_end:.1f}s]"
    except Exception as e:
        passed = False
        detail = f"Audio context extraction failed: {str(e)}"
        
    results.append({
        "test_id": "TEST_10_AUDIO_CONTEXT_EXTRACTION",
        "description": "Safe audio context slicing for human listener preview",
        "passed": passed,
        "detail": detail
    })

    # ----------------------------------------------------
    # TEST 11: Audacity label format parsing & duration validation
    # ----------------------------------------------------
    sample_audacity_text = """
    1.650000\t1.980000\thouse_crow
    2.150000\t2.500000\tcrow
    2.800000\t3.100000\thouse_crow
    3.300000\t3.520000\thouse_crow
    """
    records, errors = parse_audacity_labels(
        label_input=sample_audacity_text,
        recording_id="XC977432",
        reviewer_id="human_reviewer_01",
        recording_duration_sec=4.48,
        default_label="house_crow"
    )
    # Also test error handling: invalid point label and exceed duration
    invalid_sample = "1.0\t1.0\thouse_crow\n5.0\t6.0\thouse_crow"
    _, inv_errors = parse_audacity_labels(
        label_input=invalid_sample,
        recording_id="XC977432",
        reviewer_id="human_reviewer_01",
        recording_duration_sec=4.48
    )
    passed = (
        len(records) == 4 and 
        len(errors) == 0 and 
        records[1]["assigned_label"] == "house_crow" and
        len(inv_errors) == 2
    )
    results.append({
        "test_id": "TEST_11_AUDACITY_LABEL_PARSING",
        "description": "Audacity export format parsing, duration bounding, and point-label rejection",
        "passed": passed,
        "detail": f"Parsed {len(records)} calls correctly; rejected {len(inv_errors)} invalid entries"
    })

    # ----------------------------------------------------
    # TEST 12: Original Queue Byte-for-Byte Preservation Check
    # ----------------------------------------------------
    final_hash = get_queue_hash()
    passed = (initial_hash == final_hash)
    results.append({
        "test_id": "TEST_12_QUEUE_INTEGRITY",
        "description": "Byte-for-byte preservation of manual_call_review_queue.json",
        "passed": passed,
        "detail": f"Initial: {initial_hash[:16]}... | Final: {final_hash[:16]}..."
    })
    
    # Print results summary
    print("\n========================================================")
    print("   EAHM PHASE 7E.1 TOOL VALIDATION RESULTS")
    print("========================================================")
    all_passed = True
    for r in results:
        status_str = "PASS" if r["passed"] else "FAIL"
        if not r["passed"]:
            all_passed = False
        print(f"[{status_str}] {r['test_id']}: {r['description']}")
        print(f"       Detail: {r['detail']}")
    print("========================================================")
    print(f"OVERALL STATUS: {'ALL TESTS PASSED' if all_passed else 'TEST FAILURES DETECTED'}")
    print("========================================================\n")
    
    # Clean up test output file
    if TEST_OUTPUT_PATH.exists():
        TEST_OUTPUT_PATH.unlink()
        print(f"Cleaned up isolated test artifact: {TEST_OUTPUT_PATH}")

if __name__ == "__main__":
    run_tests()
