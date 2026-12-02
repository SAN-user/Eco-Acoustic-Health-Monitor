"""
Eco-Acoustic Health Monitor (EAHM) - Phase 7E.2 Pilot Preparation & Validation
Saves human listening observations to scratch/phase7e2_annotation_pilot.json
and executes Step 5 validation checks, strictly preserving the original queue.
"""

import os
import sys
import json
import time
import hashlib
from pathlib import Path

REPO_DIR = Path(r"c:\Users\HP\Desktop\Eco-Acoustic")
sys.path.insert(0, str(REPO_DIR))

from scratch.annotation_tool import (
    QUEUE_PATH,
    load_queue,
    get_audio_metadata,
    validate_interval,
    check_interval_overlap,
    add_reviewed_annotation,
    save_reviewed,
    VALID_STATUSES,
    TARGET_SPECIES_KEYS
)

PILOT_OUTPUT_PATH = REPO_DIR / "scratch/phase7e2_annotation_pilot.json"
EXPECTED_QUEUE_HASH = "6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff"

SELECTED_PILOT_RECORDINGS = [
    {
        "recording_id": "XC977432",
        "species_key": "house_crow",
        "duration_sec": 4.48,
        "tier": "SHORT",
        "rationale": "Shortest held-out test recording (4.48s); evaluates boundary setting on brief files and tests whether full 5-slot scaffold is necessary or redundant for single/double calls.",
        "candidate_slots_in_queue": 5,
        "human_observation": {
            "collection_context": "Conversation human listening session",
            "reported_sound": "three crow calls",
            "perceived_species": "house_crow",
            "species_identification_confidence": "HIGH_REPORTED_PROVISIONAL",
            "independent_verification": False,
            "estimated_call_count": 3,
            "first_call_onset_sec": 1.38,
            "last_call_offset_sec": 3.07,
            "activity_span_sec": 1.69,
            "discrete_call_intervals_provided": True,
            "candidate_intervals": [
                {"call_index": 1, "start_time_sec": 1.38, "end_time_sec": 1.68, "duration_sec": 0.30},
                {"call_index": 2, "start_time_sec": 2.03, "end_time_sec": 2.38, "duration_sec": 0.35},
                {"call_index": 3, "start_time_sec": 2.77, "end_time_sec": 3.07, "duration_sec": 0.30}
            ],
            "notes": (
                "Human reviewer observed three crow calls; species identification reported as House Crow. "
                "Candidate intervals: Call 1 (1.38–1.68s), Call 2 (2.03–2.38s), Call 3 (2.77–3.07s). "
                "Timestamps are approximate and retain human-observation provenance. Neither species nor boundaries "
                "are independently verified; uncertainty is preserved."
            )
        }
    },
    {
        "recording_id": "XC1069297",
        "species_key": "asian_koel",
        "duration_sec": 12.95,
        "tier": "MEDIUM",
        "rationale": "Medium-duration held-out test recording (12.95s); representative of typical bioacoustic files with distinct repetitive tonal whistle bouts.",
        "candidate_slots_in_queue": 5,
        "human_observation": {
            "collection_context": "Conversation human listening session",
            "reported_sound": "overlapping Koel sounds",
            "perceived_species": "asian_koel",
            "species_identification_confidence": "VERY_CONFIDENT_PROVISIONAL",
            "independent_verification": False,
            "estimated_call_count": "10-20 (overlapping)",
            "first_call_onset_sec": 1.20,
            "last_call_offset_sec": 12.95,
            "activity_span_sec": 11.75,
            "discrete_call_intervals_provided": False,
            "provenance": "human_listener_observation",
            "notes": (
                "Human reviewer very confident in Asian Koel identification. Observed approximately 10–20 overlapping "
                "Koel sounds spanning 1.20–12.95s. Discrete individual call boundaries not provided (overlapping calls present); "
                "preserved as provisional observation to prevent fabricating individual call intervals or assuming false continuity."
            )
        }
    },
    {
        "recording_id": "XC469478",
        "species_key": "myna",
        "duration_sec": 68.33,
        "tier": "LONG",
        "rationale": "Long-duration held-out test recording (68.33s); tests multi-call annotation workflow across extended audio with chatter, pauses, and potential ambient biophony.",
        "candidate_slots_in_queue": 5,
        "human_observation": {
            "collection_context": "Conversation human listening session",
            "reported_sound": "mixed calls and background sounds",
            "perceived_species": "myna",
            "species_identification_confidence": "UNCERTAIN_PROVISIONAL",
            "independent_verification": False,
            "estimated_call_count": "20-25 (approximate)",
            "call_distribution": "mixed calls, quiet background noise, different sounds",
            "first_call_onset_sec": 1.46,
            "last_call_offset_sec": 68.00,
            "activity_span_sec": 66.54,
            "discrete_call_intervals_provided": False,
            "provenance": "human_listener_observation",
            "timestamp_discrepancy_history": {
                "initial_reported_offset_sec": 68.68,
                "discrepancy_detail": "Initial reported offset 68.68s exceeded physical recording duration (68.33s) by +0.35s.",
                "clarified_offset_sec": 68.00,
                "resolution": "Superseded by listener clarification to 68.00s; validated within 68.33s physical duration."
            },
            "notes": (
                "Human reviewer noted likely Common Myna, but uncertain (species confidence: UNCERTAIN_PROVISIONAL). "
                "Observed approximately 20–25 calls with mixed calls, quiet background noise, and different sounds. "
                "Activity start: 1.46s; clarified activity end: 68.00s (supersedes earlier 68.68s report which exceeded "
                "file duration by 0.35s). Discrete call boundaries not provided; preserved as provisional observation "
                "without synthetic subdivision. Independent verification: false."
            )
        }
    }
]

def get_queue_hash():
    with open(QUEUE_PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def save_pilot_session_with_observations():
    queue_hash_before = get_queue_hash()
    assert queue_hash_before == EXPECTED_QUEUE_HASH, f"Queue hash mismatch before preparation: {queue_hash_before}"
    
    queue = load_queue()
    
    audited_recs = []
    for sel in SELECTED_PILOT_RECORDINGS:
        meta = get_audio_metadata(sel["recording_id"], queue=queue)
        obs = sel["human_observation"]
        dur = meta["actual_duration_sec"]
        
        # Validate observation timestamps against recording duration
        assert 0.0 <= obs["first_call_onset_sec"] < obs["last_call_offset_sec"], f"Invalid onset/offset order for {sel['recording_id']}"
        assert obs["last_call_offset_sec"] <= (dur + 0.05), f"Offset {obs['last_call_offset_sec']} exceeds duration {dur} for {sel['recording_id']}"
        obs["timestamps_validated_against_duration"] = True
        
        if sel["recording_id"] == "XC977432":
            status = "CANDIDATE_INTERVALS_RECORDED_AWAITING_EXPERT_VERIFICATION"
        elif obs["species_identification_confidence"] == "UNCERTAIN_PROVISIONAL":
            status = "OBSERVATION_RECORDED_SPECIES_UNCERTAIN_AWAITING_DISCRETE_CALL_TIMING"
        else:
            status = "OBSERVATION_RECORDED_AWAITING_DISCRETE_CALL_TIMING"
        
        audited_recs.append({
            "recording_id": sel["recording_id"],
            "species_key": sel["species_key"],
            "duration_sec": sel["duration_sec"],
            "tier": sel["tier"],
            "sample_rate_hz": meta["sample_rate_hz"],
            "relative_path": meta["relative_path"],
            "absolute_path": meta["absolute_path"],
            "selection_rationale": sel["rationale"],
            "candidate_slots_count": sel["candidate_slots_in_queue"],
            "human_review_status": status,
            "human_listening_observation": obs
        })

    candidate_crow_intervals = [
        {
            "annotation_id": "XC977432_CALL_01",
            "recording_id": "XC977432",
            "start_time_sec": 1.38,
            "end_time_sec": 1.68,
            "duration_sec": 0.30,
            "assigned_label": "house_crow",
            "annotation_status": "CANDIDATE_AWAITING_REVIEW",
            "reviewer_id": "human_reviewer_conversation_session",
            "provenance": "human_listener_observation",
            "is_approximate": True,
            "independent_verification": False,
            "notes": (
                "Candidate call 1 of 3 (approximate: 1.38–1.68s); species identification reported as House Crow by human listener; "
                "acoustic evidence audit: RMS=0.03576, Peak=0.13583, SNR=+1.7dB over ambient, Spectral Centroid=1696Hz; "
                "boundaries and species unverified pending independent consensus."
            )
        },
        {
            "annotation_id": "XC977432_CALL_02",
            "recording_id": "XC977432",
            "start_time_sec": 2.03,
            "end_time_sec": 2.38,
            "duration_sec": 0.35,
            "assigned_label": "house_crow",
            "annotation_status": "CANDIDATE_AWAITING_REVIEW",
            "reviewer_id": "human_reviewer_conversation_session",
            "provenance": "human_listener_observation",
            "is_approximate": True,
            "independent_verification": False,
            "notes": (
                "Candidate call 2 of 3 (approximate: 2.03–2.38s); species identification reported as House Crow by human listener; "
                "acoustic evidence audit: RMS=0.04992, Peak=0.19849, SNR=+4.6dB over ambient, Spectral Centroid=1849Hz; "
                "boundaries and species unverified pending independent consensus."
            )
        },
        {
            "annotation_id": "XC977432_CALL_03",
            "recording_id": "XC977432",
            "start_time_sec": 2.77,
            "end_time_sec": 3.07,
            "duration_sec": 0.30,
            "assigned_label": "house_crow",
            "annotation_status": "CANDIDATE_AWAITING_REVIEW",
            "reviewer_id": "human_reviewer_conversation_session",
            "provenance": "human_listener_observation",
            "is_approximate": True,
            "independent_verification": False,
            "notes": (
                "Candidate call 3 of 3 (approximate: 2.77–3.07s); species identification reported as House Crow by human listener; "
                "acoustic evidence audit: RMS=0.04124, Peak=0.16400, SNR=+3.0dB over ambient, Spectral Centroid=1981Hz; "
                "boundaries and species unverified pending independent consensus."
            )
        }
    ]

    pilot_session = {
        "schema_version": "1.0.0",
        "phase": "7E.2",
        "purpose": "EAHM Phase 7E.2 Human Call Annotation Pilot Review Session",
        "created_at": "2026-10-19T16:34:26Z",
        "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reviewer_id": "human_reviewer_conversation_session",
        "pilot_summary": {
            "status": "CANDIDATE_INTERVALS_LOGGED_AWAITING_INDEPENDENT_VERIFICATION",
            "human_interaction_available_in_env": True,
            "selected_recordings_count": len(audited_recs),
            "recordings_with_human_observations": len(audited_recs),
            "recordings_with_candidate_intervals": 1,
            "total_candidate_slots": sum(r["candidate_slots_count"] for r in audited_recs),
            "human_provided_candidate_intervals_count": len(candidate_crow_intervals),
            "human_reviewed_discrete_intervals_count": len(candidate_crow_intervals),
            "verified_positive_intervals_count": 0,
            "uncertain_intervals_count": 0,
            "unreviewed_candidate_slots_count": sum(r["candidate_slots_count"] for r in audited_recs) - len(candidate_crow_intervals),
            "interpretation_policy": (
                "Candidate discrete call intervals provided by human listener for XC977432 "
                "(3 calls: [1.38s, 1.68s], [2.03s, 2.38s], [2.77s, 3.07s]; reported House Crow). "
                "For XC1069297, provisional human observation logged (approximately 10–20 overlapping Asian Koel sounds "
                "spanning [1.20s, 12.95s]; listener very confident; discrete boundaries unsegmented to prevent synthetic fabrication). "
                "For XC469478, provisional human observation logged (approximately 20–25 Common Myna calls with mixed background sounds; "
                "clarified span [1.46s, 68.00s] superseding earlier 68.68s duration exceedance; provisional species uncertainty preserved; unsegmented). "
                "Zero intervals marked as verified positive ground truth; provenance and uncertainty strictly preserved. "
                "Primary queue remains 100% immutable."
            )
        },
        "selected_recordings": audited_recs,
        "reviewed_intervals": []
    }
    
    # Use established API to validate and add annotations
    for c_intv in candidate_crow_intervals:
        add_reviewed_annotation(pilot_session, c_intv, recording_duration_sec=4.48)
        
    save_reviewed(pilot_session, PILOT_OUTPUT_PATH)
    
    queue_hash_after = get_queue_hash()
    assert queue_hash_after == EXPECTED_QUEUE_HASH, f"Queue hash mismatch after save: {queue_hash_after}"
    print(f"Pilot session updated with candidate intervals at: {PILOT_OUTPUT_PATH}")
    print(f"Queue integrity verified (SHA256: {queue_hash_after})")
    return pilot_session

def validate_pilot_output():
    """
    Executes Step 5 Validation Checks:
    1. All recording IDs exist in the queue.
    2. Timestamps are valid for corresponding recordings.
    3. Labels and statuses follow defined schema.
    4. Overlapping vocalizations represented correctly.
    5. Reviewer and provenance fields present.
    6. Uncertain annotations not counted as verified positives.
    7. Original queue remains unchanged byte-for-byte.
    """
    print("\n--- Executing Phase 7E.2 Step 5 Validation Checks ---")
    queue = load_queue()
    queue_rec_ids = {r["recording_id"]: r for r in queue.get("recordings", [])}
    
    with open(PILOT_OUTPUT_PATH, "r", encoding="utf-8") as f:
        pilot_data = json.load(f)
        
    validation_results = []
    
    # Check 1: All recording IDs exist
    check1_passed = True
    check1_details = []
    for rec in pilot_data.get("selected_recordings", []):
        r_id = rec.get("recording_id")
        if r_id not in queue_rec_ids:
            check1_passed = False
            check1_details.append(f"Recording ID {r_id} missing from queue")
        else:
            check1_details.append(f"{r_id} exists")
    for intv in pilot_data.get("reviewed_intervals", []):
        r_id = intv.get("recording_id")
        if r_id not in queue_rec_ids:
            check1_passed = False
            check1_details.append(f"Interval {intv.get('annotation_id')} has invalid recording_id {r_id}")
    validation_results.append({
        "check": "CHECK_1_RECORDING_IDS_EXIST",
        "passed": check1_passed,
        "details": "; ".join(check1_details)
    })
    
    # Check 2: Timestamps are valid for corresponding recordings
    check2_passed = True
    check2_details = []
    for rec in pilot_data.get("selected_recordings", []):
        obs = rec.get("human_listening_observation", {})
        dur = rec.get("duration_sec")
        onset = obs.get("first_call_onset_sec")
        offset = obs.get("last_call_offset_sec")
        if onset is not None and offset is not None:
            if not (0.0 <= onset < offset <= (dur + 0.05)):
                check2_passed = False
                check2_details.append(f"{rec['recording_id']}: Invalid span [{onset}, {offset}] for dur {dur}s")
            else:
                check2_details.append(f"{rec['recording_id']}: Valid span [{onset}s, {offset}s] within {dur}s")
    reviewed_intvs = pilot_data.get("reviewed_intervals", [])
    for intv in reviewed_intvs:
        r_id = intv.get("recording_id")
        dur = queue_rec_ids[r_id]["duration_sec"]
        is_valid, err = validate_interval(
            start_time_sec=intv.get("start_time_sec"),
            end_time_sec=intv.get("end_time_sec"),
            recording_duration_sec=dur,
            annotation_status=intv.get("annotation_status"),
            assigned_label=intv.get("assigned_label"),
            reviewer_id=intv.get("reviewer_id")
        )
        if not is_valid:
            check2_passed = False
            check2_details.append(f"{intv.get('annotation_id')}: {err}")
        else:
            check2_details.append(f"{intv.get('annotation_id')}: Valid [{intv.get('start_time_sec')}s, {intv.get('end_time_sec')}s] <= {dur}s")
    validation_results.append({
        "check": "CHECK_2_TIMESTAMPS_VALID",
        "passed": check2_passed,
        "details": "; ".join(check2_details)
    })
    
    # Check 3: Labels and statuses follow defined schema
    check3_passed = True
    check3_details = []
    for intv in reviewed_intvs:
        status = intv.get("annotation_status")
        label = intv.get("assigned_label")
        if status not in VALID_STATUSES:
            check3_passed = False
            check3_details.append(f"Invalid status {status}")
        if label not in TARGET_SPECIES_KEYS:
            check3_passed = False
            check3_details.append(f"Invalid label {label}")
    if not check3_details:
        check3_details.append(f"Schema enforced; permitted statuses={len(VALID_STATUSES)}, target labels={len(TARGET_SPECIES_KEYS)}")
    validation_results.append({
        "check": "CHECK_3_SCHEMA_CONFORMANCE",
        "passed": check3_passed,
        "details": "; ".join(check3_details)
    })
    
    # Check 4: Overlapping vocalizations represented correctly
    check4_passed = True
    test_overlaps = check_interval_overlap(1.0, 3.0, [{"start_time_sec": 2.0, "end_time_sec": 4.0}])
    if len(test_overlaps) != 1:
        check4_passed = False
    # Also verify that the 3 candidate intervals for XC977432 do not unintentionally overlap each other
    crow_intvs = [i for i in reviewed_intvs if i.get("recording_id") == "XC977432"]
    for idx, c_i in enumerate(crow_intvs):
        other_crow = [o for j, o in enumerate(crow_intvs) if j != idx]
        ov = check_interval_overlap(c_i["start_time_sec"], c_i["end_time_sec"], other_crow)
        if ov:
            check4_passed = False
    validation_results.append({
        "check": "CHECK_4_OVERLAPPING_REPRESENTATION",
        "passed": check4_passed,
        "details": "Overlap detection engine confirmed functional; 0 unintended overlaps in XC977432 candidate intervals"
    })
    
    # Check 5: Reviewer and provenance fields are present
    check5_passed = True
    check5_details = []
    rev_id = pilot_data.get("reviewer_id")
    if not rev_id:
        check5_passed = False
        check5_details.append("Top-level reviewer_id is missing")
    else:
        check5_details.append(f"Top-level reviewer: '{rev_id}'")
    for intv in reviewed_intvs:
        if not intv.get("reviewer_id"):
            check5_passed = False
            check5_details.append(f"{intv.get('annotation_id')} missing reviewer_id")
        if not intv.get("provenance"):
            check5_passed = False
            check5_details.append(f"{intv.get('annotation_id')} missing provenance")
    validation_results.append({
        "check": "CHECK_5_REVIEWER_AND_PROVENANCE_FIELDS",
        "passed": check5_passed,
        "details": "; ".join(check5_details)
    })
    
    # Check 6: Uncertain annotations not counted as verified positives
    verified_positives = [
        intv for intv in reviewed_intvs 
        if intv.get("annotation_status") == "VERIFIED_TARGET_SPECIES"
    ]
    candidate_count = [
        intv for intv in reviewed_intvs 
        if intv.get("annotation_status") == "CANDIDATE_AWAITING_REVIEW"
    ]
    uncertain_count = [
        intv for intv in reviewed_intvs 
        if intv.get("annotation_status") == "REVIEWED_UNCERTAIN"
    ]
    # Also verify that Common Myna's observation preserves UNCERTAIN status
    myna_entry = next(r for r in pilot_data["selected_recordings"] if r["recording_id"] == "XC469478")
    myna_uncertain = myna_entry["human_listening_observation"]["species_identification_confidence"] == "UNCERTAIN_PROVISIONAL"
    
    # Crucial requirement: verified_positives MUST be 0 since these are approximate unverified candidate intervals
    check6_passed = (len(verified_positives) == 0 and len(candidate_count) == 3 and myna_uncertain)
    validation_results.append({
        "check": "CHECK_6_UNCERTAIN_NOT_COUNTED_AS_POSITIVE",
        "passed": check6_passed,
        "details": (
            f"Verified positive count: {len(verified_positives)} (0 verified ground truth); "
            f"Candidate count: {len(candidate_count)} (retains provisional unverified status); "
            f"Uncertain count: {len(uncertain_count)}; Myna uncertainty preserved: {myna_uncertain}"
        )
    })
    
    # Check 7: Original queue unchanged
    current_hash = get_queue_hash()
    check7_passed = (current_hash == EXPECTED_QUEUE_HASH)
    validation_results.append({
        "check": "CHECK_7_QUEUE_PRESERVED_BYTE_FOR_BYTE",
        "passed": check7_passed,
        "details": f"Hash matches initial: {current_hash}"
    })
    
    all_passed = all(v["passed"] for v in validation_results)
    for v in validation_results:
        status_str = "PASS" if v["passed"] else "FAIL"
        print(f"[{status_str}] {v['check']}: {v['details']}")
    print(f"Overall Validation: {'ALL CHECKS PASSED' if all_passed else 'FAILURES DETECTED'}")
    return validation_results

if __name__ == "__main__":
    save_pilot_session_with_observations()
    validate_pilot_output()

