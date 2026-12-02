"""
Eco-Acoustic Health Monitor (EAHM) - Phase 7E Human Call Annotation CLI Tool
Auditable, isolated script for human reviewers to inspect, listen, and annotate
held-out test recordings without modifying production code or datasets.
"""

import os
import sys
import json
import time
from pathlib import Path
import librosa
import numpy as np

REPO_DIR = Path(r"c:\Users\HP\Desktop\Eco-Acoustic")
QUEUE_PATH = REPO_DIR / "scratch/manual_call_review_queue.json"
REVIEW_OUTPUT_PATH = REPO_DIR / "scratch/reviewed_call_annotations.json"

VALID_STATUSES = [
    "CANDIDATE_AWAITING_REVIEW",
    "REVIEWED_UNCERTAIN",
    "VERIFIED_TARGET_SPECIES",
    "VERIFIED_BACKGROUND_INTERVAL",
    "VERIFIED_NON_TARGET_DISTRACTOR"
]

TARGET_SPECIES_KEYS = [
    "asian_koel",
    "bulbul",
    "house_crow",
    "myna",
    "peacock",
    "background",
    "non_target_animal",
    "unknown"
]

def load_queue(queue_path=QUEUE_PATH):
    """Loads the review queue safely without modifying it."""
    queue_path = Path(queue_path)
    if not queue_path.exists():
        raise FileNotFoundError(f"Review queue not found at {queue_path}")
    with open(queue_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_or_init_reviewed(output_path=REVIEW_OUTPUT_PATH):
    """Loads an existing review session or creates a new empty schema."""
    output_path = Path(output_path)
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "schema_version": "1.0.0",
        "description": "EAHM Audited Human Call Annotations (Held-out Test Set)",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reviewer_id": None,
        "reviewed_intervals": []
    }

def get_audio_metadata(recording_id, queue=None):
    """
    Finds and audits the audio file for a given recording ID.
    Returns file metadata or raises descriptive errors.
    """
    if queue is None:
        queue = load_queue()
    
    rec_entry = None
    for r in queue.get("recordings", []):
        if r.get("recording_id") == recording_id:
            rec_entry = r
            break
            
    if rec_entry is None:
        raise KeyError(f"Recording ID '{recording_id}' not found in review queue.")
        
    rel_path = rec_entry.get("relative_path")
    full_path = REPO_DIR / rel_path
    
    if not full_path.exists():
        raise FileNotFoundError(f"Audio file missing on disk: {full_path}")
        
    try:
        dur = float(librosa.get_duration(path=str(full_path)))
        sr = int(librosa.get_samplerate(str(full_path)))
    except Exception as e:
        raise ValueError(f"Failed to read audio file format '{full_path}': {str(e)}")
        
    return {
        "recording_id": recording_id,
        "relative_path": rel_path,
        "absolute_path": str(full_path),
        "actual_duration_sec": round(dur, 3),
        "stated_duration_sec": rec_entry.get("duration_sec"),
        "sample_rate_hz": sr,
        "species_key": rec_entry.get("species_key")
    }

def validate_interval(start_time_sec, end_time_sec, recording_duration_sec, annotation_status, assigned_label, reviewer_id):
    """
    Validates interval timestamps, boundaries, status, and metadata.
    Returns (True, None) if valid, or (False, error_reason).
    """
    # 1. Type and numeric checks
    try:
        t_start = float(start_time_sec)
        t_end = float(end_time_sec)
    except (TypeError, ValueError):
        return False, "Timestamps must be numeric values."
        
    # 2. Boundary logic
    if t_start < 0.0:
        return False, f"Start timestamp cannot be negative ({t_start} < 0.0)."
    if t_end <= t_start:
        return False, f"End timestamp ({t_end}) must be strictly greater than start timestamp ({t_start})."
    if recording_duration_sec is not None:
        if t_end > (recording_duration_sec + 0.05):
            return False, f"End timestamp ({t_end}) exceeds file duration ({recording_duration_sec}s)."
            
    # 3. Status validity
    if annotation_status not in VALID_STATUSES:
        return False, f"Invalid annotation status '{annotation_status}'. Must be one of {VALID_STATUSES}."
        
    # 4. Label validity
    if not assigned_label or not isinstance(assigned_label, str):
        return False, "Assigned label must be a non-empty string."
        
    # 5. Reviewer identity
    if not reviewer_id or not str(reviewer_id).strip():
        return False, "Reviewer ID must be specified and non-empty."
        
    return True, None

def check_interval_overlap(t_start, t_end, existing_intervals):
    """
    Checks if [t_start, t_end] overlaps with any existing interval.
    Returns a list of overlapping interval records.
    """
    overlaps = []
    for intv in existing_intervals:
        e_start = intv.get("start_time_sec")
        e_end = intv.get("end_time_sec")
        if e_start is None or e_end is None:
            continue
        # Overlap condition: max(t_start, e_start) < min(t_end, e_end)
        if max(t_start, e_start) < min(t_end, e_end):
            overlaps.append(intv)
    return overlaps

def add_reviewed_annotation(reviewed_data, annotation_record, recording_duration_sec=None):
    """
    Validates and appends a human annotation to reviewed_data.
    Preserves all historical annotations.
    """
    is_valid, err = validate_interval(
        start_time_sec=annotation_record.get("start_time_sec"),
        end_time_sec=annotation_record.get("end_time_sec"),
        recording_duration_sec=recording_duration_sec,
        annotation_status=annotation_record.get("annotation_status"),
        assigned_label=annotation_record.get("assigned_label"),
        reviewer_id=annotation_record.get("reviewer_id")
    )
    if not is_valid:
        raise ValueError(f"Annotation validation failed: {err}")
        
    rec_id = annotation_record.get("recording_id")
    existing_rec_intvs = [
        intv for intv in reviewed_data.get("reviewed_intervals", [])
        if intv.get("recording_id") == rec_id
    ]
    
    overlaps = check_interval_overlap(
        annotation_record["start_time_sec"],
        annotation_record["end_time_sec"],
        existing_rec_intvs
    )
    
    if overlaps:
        overlap_species = list(set([o.get("assigned_label") for o in overlaps]))
        annotation_record["overlapping_species"] = overlap_species
        annotation_record["notes"] = (
            (annotation_record.get("notes") or "") + 
            f" [Notice: Overlaps with {len(overlaps)} existing interval(s): {overlap_species}]"
        ).strip()
        
    annotation_record["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    reviewed_data["reviewed_intervals"].append(annotation_record)
    reviewed_data["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return True

def save_reviewed(reviewed_data, output_path=REVIEW_OUTPUT_PATH):
    """
    Saves annotations to output_path.
    Guarantees that QUEUE_PATH is never overwritten.
    """
    out = Path(output_path).resolve()
    queue = Path(QUEUE_PATH).resolve()
    if out == queue:
        raise PermissionError("Safety violation: Attempted to overwrite original review queue!")
        
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(reviewed_data, f, indent=2)
    os.replace(tmp_path, out)

def extract_interval_context(recording_id, start_time_sec, end_time_sec, context_padding_sec=1.0, queue=None):
    """
    Extracts an audio slice with surrounding context for auditory preview.
    Returns (y_slice, sr, padded_start, padded_end).
    Does NOT modify the source audio file.
    """
    meta = get_audio_metadata(recording_id, queue=queue)
    full_path = meta["absolute_path"]
    dur = meta["actual_duration_sec"]
    
    padded_start = max(0.0, float(start_time_sec) - float(context_padding_sec))
    padded_end = min(dur, float(end_time_sec) + float(context_padding_sec))
    
    y, sr = librosa.load(full_path, sr=None, mono=True, offset=padded_start, duration=(padded_end - padded_start))
    return y, sr, padded_start, padded_end

def parse_audacity_labels(
    label_input,
    recording_id,
    reviewer_id,
    recording_duration_sec=None,
    default_label=None,
    default_status="VERIFIED_TARGET_SPECIES"
):
    """
    Parses Audacity label export format (tab-separated: start\\tend\\tlabel).
    Accepts a filepath or raw text string.
    Validates intervals against recording duration and schema constraints.
    Returns (records, errors) where records is a list of valid annotation records.
    """
    input_text = ""
    # Check if label_input is a path to an existing file
    if isinstance(label_input, (str, Path)) and os.path.exists(str(label_input)) and os.path.isfile(str(label_input)):
        with open(label_input, "r", encoding="utf-8") as f:
            input_text = f.read()
    elif isinstance(label_input, str):
        input_text = label_input
    else:
        raise ValueError("label_input must be a filepath string/Path or a text string.")

    lines = [line.strip() for line in input_text.strip().splitlines() if line.strip()]
    records = []
    errors = []

    for idx, line in enumerate(lines, start=1):
        # Audacity export format: <start_sec>\\t<end_sec>\\t<label>
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) < 2:
            # Fallback to whitespace split if tab was converted
            parts = [p.strip() for p in line.split() if p.strip()]
            
        if len(parts) < 2:
            errors.append(f"Line {idx}: Insufficient columns (expected at least start and end): '{line}'")
            continue

        try:
            t_start = float(parts[0])
            t_end = float(parts[1])
        except ValueError:
            errors.append(f"Line {idx}: Non-numeric timestamps: '{line}'")
            continue

        # Point label check
        if t_end <= t_start:
            errors.append(
                f"Line {idx}: End time ({t_end}s) must be strictly greater than start time ({t_start}s). "
                "Point labels are not supported for call intervals."
            )
            continue

        raw_label = parts[2] if len(parts) >= 3 else (default_label or "unknown")
        # Normalize common species names to canonical keys if needed
        clean_label = raw_label.lower().replace(" ", "_").replace("-", "_")
        
        status = default_status
        if clean_label not in TARGET_SPECIES_KEYS:
            if clean_label in ["crow", "corvus_splendens", "crows"]:
                clean_label = "house_crow"
            elif clean_label in ["koel", "eudynamys_scolopaceus"]:
                clean_label = "asian_koel"
            elif clean_label in ["common_myna", "acridotheres_tristis"]:
                clean_label = "myna"
            elif clean_label in ["red_vented_bulbul", "pycnonotus_cafer"]:
                clean_label = "bulbul"
            elif clean_label in ["indian_peafowl", "pavo_cristatus"]:
                clean_label = "peacock"
            elif "uncertain" in clean_label or "unknown" in clean_label or "ig" in clean_label:
                clean_label = "unknown"
                status = "REVIEWED_UNCERTAIN"
            else:
                errors.append(f"Line {idx}: Unrecognized label '{raw_label}'. Permitted: {TARGET_SPECIES_KEYS}")
                continue

        # Validate interval against recording duration and schema
        is_valid, err = validate_interval(
            start_time_sec=t_start,
            end_time_sec=t_end,
            recording_duration_sec=recording_duration_sec,
            annotation_status=status,
            assigned_label=clean_label,
            reviewer_id=reviewer_id
        )
        if not is_valid:
            errors.append(f"Line {idx}: {err}")
            continue

        records.append({
            "annotation_id": f"{recording_id}_CALL_{idx:02d}",
            "recording_id": recording_id,
            "start_time_sec": round(t_start, 3),
            "end_time_sec": round(t_end, 3),
            "duration_sec": round(t_end - t_start, 3),
            "assigned_label": clean_label,
            "annotation_status": status,
            "reviewer_id": reviewer_id,
            "provenance": "audacity_label_export",
            "notes": f"Annotated from Audacity label (raw: '{raw_label}')"
        })

    return records, errors


def print_summary():
    queue = load_queue()
    reviewed = load_or_init_reviewed()
    
    total_recs = len(queue.get("recordings", []))
    total_slots = sum(len(r.get("intervals", [])) for r in queue.get("recordings", []))
    reviewed_count = len(reviewed.get("reviewed_intervals", []))
    
    print("\n==================================================")
    print("  EAHM PHASE 7E: HUMAN ANNOTATION STATUS")
    print("==================================================")
    print(f"Total Test Recordings: {total_recs}")
    print(f"Total Review Slots:     {total_slots}")
    print(f"Human-Reviewed Count:   {reviewed_count}")
    print(f"Pending Review Count:   {total_slots - reviewed_count}")
    print("==================================================\n")

if __name__ == "__main__":
    print_summary()

