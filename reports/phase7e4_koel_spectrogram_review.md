# EAHM Phase 7E.4: Asian Koel Spectrogram Review Preparation Report
**Document ID:** `EAHM-REP-P7E4-KOEL-SPECTROGRAM-REVIEW`  
**Date:** 2026-10-21  
**Status:** Workflow Prepared — Spectrogram Review Protocol & Parser Integration Established; Zero Human Review Claimed; Queue Immutability Verified  
**Author:** Senior Bioacoustic ML Engineer & Dataset Quality Auditor  
**Scope:** Preparation of a safe, reproducible human spectrogram-review workflow for Asian Koel recording `XC1069297`, technical capability audit of `parse_audacity_labels()`, acoustic guidance on distinguishing harmonics from vocalizations, anti-fabrication enforcement, and test suite verification.

---

## 1. Executive Summary & Objective

Phase 7E.4 establishes a safe, auditable human spectrogram-review protocol for Asian Koel recording `XC1069297` ([`XC1069297.mp3`](file:///c:/Users/HP/Desktop/Eco-Acoustic/dataset/asian_koel/XC1069297.mp3)). The primary bioacoustic challenge identified in Phase 7E.3 for this file is that the active interval ($1.20\text{ s}$ to $12.95\text{ s}$) contains approximately 10–20 overlapping *ko-el* whistle vocalizations.

### Key Protocol Decisions & Principles:
1. **No Synthetic Fabrication:** The estimated call count (~10–20 calls) is **not** converted into synthetic boundaries. The broad activity envelope remains preserved as provisional metadata in [`scratch/phase7e2_annotation_pilot.json`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/phase7e2_annotation_pilot.json).
2. **Clear Declaration of Environment Capability:** The current command-line environment and [`scratch/annotation_tool.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/annotation_tool.py) engine **lack interactive audio playback and interactive spectrogram GUI displays**. No actual human review occurred in this step; this report establishes the formal protocol for human reviewers operating in external bioacoustic software (Audacity / Sonic Visualiser).
3. **Audacity Parser Compatibility Verified:** The exact signature and contract of `parse_audacity_labels()` were inspected and validated with test cases, confirming automated validation against the 12.95s audio duration, point-label rejection, and assignment of `CANDIDATE_AWAITING_REVIEW` status.
4. **Bioacoustic Guidance on Harmonics vs. Overlaps:** Reviewers are instructed to distinguish true fundamental frequency trajectories from upper harmonic overtones and reverberation tails, preventing over-counting.
5. **Verified Ground Truth Count Maintained at Zero:** Verified positive count is strictly **0 / 15 candidate slots** (`verified_positive_intervals_count: 0`).
6. **Primary Review Queue Preserved Byte-for-Byte:** [`scratch/manual_call_review_queue.json`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/manual_call_review_queue.json) remains 100% identical (`SHA256: 6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff`).

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                          PHASE 7E.4 WORKFLOW PREPARATION SUMMARY                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Target Recording Properties:                                                        │
│    - File: dataset/asian_koel/XC1069297.mp3                                            │
│    - Physical Duration (Exact): 12.947479s (~12.95s, confirmed via librosa).           │
│    - Audio Parameters: 48,000 Hz, Mono, 621,479 samples, 3,742,422 bytes.             │
│                                                                                        │
│ 2. Tooling Capabilities & Limitation:                                                  │
│    - scratch/annotation_tool.py: Headless CLI library; NO native audio playback.       │
│    - External Spectrogram Software: Audacity / Sonic Visualiser workflow required.     │
│    - Current Status: Workflow established; NO actual human review claimed.             │
│                                                                                        │
│ 3. Ingestion & Parser Compatibility:                                                   │
│    - Function: parse_audacity_labels(label_input, recording_id, reviewer_id, ...)      │
│    - Contract Verified: Rejects point labels, bounds to 12.95s, maps aliases.          │
│    - Ingestion Policy: Must assign CANDIDATE_AWAITING_REVIEW (never verified ground truth)│
│                                                                                        │
│ 4. Ground Truth & Queue Integrity:                                                     │
│    - Verified Positive Ground Truth Count: EXACTLY 0.                                  │
│    - Primary Queue SHA256: 6042e9823153d2ce... (100% byte-for-byte identical).         │
│                                                                                        │
│ 5. Validation Test Execution:                                                         │
│    - validate_koel_spectrogram_review.py: ALL CHECKS PASSED.                           │
│    - prepare_phase7e2_pilot.py: 7 / 7 checks PASSED.                                   │
│    - test_annotation_tool_validation.py: 12 / 12 unit tests PASSED.                     │
│    - verify_phase7e3_evidence.py: ALL CHECKS PASSED.                                   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Audio File Verification & Physical Parameters

The target recording was audited directly on disk using `librosa` and `os.path`:

| Parameter | Value | Verification Method |
| :--- | :--- | :--- |
| **Physical File Path** | `dataset/asian_koel/XC1069297.mp3` | Local disk audit |
| **Exact Audio Duration** | **12.947479 seconds** ($\sim 12.95\text{ s}$) | `librosa.get_duration(path=...)` |
| **Total Audio Samples** | 621,479 samples | Uncompressed PCM count |
| **Sampling Rate** | 48,000 Hz | Header and stream inspection |
| **Channels** | 1 (Mono) | Stream metadata audit |
| **File Size on Disk** | 3,742,422 bytes ($\approx 3.57\text{ MB}$) | `os.path.getsize(...)` |
| **Target Species** | Asian Koel (*Eudynamys scolopaceus*) | Xeno-Canto catalog entry |
| **Active Observation Window** | 1.20 s to 12.95 s ($\Delta t = 11.75\text{ s}$) | Human listening session |

---

## 3. Tool Capability Audit & Environment Limitations

### 3.1 Headless Nature of `scratch/annotation_tool.py`
The project annotation library [`scratch/annotation_tool.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/annotation_tool.py) was inspected:
- It provides numeric validation functions (`validate_interval`), overlap checking (`check_interval_overlap`), context extraction (`extract_interval_context`), and atomic saving (`save_reviewed`).
- **Limitation:** The script is purely headless. It contains no sound card hardware drivers (e.g. `sounddevice`, `pyaudio`, `pygame`), no graphical user interface (GUI), and no interactive visual spectrogram display.
- **Audit Declaration:** No interactive audio listening or visual spectrogram inspection was performed by the agent environment in this step. The workflow prepared here is for a human bioacoustic reviewer to execute on a local machine using appropriate audio software.

---

## 4. Audacity Parser Technical Compatibility

### 4.1 Inspected Function Signature
The function signature in [`scratch/annotation_tool.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/annotation_tool.py#L224-L231) was directly verified:

```python
def parse_audacity_labels(
    label_input,
    recording_id,
    reviewer_id,
    recording_duration_sec=None,
    default_label=None,
    default_status="VERIFIED_TARGET_SPECIES"
):
```

### 4.2 Parser Behavioral Contract & Safety Rules
1. **Input Flexibility:** Accepts a file path (string or `Path`) pointing to an exported text file, or a raw multi-line string.
2. **Column Structure:** Expects standard tab-separated rows:
   ```text
   <start_time_seconds>\t<end_time_seconds>\t<label>
   ```
   If tabs were converted to spaces, it falls back to whitespace splitting.
3. **Point Label Rejection:** If $t_{\text{end}} \le t_{\text{start}}$, the line is rejected with a descriptive error (`"End time must be strictly greater than start time. Point labels are not supported for call intervals."`).
4. **Duration Bounding:** If $t_{\text{end}} > \text{recording\_duration\_sec} + 0.05$, the interval is rejected (`"End timestamp exceeds file duration"`). For `XC1069297`, $\text{recording\_duration\_sec} = 12.95\text{ s}$ must be supplied.
5. **Species Alias Mapping:** Common synonyms are automatically mapped to canonical taxonomy keys (`"koel"` $\to$ `"asian_koel"`, `"eudynamys_scolopaceus"` $\to$ `"asian_koel"`).
6. **Safety Invariant on `default_status`:** While the function has a parameter default of `"VERIFIED_TARGET_SPECIES"`, **the ingestion pipeline must explicitly supply `default_status="CANDIDATE_AWAITING_REVIEW"`** (or `"REVIEWED_UNCERTAIN"`) when processing reviewer exports, preventing unverified annotations from becoming certified positive ground truth.

---

## 5. Reviewer Instructions for Spectrogram Inspection (1.20–12.95 s)

### 5.1 Spectrogram Display Configuration (Audacity / Sonic Visualiser)
For analyzing Asian Koel vocalizations in `dataset/asian_koel/XC1069297.mp3`:
- **Window Type:** **Hann (Hanning)** window.
- **FFT Size / Window Length:** **1024 points** (initial setting). Provides balanced time-frequency resolution at 48.0 kHz ($\Delta t \approx 21.3\text{ ms}$, $\Delta f \approx 46.9\text{ Hz}$).
- **Window Overlap:** **75%** (hop size 256 samples) for smooth temporal contour tracking.
- **Frequency Scale & Range:** **Linear scale, 0 Hz to 8,000 Hz** (or 0–10,000 Hz). The diagnostic acoustic energy of the Asian Koel lies predominantly between 1,000 Hz and 6,000 Hz.
- **Dynamic Range / Contrast:** $-60\text{ dB}$ to $0\text{ dB}$ relative to full scale.

### 5.2 Distinguishing True Vocalizations vs. Harmonics & Overlaps
The reviewer must adhere to the following bioacoustic criteria:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                   BIOACOUSTIC CRITERIA: ASIAN KOEL (Eudynamys scolopaceus)             │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Diagnostic Call Structure (The Ascending "Ko-el" Whistle):                          │
│    - Fundamental Frequency (F0): Typically sweeps upward from ~1,200 Hz to ~2,200 Hz.  │
│    - Call Unit Duration: Individual whistle syllables typically last 0.25s to 0.50s.   │
│                                                                                        │
│ 2. Distinguishing Fundamental Calls from Upper Harmonics (Overtones):                  │
│    - Harmonics appear at integer multiples (2*F0 ~2.4–4.4 kHz, 3*F0 ~3.6–6.6 kHz).     │
│    - RULE: Upper harmonic bands are part of the SAME vocalization, NOT separate calls! │
│    - Always trace the start/end boundaries based on the fundamental contour (F0).      │
│                                                                                        │
│ 3. Disentangling Overlapping Vocalizations (Multiple Callers):                         │
│    - Overlapping calls occur when a second F0 contour begins while the first F0 is     │
│      still ascending or decaying, or when two birds call in rapid duetting.            │
│    - RULE: Mark overlapping calls as distinct intervals [t1_start, t1_end] and         │
│      [t2_start, t2_end]. The schema and overlap checker natively support overlaps.     │
│                                                                                        │
│ 4. Distinguishing Echo / Reverberation from Secondary Calls:                           │
│    - Acoustic echoes mirror the primary whistle at attenuated power (>15 dB lower)     │
│      with identical trajectory. Do NOT mark an echo tail as a new call.                │
│                                                                                        │
│ 5. Ambient Distractors & Noise Floor:                                                  │
│    - Continuous low-frequency rumble (<500 Hz) or insect hiss (>7,000 Hz) should be   │
│      ignored when placing call boundaries.                                             │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Safe Label-Track Template & Export Format

Reviewers should generate label files conforming to standard Audacity export format. A verified template is saved at [`scratch/audacity_templates/XC1069297_koel_template.txt`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/audacity_templates/XC1069297_koel_template.txt):

```text
# Audacity Label Track Format for Asian Koel (XC1069297)
# Columns: <start_seconds>\t<end_seconds>\t<label>
# Permitted labels: asian_koel (or koel), unknown (for degraded/uncertain calls)
# Note: Point labels (start == end) are rejected. End time must be strictly <= 12.95s.
# Replace the sample rows below with actual human-annotated timestamps:
# 1.250000\t1.650000\tasian_koel
# 1.800000\t2.250000\tasian_koel
```

### Reviewer Workflow Steps:
1. Open Audacity $\to$ Open `dataset/asian_koel/XC1069297.mp3`.
2. Click track dropdown $\to$ Select **Spectrogram**.
3. Create Label Track: `Tracks -> Add New -> Label Track` (or `Ctrl+B` on selection).
4. For each discrete call unit identified between 1.20s and 12.95s, drag to select its boundary and enter label `asian_koel`.
5. Export labels: `File -> Export -> Export Labels...` $\to$ Save as `XC1069297_human_labels.txt`.
6. Run the automated parser:
   ```python
   from scratch.annotation_tool import parse_audacity_labels
   records, errors = parse_audacity_labels(
       label_input="path/to/XC1069297_human_labels.txt",
       recording_id="XC1069297",
       reviewer_id="human_expert_reviewer",
       recording_duration_sec=12.95,
       default_status="CANDIDATE_AWAITING_REVIEW"
   )
   ```

---

## 7. Anti-Fabrication Safeguards & Verification Invariants

1. **Provisional Observation Preserved:** The macro observation for `XC1069297` in [`scratch/phase7e2_annotation_pilot.json`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/phase7e2_annotation_pilot.json) remains:
   - `reported_sound`: `"overlapping Koel sounds"`
   - `activity_span_sec`: $11.75\text{ s}$ ($1.20\text{ s}$ to $12.95\text{ s}$)
   - `discrete_call_intervals_provided`: `false`
   - `independent_verification`: `false`
2. **Zero Ingestion Without Prior Human Review:** No labels were ingested into `reviewed_intervals` for `XC1069297`. The intervals array contains only the 3 candidate intervals for `XC977432`.
3. **Verified Positive Ground Truth Count Strictly Zero:** `verified_positive_intervals_count: 0`.
4. **Queue Preserved:** Baseline SHA256 matches initial value (`6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff`).

---

## 8. Test Execution & Output Results

All relevant tests were executed and passed cleanly:

### 8.1 Workflow Validation Suite ([`scratch/validate_koel_spectrogram_review.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/validate_koel_spectrogram_review.py))
Command: `python scratch/validate_koel_spectrogram_review.py`
```text
========================================================
  EAHM PHASE 7E.4: ASIAN KOEL REVIEW WORKFLOW AUDIT     
========================================================
1. Queue Integrity Check:
   SHA256: 6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff
   [PASS] Primary queue is 100% byte-for-byte identical to baseline.

2. Physical Audio Properties (XC1069297.mp3):
   Exact Duration: 12.947479s
   Sample Rate:    48000 Hz
   File Size:      3742422 bytes
   [PASS] Physical duration confirmed: 12.947s (~12.95s).

3. Audacity Label Parser Capability Audit:
   Function signature: parse_audacity_labels(label_input, recording_id, reviewer_id, recording_duration_sec=None, default_label=None, default_status='VERIFIED_TARGET_SPECIES')
   [PASS] All expected parameters present: ['label_input', 'recording_id', 'reviewer_id', 'recording_duration_sec', 'default_label', 'default_status']
   [PASS] Compliant label parsing functional; sets CANDIDATE_AWAITING_REVIEW status.
   [PASS] Out-of-bounds timestamp (13.50s > 12.95s) strictly rejected.

4. Pilot Session Invariants Check (phase7e2_annotation_pilot.json):
   [PASS] Verified positive count is strictly 0.
   [PASS] XC1069297 observation preserved as unsegmented provisional envelope without synthetic calls.

========================================================
  PHASE 7E.4 WORKFLOW AUDIT: ALL CHECKS PASSED          
========================================================
```

### 8.2 Pilot Quality Checks ([`scratch/prepare_phase7e2_pilot.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/prepare_phase7e2_pilot.py))
Command: `python scratch/prepare_phase7e2_pilot.py`
- **Result:** **7 / 7 validation checks PASSED**.

### 8.3 Core Tool Validation Unit Tests ([`scratch/test_annotation_tool_validation.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/test_annotation_tool_validation.py))
Command: `python scratch/test_annotation_tool_validation.py`
- **Result:** **12 / 12 unit tests PASSED**.

### 8.4 Evidence Audit Suite ([`scratch/verify_phase7e3_evidence.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/verify_phase7e3_evidence.py))
Command: `python scratch/verify_phase7e3_evidence.py`
- **Result:** **ALL EVIDENCE CHECKS PASSED**.

---

## 9. Limitations & Next Steps

1. **Human Spectrogram Review Required:** The review protocol, parser, and template are fully prepared. Actual discrete call boundaries for `XC1069297` await external manual annotation by a human reviewer using Audacity.
2. **Double-Blind Consensus Pending:** Following manual boundary marking, candidate annotations must undergo secondary consensus review before any interval may be promoted to `VERIFIED_TARGET_SPECIES`.

---
*Report compiled in strict compliance with EAHM Phase 7E.4 safety guidelines. Zero production code, models, or databases modified. Original review queue preserved byte-for-byte.*
