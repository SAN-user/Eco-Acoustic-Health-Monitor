# EAHM Phase 7E: Human Annotation Workflow and Test-Data Readiness Report
**Document ID:** `EAHM-REP-P7E-ANNOTATION-READINESS`  
**Date:** 2026-10-19  
**Status:** Workflow Specification & Audit Completed (Read-Only)  
**Author:** Bioacoustics Quality Assurance & ML Data Systems Engineering Team  
**Scope:** Formal audit of the call-level review queue, specification of the human annotation protocol, quality controls, prevention of data leakage, and test-data readiness verification.

---

## 1. Executive Summary

Phase 7E addresses a foundational vulnerability in bioacoustic model evaluation: **the reliance on whole-file labels or automated heuristic energy markers as pseudo-ground truth**. 

Before conducting the pretrained model benchmark (Google Perch 2.0 / BirdNET), a rigorous, leak-free, auditable workflow must be established to obtain human-verified call intervals.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              PHASE 7E AUDIT & READINESS SUMMARY                        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Review Queue Audit (scratch/manual_call_review_queue.json):                         │
│    - Total recordings: 30 held-out test files (1,121.81 seconds total duration).       │
│    - Total review slots: 170 candidate intervals.                                      │
│    - Heuristic slots: 25 automated STFT energy bursts on XC509417 (unconfirmed).       │
│    - Unreviewed template slots: 145 empty slots across 29 recordings.                  │
│    - Ground-truth verification count: Exactly 0 / 170 (0.0%).                          │
│                                                                                        │
│ 2. Audio Asset Availability:                                                           │
│    - 100% of the 30 audio files exist on local disk in dataset/<species>/<filename>.   │
│    - Audio durations match physical FLAC/MP3 stream lengths to within ±0.01 seconds.   │
│                                                                                        │
│ 3. Structural Nuances & Discrepancies Noted:                                           │
│    - The fixed 5-slot scaffold per recording is provisional: short recordings (e.g.    │
│      XC977432 @ 4.48s) may contain only 1–2 calls, whereas long recordings (e.g.     │
│      XC952081 @ 106.57s) contain numerous vocalization bouts.                          │
│    - XC509417 contains 13 overlapping intervals (>50% window overlap), collapsing to   │
│      only 15 unique acoustic vocalization bouts.                                       │
│                                                                                        │
│ 4. Quality Control & Anti-Leakage Policies:                                            │
│    - Strict prohibition on using test audio or test annotations for model tuning.      │
│    - Clear taxonomy of annotation states (Candidate, Uncertain, Verified, Distractor). │
│    - Dual-annotator agreement protocol with Cohen's kappa for ambiguous calls.         │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Step 1 — Audit of the Review Queue

The review queue located at `scratch/manual_call_review_queue.json` was programmatically audited across all 30 held-out test recordings:

### 2.1 File Availability and Boundary Audit

| Species Key | Recording ID | File Name | Duration (s) | File on Disk? | Duration Match? | Review Slots | Heuristic Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `asian_koel` | `XC1069297` | `XC1069297.mp3` | 12.95 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `asian_koel` | `XC1069344` | `XC1069344.mp3` | 7.82 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `asian_koel` | `XC1071405` | `XC1071405.mp3` | 12.45 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `asian_koel` | `XC1096403` | `XC1096403.mp3` | 23.67 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `asian_koel` | `XC1136884` | `XC1136884.mp3` | 20.56 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `bulbul` | `XC1104093` | `XC1104093.mp3` | 14.69 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `bulbul` | `XC1107305` | `XC1107305.mp3` | 26.25 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `bulbul` | `XC1155855` | `XC1155855.mp3` | 25.08 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `bulbul` | `XC509417` | `XC509417.mp3` | 326.44 | **Yes** | **Exact** | 25 | **Heuristic (Phase 4 STFT)** |
| `house_crow` | `XC1104274` | `XC1104274.mp3` | 10.10 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `house_crow` | `XC1138237` | `XC1138237.mp3` | 19.93 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `house_crow` | `XC1138238` | `XC1138238.mp3` | 39.13 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `house_crow` | `XC1151974` | `XC1151974.mp3` | 28.93 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `house_crow` | `XC1151978` | `XC1151978.mp3` | 12.68 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `house_crow` | `XC1157333` | `XC1157333.mp3` | 23.04 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `house_crow` | `XC951396` | `XC951396.mp3` | 72.02 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `house_crow` | `XC977432` | `XC977432.mp3` | 4.48 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `myna` | `XC469478` | `XC469478.mp3` | 68.33 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `myna` | `XC499658` | `XC499658.mp3` | 31.40 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `myna` | `XC652569` | `XC652569.mp3` | 28.09 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC1075085` | `XC1075085.mp3` | 40.60 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC1085991` | `XC1085991.mp3` | 10.61 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC1096392` | `XC1096392.mp3` | 12.72 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC1096393` | `XC1096393.mp3` | 9.35 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC1096595` | `XC1096595.mp3` | 5.29 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC951920` | `XC951920.mp3` | 69.07 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC952073` | `XC952073.mp3` | 18.95 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC952081` | `XC952081.mp3` | 106.57 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC952178` | `XC952178.mp3` | 26.00 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| `peacock` | `XC979542` | `XC979542.mp3` | 14.61 | **Yes** | **Exact** | 5 | Empty (Unreviewed) |
| **Total** | **30 files** | — | **1,121.81 s** | **30 / 30 (100%)** | **30 / 30 (100%)** | **170 slots** | **0 Verified** |

### 2.2 Discrepancies and Structural Limitations Identified
1. **XC509417 Heuristic Marker Conflation Risk:**  
   The 25 intervals for `XC509417` contain populated timestamps (e.g., `(5.74, 5.90)`, `(9.41, 9.57)`). These were derived automatically by Short-Time Fourier Transform (STFT) spectral peak energy detection in Phase 4. They carry the status `HEURISTIC_STFT_PROVISIONAL_UNCONFIRMED`. **They must not be treated as ground truth without visual and auditory confirmation by a human reviewer.**
2. **Fixed 5-Slot Scaffolding vs. Natural Vocalization Distribution:**  
   The remaining 29 recordings each possess exactly 5 template slots (`slot_01` through `slot_05`). In practice, short recordings like `XC977432` (4.48s) or `XC1096595` (5.29s) may contain only one or two vocalizations, while long recordings like `XC952081` (106.57s) contain numerous calling bouts. The human reviewer must be empowered to leave excess slots blank or add additional intervals dynamically.
3. **Absence of Call-Type Metadata:**  
   The provisional label reflects only the species key (`asian_koel`, `bulbul`, etc.). Avian vocalizations comprise distinct acoustic structures (e.g., songs, contact chirps, territorial calls, alarm shrieks) that behave very differently under windowing. The workflow must allow capturing vocalization type.

---

## 3. Step 2 — Human Review Workflow Specification

### 3.1 Safest Inspection Modality
To inspect audio without modifying production databases or risking runtime crashes, two safe inspection paths are supported:
1. **Interactive CLI / Script Workflow:**  
   A dedicated, isolated script ([`scratch/annotation_tool.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/annotation_tool.py)) enables the reviewer to load recordings, compute Mel spectrograms, play audio slices, and write verified records to an isolated output file (`scratch/reviewed_call_annotations.json`).
2. **Standard Bioacoustic Tools (Audacity / Sonic Visualiser / Raven Lite):**  
   Reviewers open the original audio files (`dataset/<species>/<filename>`) directly in standard bioacoustic software. Spectrogram settings: FFT window 1024 or 2048, Hann window, 75% overlap, frequency range 0–10,000 Hz. Reviewers export timestamp markers as TSV or enter them directly into the review schema.

### 3.2 Formal Annotation Record Schema
Each human-reviewed annotation must adhere to the following schema:

```json
{
  "annotation_id": "REV_XC1069297_01",
  "recording_id": "XC1069297",
  "start_time_sec": 2.15,
  "end_time_sec": 3.40,
  "duration_sec": 1.25,
  "vocalization_type": "song_kuoo_call",
  "assigned_label": "asian_koel",
  "annotation_status": "VERIFIED_TARGET_SPECIES",
  "reviewer_id": "expert_bioacoustics_01",
  "confidence_level": "HIGH",
  "signal_to_noise": "CLEAN",
  "overlapping_species": [],
  "provenance": "Audacity spectrogram visual & auditory inspection (FFT 1024)",
  "notes": "Classic ascending whistle; clear harmonics up to 4 kHz."
}
```

### 3.3 Permitted Annotation Status Values
The workflow strictly enforces mutual exclusivity across five states:

```
┌─────────────────────────────────┬────────────────────────────────────────────────────────┐
│ Annotation Status Code          │ Operational Definition & Criteria                      │
├─────────────────────────────────┼────────────────────────────────────────────────────────┤
│ CANDIDATE_AWAITING_REVIEW       │ Raw slot or heuristic candidate; zero human review.   │
│ REVIEWED_UNCERTAIN              │ Human inspected; vocalization faint, degraded, or      │
│                                 │ ambiguous species identity; flagged for adjudication.  │
│ VERIFIED_TARGET_SPECIES         │ Human confirmed positive call of target species with   │
│                                 │ unambiguous acoustic signature.                        │
│ VERIFIED_BACKGROUND_INTERVAL    │ Human confirmed interval (>=3.0s) containing only      │
│                                 │ wind, rain, silence, or insects; zero bird calls.      │
│ VERIFIED_NON_TARGET_DISTRACTOR  │ Human confirmed vocalization of a non-target animal    │
│                                 │ (e.g., dog, cat, rooster, non-target passerine).       │
└─────────────────────────────────┴────────────────────────────────────────────────────────┘
```

---

## 4. Step 3 — Data Leakage Prevention

### 4.1 Strict Partitioning of Held-Out Test Data
To ensure that benchmark results reflect genuine out-of-sample generalization:
1. **Complete Split Isolation:**  
   The 30 test recordings (`XC1069297`, `XC509417`, etc.) were established in Phase 5 as held-out test data. **Under no circumstances may features or annotations derived from these 30 recordings be used to train, retrain, or tune any classifier head.**
2. **Zero In-Sample Threshold Tuning:**  
   Confidence thresholds, margin gates, and energy thresholds must be selected using training/validation data only. Post-hoc threshold tuning on the 170 test intervals constitutes data leakage and will invalidate benchmark conclusions.
3. **Handling Absence of Independent Human Review:**  
   If qualified bioacousticians are unavailable to review the test queue prior to model evaluation, the benchmark **must explicitly document this limitation** and report whole-file metrics alongside heuristic interval metrics, without claiming certified call-level precision or recall.

---

## 5. Step 4 — Annotation Quality Controls

### 5.1 Protocol for Ambiguous Calls
- **Definition:** Vocalizations that are heavily masked by wind noise, distant (>30 dB attenuation), or acoustically intermediate between related taxa (e.g., Bulbul vs. passerine chirp).
- **Rule:** The reviewer must assign `annotation_status: "REVIEWED_UNCERTAIN"` and `confidence_level: "LOW"`. Ambiguous calls are excluded from primary species F1 scoring but retained in false-alarm analysis.

### 5.2 Protocol for Overlapping / Polyphonic Calls
- **Definition:** Intervals where multiple individuals or different species vocalize simultaneously (e.g., House Crow calling over ambient Koel song).
- **Rule:** Each vocalization is annotated as a **distinct record** with its own `start_time_sec`, `end_time_sec`, and `assigned_label`. Overlapping records share identical or intersecting time ranges. Reviewers tag both records with `overlapping_species: ["house_crow", "asian_koel"]`.

### 5.3 Protocol for Verified Background Intervals
- **Definition:** Ambient intervals used to evaluate false bird alert rates.
- **Rule:** A verified background interval must be at least **3.0 seconds long** and located at least **2.5 seconds away** from any bird vocalization. The reviewer must verify that no faint background singing or distress calling is audible.

### 5.4 Adjudication of Conflicting Annotations
- Where two annotators disagree on species identity or interval boundaries ($\Delta t > 0.3\text{ s}$), the recording is escalated to a lead reviewer. If consensus cannot be reached, the interval is locked as `REVIEWED_UNCERTAIN`.

### 5.5 Provenance Logging
- Every annotation record must log:
  - `reviewer_id`: Standardized reviewer identifier.
  - `provenance`: Tool name, FFT window size, and playback volume.
  - `created_at`: ISO 8601 UTC timestamp.

---

## 6. Outstanding Requirements and Risks

| Risk / Unresolved Question | Potential Impact | Required Mitigation |
| :--- | :--- | :--- |
| **Reviewer Availability** | Lack of qualified bioacoustic annotators delays human review of 170 slots. | Engage an ornithologist or trained audio specialist; utilize Audacity TSV export. |
| **XC509417 Boundary Inaccuracies** | The 25 heuristic markers in XC509417 are overly narrow (0.16–0.30s), clipping call tails. | Human reviewer must expand boundaries to capture full acoustic decay envelopes. |
| **Short Audio File Limitations** | Files < 10s duration cannot support 5 distinct non-overlapping calls. | Reviewer leaves unused slots blank; system dynamically trims empty slots upon review export. |
| **Python 3.14 Runtime Dependency** | Pretrained model execution blocked until secondary Python 3.11 venv or ONNX runtime is established. | Maintain baseline Model A / Model D / AST comparisons while environment setup is addressed. |

---

## 7. Final Recommendations and Minimum Safe Next Step

1. **Preserve Queue Integrity:**  
   Keep `scratch/manual_call_review_queue.json` in its pristine state as the initial unreviewed queue.
2. **Execute Human Review Workflow:**  
   Deploy [`scratch/annotation_tool.py`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/annotation_tool.py) or an Audacity-based TSV workflow to begin populating `scratch/reviewed_call_annotations.json` for the 30 test recordings.
3. **Await Formal Review Completion:**  
   Do not evaluate pretrained model call-level recall or claim verified accuracy until at least 50 call intervals across all five target species have received verified human inspection.

---
*Report compiled without modifying production code, database entries, model weights, or existing audio assets.*
