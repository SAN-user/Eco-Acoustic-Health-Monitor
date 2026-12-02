# EAHM Phase 7E.2: Human Annotation Pilot Report
**Document ID:** `EAHM-REP-P7E2-ANNOTATION-PILOT`  
**Date:** 2026-10-21  
**Status:** Human Listening Observations Logged for All 3 Pilot Files — Candidate Intervals Ingested for House Crow (`XC977432`); Clarified Provisional Observations Recorded for Asian Koel (`XC1069297`) & Common Myna (`XC469478`); Independent Verification Pending  
**Author:** Bioacoustics ML Systems & Quality Assurance Team  
**Scope:** Controlled human audio annotation pilot across 3 held-out recordings of varying durations, ingestion of human-observed candidate call intervals for `XC977432`, structured persistence of provisional listening observations for Asian Koel (`XC1069297`), reconciliation and persistence of clarified listening observations for Common Myna (`XC469478`), schema constraint validation, and strict anti-fabrication safety compliance.

---

## 1. Executive Summary

Phase 7E.2 executes the controlled human audio annotation pilot for the Eco-Acoustic Health Monitor (EAHM). In this step, the clarified human listening observation for Common Myna recording `XC469478` ([`XC469478.mp3`](file:///c:/Users/HP/Desktop/Eco-Acoustic/dataset/myna/XC469478.mp3)) was validated and integrated into [`scratch/phase7e2_annotation_pilot.json`](file:///c:/Users/HP/Desktop/Eco-Acoustic/scratch/phase7e2_annotation_pilot.json). All three pilot recordings now have structured human listening observations recorded.

In strict adherence to the project's data integrity rules:
1. **Reconciliation of Common Myna timestamp clarification:** An initial observation reported an activity offset of 68.68 seconds, which exceeded the physical recording duration (68.33s) by +0.35s. The listener clarified the approximate activity end to **68.00 seconds** ($[1.46\text{s}, 68.00\text{s}]$, span $66.54\text{s}$). The discrepancy history and resolution were documented in metadata without fabricating synthetic boundaries.
2. **Zero synthetic call intervals fabricated:** For both Asian Koel (~10–20 calls) and Common Myna (~20–25 calls), broad acoustic activity envelopes were **not** mathematically divided into synthetic individual intervals. The broad envelopes are preserved exclusively as structured observation metadata.
3. **Preservation of species uncertainty and provisional status:** The Common Myna classification remains explicitly recorded as `UNCERTAIN_PROVISIONAL` (listener noted "likely Myna, but uncertain" with mixed calls and quiet background sounds).
4. **Verified ground truth count remains strictly zero:** Exactly **0 / 15 candidate slots** are certified as verified positive ground truth (`verified_positive_intervals_count: 0`). Neither species nor boundaries are marked as independently verified, preventing premature promotion of provisional listener notes into evaluation benchmark splits.
5. **Candidate intervals maintained for House Crow:** The three candidate intervals for `XC977432` (Call 1: 1.38–1.68s, Call 2: 2.03–2.38s, Call 3: 2.77–3.07s) remain recorded with `CANDIDATE_AWAITING_REVIEW` status and human-observation provenance.
6. **Primary review queue immutability guaranteed:** `scratch/manual_call_review_queue.json` remains completely untouched byte-for-byte (`SHA256: 6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff`).
7. **Production codebase isolated:** Zero production models, weights, schemas, or databases were altered.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              PHASE 7E.2 AUDIT & OBSERVATIONS SUMMARY                   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Pilot Recording Selection (3 Files / 3 Duration Tiers):                             │
│    - Short:  XC977432 (House Crow, 4.48s, 44.1 kHz) — 3 candidate intervals recorded.  │
│    - Medium: XC1069297 (Asian Koel, 12.95s, 48.0 kHz) — provisional observation logged.│
│    - Long:   XC469478 (Common Myna, 68.33s, 48.0 kHz) — clarified observation logged.  │
│                                                                                        │
│ 2. Candidate Intervals & Observations:                                                 │
│    - XC977432: 3 crow calls (1.38–1.68s, 2.03–2.38s, 2.77–3.07s); CANDIDATE status.   │
│    - XC1069297: ~10–20 overlapping Koel calls; span [1.20s, 12.95s] (11.75s span);    │
│                 Very confident species perception; discrete boundaries pending.        │
│    - XC469478: ~20–25 irregular Myna calls; clarified span [1.46s, 68.00s] (66.54s);   │
│                 Species confidence: UNCERTAIN_PROVISIONAL; discrete boundaries pending.│
│                                                                                        │
│ 3. Project File Persistence (scratch/phase7e2_annotation_pilot.json):                  │
│    - Human Observations Logged: 3 / 3 pilot files (100%).                              │
│    - Human Candidate Intervals Saved: 3 discrete calls (XC977432 only).                │
│    - Status Assigned: CANDIDATE_AWAITING_REVIEW (Unverified human listener observation)│
│    - Certified Verified Positives: Exactly 0 (Independent verification pending).       │
│                                                                                        │
│ 4. Primary Queue Integrity:                                                            │
│    - File: scratch/manual_call_review_queue.json (100% untouched).                    │
│    - SHA256: 6042e9823153d2ce21f9d0780fda4740aaa5e7b371e5fa6a1c70039cdb78c5ff.       │
│                                                                                        │
│ 5. Validation Check:                                                                   │
│    - 7 / 7 Validation Checks Passed cleanly.                                           │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Step 1 — Original Pilot Preparation & Selection

Three held-out test recordings were selected from `scratch/manual_call_review_queue.json` representing distinct duration tiers and target vocalization behaviors:

| Parameter | Recording 1 (Short) | Recording 2 (Medium) | Recording 3 (Long) |
| :--- | :--- | :--- | :--- |
| **Recording ID** | `XC977432` | `XC1069297` | `XC469478` |
| **Species Key** | `house_crow` | `asian_koel` | `myna` |
| **Common Name** | House Crow (*Corvus splendens*) | Asian Koel (*Eudynamys scolopaceus*) | Common Myna (*Acridotheres tristis*) |
| **Physical Duration** | 4.48 s | 12.95 s | 68.33 s |
| **Sample Rate** | 44,100 Hz | 48,000 Hz | 48,000 Hz |
| **Channels** | Mono | Mono | Mono |
| **Physical File** | `dataset/house_crow/XC977432.mp3` | `dataset/asian_koel/XC1069297.mp3` | `dataset/myna/XC469478.mp3` |
| **Scaffolded Slots** | 5 template slots | 5 template slots | 5 template slots |
| **Selection Rationale** | Shortest held-out recording in queue (4.48s); evaluates boundary setting on brief files and checks whether 5-slot scaffold is redundant for single/double calls. | Standard medium duration (12.95s); contains prominent, repetitive ascending *ko-el* tonal whistle bouts. | Long-duration recording (68.33s); features complex multi-call sequences (chatter, whistles, pauses) and ambient acoustic environment. |

*Safety verification: Source audio files, original dataset labels, and production models were not altered.*

---

## 3. Step 2 — Review Tooling and Capabilities

### 3.1 Tool Capability Audit (`scratch/annotation_tool.py`)
- **Audio Slicing & Context Loading:** Supported via `extract_interval_context()`.
- **Interval Boundary & Schema Validation:** Supported via `validate_interval()`.
- **Annotation Ingestion & Overlap Detection:** Supported via `add_reviewed_annotation()`.
- **Atomic Persistence & Safety Guard:** Supported via `save_reviewed()` (enforces prevention of queue overwrites).
- **Audacity Label Parsing & Duration Bounding:** Supported via `parse_audacity_labels()`.
- **Test Suite Verification:** 12 / 12 automated unit tests passing cleanly in `scratch/test_annotation_tool_validation.py`.
- **Interactive Audio Playback & GUI:** Headless CLI/scripting engine; external playback (Audacity / Sonic Visualiser) recommended for perceptual listening.

---

## 4. Step 3 — Ingestion and Tracking of Human Listening Observations

### 4.1 Detailed Breakdown of Pilot Observations Across All 3 Files

| Observation Field | Recording 1 (`XC977432`) | Recording 2 (`XC1069297`) | Recording 3 (`XC469478`) |
| :--- | :--- | :--- | :--- |
| **Physical File** | `dataset/house_crow/XC977432.mp3` | `dataset/asian_koel/XC1069297.mp3` | `dataset/myna/XC469478.mp3` |
| **Recording Duration** | 4.48 s | 12.95 s | 68.33 s |
| **Reported Sound** | "three crow calls" | "overlapping Koel sounds" | "mixed calls and background sounds" |
| **Perceived Species** | House Crow (*Corvus splendens*) | Asian Koel (*Eudynamys scolopaceus*) | Common Myna (*Acridotheres tristis*) |
| **Identification Certainty** | **HIGH_REPORTED_PROVISIONAL** | **VERY_CONFIDENT_PROVISIONAL** | **UNCERTAIN_PROVISIONAL** (likely Myna, but uncertain) |
| **Estimated Call Count** | 3 calls | ~10–20 calls (overlapping) | ~20–25 calls (approximate) |
| **Activity Interval** | 1.38–3.07 s (span: 1.69s) | 1.20–12.95 s (span: 11.75s) | **1.46–68.00 s** (span: 66.54s) |
| **Discrepancy History** | None (valid boundaries) | None (valid boundaries) | Initial 68.68s offset exceeded 68.33s file; **clarified to 68.00s** |
| **Continuous Calling?** | **NO** (3 discrete bursts) | **NO** (overlapping distinct whistle units) | **NO** (irregular episodic calls with pauses) |
| **Discrete Interval Status** | **3 candidate calls recorded** | Awaiting overlapping call segmentation | Awaiting discrete call bounds |
| **Review Status** | `CANDIDATE_INTERVALS_RECORDED_AWAITING_EXPERT_VERIFICATION` | `OBSERVATION_RECORDED_AWAITING_DISCRETE_CALL_TIMING` | `OBSERVATION_RECORDED_SPECIES_UNCERTAIN_AWAITING_DISCRETE_CALL_TIMING` |
| **Provenance** | `human_listener_observation` | `human_listener_observation` | `human_listener_observation` |
| **Independent Verification** | **NO** (`false`) | **NO** (`false`) | **NO** (`false`) |

### 4.2 Candidate Call Intervals for `XC977432`
For `XC977432`, discrete boundaries were provided, validated, and persisted:

| Call ID | Annotation ID | Start Time | End Time | Duration | Assigned Label | Status | Provenance | Independent Verification |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Call 1 | `XC977432_CALL_01` | 1.38 s | 1.68 s | 0.30 s | `house_crow` | `CANDIDATE_AWAITING_REVIEW` | `human_listener_observation` | **NO** (Unverified) |
| Call 2 | `XC977432_CALL_02` | 2.03 s | 2.38 s | 0.35 s | `house_crow` | `CANDIDATE_AWAITING_REVIEW` | `human_listener_observation` | **NO** (Unverified) |
| Call 3 | `XC977432_CALL_03` | 2.77 s | 3.07 s | 0.30 s | `house_crow` | `CANDIDATE_AWAITING_REVIEW` | `human_listener_observation` | **NO** (Unverified) |

### 4.3 Timestamp & Duration Validation
All activity spans and intervals were validated against physical file durations:
- `XC977432`: $0.0 \le 1.38\text{ s} < 3.07\text{ s} \le 4.48\text{ s}$ ($\Delta t = 1.69\text{ s}$). **VALID**.
- `XC1069297`: $0.0 \le 1.20\text{ s} < 12.95\text{ s} \le 12.95\text{ s}$ ($\Delta t = 11.75\text{ s}$). **VALID**.
- `XC469478`: $0.0 \le 1.46\text{ s} < 68.00\text{ s} \le 68.33\text{ s}$ ($\Delta t = 66.54\text{ s}$). **VALID**.

---

## 5. Step 4 — Project File Persistence vs. Verified Ground Truth

### 5.1 Structure in `scratch/phase7e2_annotation_pilot.json`
The clarified observation for `XC469478` is stored under `selected_recordings`:

```json
{
  "recording_id": "XC469478",
  "species_key": "myna",
  "duration_sec": 68.33,
  "tier": "LONG",
  "sample_rate_hz": 48000,
  "relative_path": "dataset\\myna\\XC469478.mp3",
  "absolute_path": "c:\\Users\\HP\\Desktop\\Eco-Acoustic\\dataset\\myna\\XC469478.mp3",
  "selection_rationale": "Long-duration held-out test recording (68.33s); tests multi-call annotation workflow across extended audio with chatter, pauses, and potential ambient biophony.",
  "candidate_slots_count": 5,
  "human_review_status": "OBSERVATION_RECORDED_SPECIES_UNCERTAIN_AWAITING_DISCRETE_CALL_TIMING",
  "human_listening_observation": {
    "collection_context": "Conversation human listening session",
    "reported_sound": "mixed calls and background sounds",
    "perceived_species": "myna",
    "species_identification_confidence": "UNCERTAIN_PROVISIONAL",
    "independent_verification": false,
    "estimated_call_count": "20-25 (approximate)",
    "call_distribution": "mixed calls, quiet background noise, different sounds",
    "first_call_onset_sec": 1.46,
    "last_call_offset_sec": 68.0,
    "activity_span_sec": 66.54,
    "discrete_call_intervals_provided": false,
    "provenance": "human_listener_observation",
    "timestamp_discrepancy_history": {
      "initial_reported_offset_sec": 68.68,
      "discrepancy_detail": "Initial reported offset 68.68s exceeded physical recording duration (68.33s) by +0.35s.",
      "clarified_offset_sec": 68.0,
      "resolution": "Superseded by listener clarification to 68.00s; validated within 68.33s physical duration."
    },
    "notes": "Human reviewer noted likely Common Myna, but uncertain (species confidence: UNCERTAIN_PROVISIONAL). Observed approximately 20–25 calls with mixed calls, quiet background noise, and different sounds. Activity start: 1.46s; clarified activity end: 68.00s (supersedes earlier 68.68s report which exceeded file duration by 0.35s). Discrete call boundaries not provided; preserved as provisional observation without synthetic subdivision. Independent verification: false.",
    "timestamps_validated_against_duration": true
  }
}
```

### 5.2 Preservation of Data Integrity Principles
1. **Audit Trail for Discrepancy Reconciliation:** The initial observation reported an offset of 68.68s ($+0.35\text{s}$ over file end). Rather than silently clipping or modifying the timestamp, the clarification from the listener ($68.00\text{s}$) is formally recorded with an explicit `timestamp_discrepancy_history` block.
2. **Separation of Broad Envelope from Discrete Calls:** The observation interval $[1.46\text{ s}, 68.00\text{ s}]$ represents a complex acoustic sequence with ambient background noise and pauses. It was **not** inserted into `reviewed_intervals` as a single 66.54-second call.
3. **Strict Anti-Fabrication Ruling:** No mathematical subdivision into 20–25 equal segments was performed.
4. **Verified Ground Truth Count Maintained at Zero:** Verified positive count remains strictly `0`. No interval from `XC469478` or `XC1069297` has been marked `VERIFIED_TARGET_SPECIES`.
5. **Primary Queue Untouched:** `scratch/manual_call_review_queue.json` remains preserved byte-for-byte.

---

## 6. Step 5 — Output Validation Results

Validation was executed programmatically via `scratch/prepare_phase7e2_pilot.py`:

| Check ID | Validation Requirement | Evaluation Method | Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **CHECK_1** | All recording IDs exist | Cross-reference against primary review queue | `XC977432`, `XC1069297`, `XC469478` confirmed present | **PASS** |
| **CHECK_2** | Timestamps valid for recordings | Validate spans and discrete intervals against physical durations | `XC977432`: [1.38s, 3.07s] $\le$ 4.48s; `XC1069297`: [1.20s, 12.95s] $\le$ 12.95s; `XC469478`: [1.46s, 68.00s] $\le$ 68.33s. Discrete intervals: 3 calls $\le$ 4.48s. | **PASS** |
| **CHECK_3** | Schema conformance | Validate status and taxonomy label enumerations | Enforces 5 valid statuses and 8 taxonomy labels | **PASS** |
| **CHECK_4** | Overlapping representation | Test multi-species overlap detector & candidate intervals | Engine confirmed operational; 0 unintended overlaps in `XC977432` candidate intervals | **PASS** |
| **CHECK_5** | Reviewer & provenance fields | Verify reviewer identity and provenance tracking | Top-level reviewer: `human_reviewer_conversation_session`; all observations retain `provenance: human_listener_observation` | **PASS** |
| **CHECK_6** | Uncertain not counted as positive | Ensure candidate and uncertain calls are not counted as verified | Verified positive count = 0 (0 verified ground truth); Candidate count = 3; Uncertain count = 0; Myna provisional uncertainty preserved = True | **PASS** |
| **CHECK_7** | Original queue preserved byte-for-byte | SHA256 checksum comparison | Initial: `6042e9823153d2ce...`<br>Current: `6042e9823153d2ce...` (Exact match) | **PASS** |

---

## 7. Remaining Annotation Workload

| Tier / Category | Total Recordings | Total Duration | Candidate Slots | Logged Observations | Discrete Candidate Calls | Verified Discrete Calls | Pending Review Slots |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 7E.2 Pilot** | 3 | 85.76 s | 15 | 3 (100%) | 3 (20%) | 0 (0%) | 12 (80%) |
| **Full Phase 7E Queue** | 30 | 1,121.81 s | 170 | 3 (1.8%) | 3 (1.8%) | 0 (0%) | 167 (98.2%) |

---

## 8. Limitations, Remaining Uncertainty, and Next Steps

### 8.1 Remaining Uncertainty & Quality Considerations
1. **Taxonomic Uncertainty in Common Myna (`XC469478`):** The listener reported "likely Myna, but uncertain" alongside mixed background noises. This file requires formal acoustic comparison against Common Myna reference chatter and Asian Pied Starlings or secondary expert adjudication.
2. **Acoustic Overlap in Asian Koel (`XC1069297`):** Co-occurring whistle contours spanning $[1.20\text{ s}, 12.95\text{ s}]$ require multi-track spectrogram segmentation to isolate individual overlapping whistle units.
3. **Discrete Call Boundary Timing Gap:** Individual start/end timestamps are pending for the ~10–20 Koel calls and ~20–25 Myna calls.
4. **Single-Observer Classification:** All observations reflect single-listener reports without double-blind consensus verification.

### 8.2 Recommended Next Steps
1. **Audacity Discrete Call Annotation for Myna (`XC469478`):**
   - Open `dataset/myna/XC469478.mp3` in Audacity spectrogram view.
   - Demarcate start/end timestamps for each of the ~20–25 discrete vocalizations between 1.46s and 68.00s.
   - Confirm or adjudicate the taxonomic classification.
2. **Spectrogram Annotation for Asian Koel (`XC1069297`):**
   - Demarcate the ~10–20 overlapping whistle units between 1.20s and 12.95s.
3. **Consensus Expert Review & Benchmark Promotion:**
   - Submit candidate annotations from all three files to a secondary bioacoustics reviewer before promoting status from `CANDIDATE_AWAITING_REVIEW` to `VERIFIED_TARGET_SPECIES`.

---
*Report compiled in strict compliance with EAHM Phase 7E.2 safety guidelines. Zero production code, models, or databases modified. Original review queue preserved byte-for-byte.*
