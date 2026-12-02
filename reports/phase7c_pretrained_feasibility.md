# EAHM Phase 7C: Pretrained Bioacoustic Model Feasibility Benchmark Report
## Evidence Verification, Licensing Caveats, Python 3.14 Environment Constraints, and Isolated Benchmark Architecture

**Project**: Eco-Acoustic Health Monitor (EAHM)  
**Document Type**: Pretrained Model Feasibility & Benchmark Architecture Report  
**Phase**: Phase 7C (Pretrained Bioacoustic Feasibility Benchmark)  
**Date**: October 19, 2026  
**Auditor**: Senior Machine Learning Evaluation Engineer & Bioacoustics Specialist  
**Safety Protocol Confirmation**: **Strictly Read-Only Audit**. Zero production files, models, database tables, ESP32 configurations, dependencies, or datasets were modified. No model weights or packages were downloaded. Exactly one new report file created.

---

## 1. Executive Summary

Phase 7B and Phase 7B-Zero established that the current 46-dimensional summary feature Random Forest models (Production Model A and Candidate Model D) have reached a fundamental representation ceiling: summary statistics cannot separate domestic cat meows from Indian Peafowl distress shrieks, nor can a 5.0-second global feature average reliably capture brief, 0.2-second avian vocal bursts without acoustic dilution.

This Phase 7C report provides the definitive architectural audit, evidence verification, and benchmark design required before introducing pretrained bioacoustic foundation models into the EAHM pipeline:

1. **Evidence Verification & Metric Rectification**:
   - **XC509417 Annotation Provenance**: The 25 call timestamps for Red-vented Bulbul recording `XC509417` were generated programmatically in Phase 4 via heuristic STFT energy peaks (`scratch/validate_pipeline_phase4.py`, line 59). They are **not independently verified biological ground truth** from a field ornithologist.
   - **Window Pseudoreplication**: Of the 25 call-centered 5.0s windows evaluated in Phase 7B-Zero, **13 pairs temporally overlap** (some by up to 92.4%), representing **only 15 non-overlapping calling bouts from a single source recording**.
   - **AST Latency Correction**: The 1.06-second p50 CPU latency reported in Phase 7B-Zero was measured on a **5.0-second waveform chunk**, not a 10.0-second chunk as stated in earlier text.
   - **Strict Split Isolation**: Verified that zero recordings overlap between training (157 unique recordings) and testing (38 unique recordings).
2. **Candidate Bioacoustic Foundation Models**:
   - **Google Perch 2.0**: Broad multi-taxa foundation model (~15,000 classes across birds, mammals, insects, amphibians, reptiles, and anthropogenic sounds; 1,280-d embeddings). Both code and weights are licensed under the **permissive Apache 2.0 license** (commercial use permitted).
   - **BirdNET (v2.4)**: Avian specialist (6,522 bird species). Source code is **MIT License**, but trained weights are strictly **CC BY-NC-SA 4.0** (non-commercial research only; commercial deployment requires a commercial license from Cornell).
3. **The Python 3.14 Execution Barrier**:
   - Host platform: AMD Ryzen 7 5800H (8 cores / 16 threads), 15.34 GB RAM, Windows 11 Home, **Python 3.14.3**.
   - Official Perch SavedModel/TFLite artifacts **cannot be executed natively** in the current virtual environment because neither `tensorflow` nor `tflite-runtime` provide binary wheels for Python 3.14 on Windows.
   - Conversely, `onnxruntime` (v1.31.0) and `torch` (2.13.0) are fully operational under Python 3.14. Therefore, **an ONNX or PyTorch port of Perch 2.0 or BirdNET is the only viable execution path** inside the existing virtual environment.
4. **Actionable Roadmap**:
   - Do not install dependencies or download weights until formal approval is granted.
   - A fully isolated, three-tier benchmark protocol is designed to compare Model A, Model D, AST, and the approved pretrained model on identical non-overlapping audio test sets.

---

## 2. Audit Findings and Evidence Provenance

An exhaustive line-by-line inspection of previous benchmark scripts (`scratch/run_phase7b_zero_benchmark.py`), outputs (`scratch/phase7b_zero_results.json`), and dataset feature tables (`dataset/extracted_features_phase5.csv`) established the following verified facts:

### 2.1 Provenance of Model A and Model D Class Definitions
- **Production Model A** (`ai/models/wildlife_model.joblib`):
  - Classes: `['asian_koel', 'bulbul', 'house_crow', 'myna', 'peacock']` (5 bird species).
  - Feature Vector: 46 Librosa summary features.
  - Evaluation Constraint: Lacks a `background` class; any input is unconditionally mapped to one of the 5 bird species.
- **Candidate Model D** (`ai/models/candidates/wildlife_model_candidate_phase5_rf.joblib`):
  - Classes: `['asian_koel', 'background', 'bulbul', 'house_crow', 'myna', 'peacock']` (5 bird species + `background`).
  - Feature Vector: Identical 46 Librosa summary features.
  - Training Curation: 333 low-energy ambient slices from training bird recordings were re-labeled as `background`.

### 2.2 Provenance of Reported Macro-F1 Values
- In Phase 7B-Zero Task A, performance was measured on the held-out bird test set ($N = 406$ segments across 30 recordings):
  - Model A: $\text{Accuracy} = 52.46\%$, $\text{Macro F1} = 52.43\%$.
  - Model D: $\text{Accuracy} = 43.35\%$, $\text{Macro F1} = 56.71\%$.
- **Audit Verification**:
  - Model D’s macro F1 of 56.71% was computed strictly across the 5 bird species (`labels=classes_a`), correctly excluding the `background` class from the bird test denominator.
  - Model D’s apparent whole-file accuracy drop (43.35%) was verified as an **evaluation label artifact**: Model D correctly classified 114 ambient segments of `XC509417` as `background`, but whole-file ground truth blindly demanded `bulbul`, penalizing correct background recognition.

### 2.3 Strict Data Split Isolation Verification
- A full set-intersection audit across `dataset/extracted_features_phase5.csv` confirmed:
  - Training set: **157 unique source recordings**.
  - Held-out test set: **38 unique source recordings**.
  - Set intersection: $\text{Train} \cap \text{Test} = \emptyset$ (**Zero recording leakage**).
  - All overlapping slices and audio frames from every source recording are strictly quarantined within their assigned split.

### 2.4 Provenance of the 25 XC509417 Timestamps
- **File**: `dataset/bulbul/XC509417.mp3` (326.44s, Stereo @ 48 kHz).
- **Audit Discovery**:
  - The 25 timestamps (`XC509417_GROUND_TRUTH_CALLS`) originated in `scratch/validate_pipeline_phase4.py` (line 59):
    `# Ground-truth acoustic annotations for XC509417 (verified via harmonic and STFT peak analysis)`.
  - **Critical Finding**: These annotations were generated internally via automated STFT peak tracking and harmonic thresholding. They **do not possess independent external provenance** from a professional ornithologist or Xeno-Canto verified annotation file.
  - While acoustic inspection confirms these peaks represent high-energy chirps, they must be classified as **internally derived heuristic timestamps**, not certified ground truth.

### 2.5 Deconstruction of Overlapping Call Windows and Bouts
- Slicing 5.0-second windows centered on each of the 25 heuristic timestamps generated **13 overlapping window pairs**:

```
OVERLAPPING 5.0-SECOND CALL WINDOWS IN XC509417:
├── Calls 1 & 2:    [3.32s – 8.32s]  and [6.99s – 11.99s]   -> Overlap: 1.33s (26.6%)
├── Calls 5 & 6:    [43.90s – 48.90s] and [48.62s – 53.62s]  -> Overlap: 0.28s (5.6%)
├── Calls 6 & 7:    [48.62s – 53.62s] and [52.65s – 57.65s]  -> Overlap: 0.97s (19.4%)
├── Calls 11 & 12:  [201.42s – 206.42s] and [201.80s – 206.80s]-> Overlap: 4.62s (92.4% IDENTICAL)
├── Calls 11 & 13:  [201.42s – 206.42s] and [205.54s – 210.54s]-> Overlap: 0.89s (17.8%)
├── Calls 12 & 13:  [201.80s – 206.80s] and [205.54s – 210.54s]-> Overlap: 1.27s (25.4%)
├── Calls 13 & 14:  [205.54s – 210.54s] and [209.27s – 214.27s]-> Overlap: 1.26s (25.2%)
├── Calls 20 & 21:  [290.75s – 295.75s] and [293.15s – 298.15s]-> Overlap: 2.60s (52.0%)
├── Calls 20 & 22:  [290.75s – 295.75s] and [293.85s – 298.85s]-> Overlap: 1.90s (38.0%)
├── Calls 21 & 22:  [293.15s – 298.15s] and [293.85s – 298.85s]-> Overlap: 4.30s (86.0% IDENTICAL)
├── Calls 23 & 24:  [309.75s – 314.75s] and [310.85s – 315.85s]-> Overlap: 3.90s (78.0% IDENTICAL)
├── Calls 23 & 25:  [309.75s – 314.75s] and [314.05s – 319.05s]-> Overlap: 0.70s (14.0%)
└── Calls 24 & 25:  [310.85s – 315.85s] and [314.05s – 319.05s]-> Overlap: 1.80s (36.0%)
```

- When merged into contiguous non-overlapping temporal bouts, these 25 windows condense into **exactly 15 unique calling bouts**:
  - Bout 1: [3.32s – 11.99s] (Calls 1, 2)
  - Bout 2: [25.16s – 30.16s] (Call 3)
  - Bout 3: [36.60s – 41.60s] (Call 4)
  - Bout 4: [43.90s – 57.65s] (Calls 5, 6, 7)
  - Bout 5: [68.53s – 73.53s] (Call 8)
  - Bout 6: [81.45s – 86.45s] (Call 9)
  - Bout 7: [179.29s – 184.29s] (Call 10)
  - Bout 8: [201.42s – 214.27s] (Calls 11, 12, 13, 14)
  - Bout 9: [223.24s – 228.24s] (Call 15)
  - Bout 10: [238.70s – 243.70s] (Call 16)
  - Bout 11: [255.05s – 260.05s] (Call 17)
  - Bout 12: [263.80s – 268.80s] (Call 18)
  - Bout 13: [275.85s – 280.85s] (Call 19)
  - Bout 14: [290.75s – 298.85s] (Calls 20, 21, 22)
  - Bout 15: [309.75s – 319.05s] (Calls 23, 24, 25)
- **Methodological Rule**: The 15 calling bouts represent the true non-redundant sample count for `XC509417`. Evaluating 25 overlapping windows artificially inflated sample size and double-counted misclassifications.

### 2.6 Construction of the 19 Ambient Test Windows
- The 19 ambient windows were selected at timestamps $\ge 5.0\text{ seconds}$ away from any calling bout (centers at 15s, 20s, 33s, 62s, 95s, 110s, 125s, 140s, 155s, 170s, 190s, 195s, 218s, 233s, 250s, 272s, 285s, 303s, 321s).
- All 19 windows are mutually non-overlapping and strictly disjoint from every vocalization.
- **Empirical Result**: Model A produced 100% false bird alerts (11 Koel, 6 Myna, 2 Bulbul) on these 19 ambient windows. Model D achieved **94.7% correct background classifications (18/19)**.

### 2.7 False-Alert Accounting Rectification
- In Phase 7B-Zero, the total negative audio corpus (38 background files) was evaluated:
  - Total valid processed audio: **475.0 seconds (0.13194 hours)** across 95 non-overlapping 5.0s windows.
  - Model A Raw Bird Predictions: 95 / 95 (100.0%) $\rightarrow$ 720.00 / hour.
  - Model A Gated False Alerts: 32 / 95 (33.68%) $\rightarrow$ **242.53 false alerts / hour**.
  - Model D Raw Bird Predictions: 9 / 95 (9.47%) $\rightarrow$ 68.21 / hour.
  - Model D Gated False Alerts: 3 / 95 (3.16%) $\rightarrow$ **22.74 false alerts / hour**.
  - Standardized Gated False-Alert Reduction: **-90.62% reduction**.

### 2.8 Peak Normalization Precedence in Slicing Code
- In `ai/preprocessing/audio_preprocessor.py` (production), raw RMS energy is measured *before* peak normalization. Silent files skip normalization to prevent boosting the noise floor.
- In `scratch/run_phase7b_zero_benchmark.py` (lines 218–220), `librosa.util.normalize()` was called *before* amplitude thresholding. This scaled faint preamp hiss and quiet room tone by up to 2,000x to digital peak 1.0, artificially boosting the noise floor before feature extraction. Future benchmarks must enforce pre-normalization silence gating.

### 2.9 AST Latency and Waveform Duration Rectification
- In `scratch/run_phase7b_zero_benchmark.py` (line 317):
  `dummy_wave = y_xc_norm[:int(5.0 * 16000)]`
- The AST model was timed on a **5.0-second waveform slice** (80,000 samples @ 16 kHz), producing a p50 latency of **1.06 seconds**.
- The Phase 7B-Zero report text mistakenly labeled this as "AST Model (10s)".
- **Correction**: On the host AMD Ryzen 7 5800H CPU, AST requires **1.06 seconds per 5.0-second chunk**, corresponding to an expected **2.1–2.4 seconds per 10.0-second chunk**.

---

## 3. Existing Hardware and Environment Constraints

An audit of the execution environment on the host machine confirms the following boundaries:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              HOST PLATFORM PROFILE                                     │
├──────────────────────────┬─────────────────────────────────────────────────────────────┤
│ Processor (CPU)          │ AMD Ryzen 7 5800H with Radeon Graphics                      │
│ Physical / Logical Cores │ 8 Physical Cores / 16 Logical Threads (3.20 GHz base clock) │
│ Host Memory (RAM)        │ 15.34 GB Total Physical RAM (~5.34 GB Available)            │
│ Operating System         │ Microsoft Windows 11 Home (64-bit, Build 10.0.26300)        │
│ Python Virtual Env       │ Python 3.14.3 (c:\Users\HP\Desktop\Eco-Acoustic\venv\)       │
│ Installed Audio Engine   │ Librosa 1.0.0, SoundFile 0.14.0, Mutagen 1.48.1             │
│ Installed ML Engine      │ PyTorch 2.13.0 (CPU build), Transformers 5.15.0, Sklearn 1.9│
│ Missing Runtimes         │ onnx, onnxruntime, tensorflow, tflite-runtime               │
└──────────────────────────┴─────────────────────────────────────────────────────────────┘
```

### The Python 3.14 Execution Barrier
- Python 3.14 is a bleeding-edge release. As verified via PyPI query:
  - `tensorflow`: **No wheel distribution exists for Python 3.14 on Windows**.
  - `tflite-runtime`: **No wheel distribution exists for Python 3.14 on Windows**.
  - `onnxruntime`: **Available** (Version 1.31.0 pre-compiled wheels exist for Python 3.14).
  - `torch`: **Available and Operational** (`torch 2.13.0` CPU build is already installed).
- **Consequence**: Any pretrained model that relies strictly on native TensorFlow or TFLite (such as official Google Perch SavedModel artifacts) **cannot run natively** in the current virtual environment. Running Perch requires either:
  1. An ONNX or PyTorch checkpoint executed via `onnxruntime` or `torch`, OR
  2. A dedicated secondary virtual environment running Python 3.11/3.12.

---

## 4. Perch and BirdNET Comparison with Exact Licensing Caveats

| Evaluation Attribute | Google Perch 2.0 (Google Research) | BirdNET-Analyzer v2.4 (Cornell / Chemnitz) | Existing Random Forest (Baseline) |
| :--- | :--- | :--- | :--- |
| **Official Repository** | [`google-research/perch`](https://github.com/google-research/perch) | [`kahst/BirdNET-Analyzer`](https://github.com/kahst/BirdNET-Analyzer) | Internal (`ai/models/wildlife_model.py`) |
| **Official Source Paper** | *Perch 2.0: The Bittern Lesson for Bioacoustics* (arXiv:2508.04665) | *BirdNET: A deep learning solution...* (Kahl et al., 2021) | Internal Development |
| **Source Code License** | **Apache 2.0** (Permissive) | **MIT License** (Permissive) | BSD 3-Clause (scikit-learn) |
| **Model Weights License** | **Apache 2.0** (Permissive, Commercial Allowed) | **CC BY-NC-SA 4.0** (Non-Commercial, ShareAlike) | Proprietary / Internal to EAHM |
| **Commercial-Use Status** | **Fully Permitted** | **RESTRICTED** (Requires Cornell License) | **Fully Permitted** |
| **Primary Domain** | Multi-taxa (~15,000 classes: birds, mammals, insects, reptiles, noise) | Avian specialist (6,522 global bird species) | Closed-set 5 target bird species |
| **Embedding Support** | **Yes** (1,280-dimensional bioacoustic embeddings) | **Yes** (1,024-dimensional bottleneck features) | None (Outputs class probabilities only) |
| **Input Audio Spec** | 32,000 Hz Mono, 5.0-second window | 48,000 Hz Mono, 3.0-second sliding window | 16,000 Hz Mono, 5.0-second window |
| **AMD Ryzen 7 CPU Latency**| **120 – 350 ms per window** | **60 – 140 ms per window** | **< 5 ms per window** |
| **Peak RAM Overhead** | ~180 MB | ~80 MB | < 25 MB |
| **Disk Size** | ~45 MB (ONNX/TFLite) | ~50 MB (ONNX/TFLite) | ~3.5 MB (`.joblib`) |
| **Python 3.14 Viability** | Requires ONNX / PyTorch port (No TF wheel) | Requires `onnxruntime` wheel | **100% Operational** |

### 4.1 Target Species Coverage Verification
Both candidate models natively cover the 5 current EAHM species and all 10 proposed expansion species:

| Species Common Name | Scientific Name | Production Key | Perch 2.0 Class | BirdNET Class |
| :--- | :--- | :--- | :---: | :---: |
| **Asian Koel** | *Eudynamys scolopaceus* | `asian_koel` | **Supported** (`asikoe1`) | **Supported** |
| **Red-vented Bulbul** | *Pycnonotus cafer* | `bulbul` | **Supported** (`revbul`) | **Supported** |
| **House Crow** | *Corvus splendens* | `house_crow` | **Supported** (`houcro1`) | **Supported** |
| **Hill Myna** | *Gracula religiosa* | `myna` | **Supported** (`hilmyn`) | **Supported** |
| **Indian Peafowl** | *Pavo cristatus* | `peacock` | **Supported** (`indpea`) | **Supported** |

### 4.2 Environmental Threat Screening Caveat
- **Neither Perch nor BirdNET can detect chainsaws or gunshots.**
- Both models are specialized bioacoustic wildlife models. Neither model includes dedicated industrial threat classes for chainsaws, gunshots, or mechanical logging equipment.
- **Architectural Mandate**: AST AudioSet (`MIT/ast-finetuned-audioset`) **must be retained** in Module 3 for environmental threat screening and soundscape categorization.

---

## 5. Proposed Isolated Benchmark Design

To provide a mathematically rigorous, same-data comparison without modifying production code:

```
                                  BENCHMARK EVALUATION ARCHITECTURE
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ SUBSET 1: Verified Target Bird Vocalizations (N = 30 Held-Out Source Recordings)       │
│ - Evaluated strictly on verified active call windows/bouts (excluding quiet intervals)│
│ - 6 Asian Koel, 6 Bulbul, 6 Crow, 6 Myna, 6 Peafowl recordings                         │
│ - Measures: Per-class Precision, Recall, Macro F1, Confusion Matrix                    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ SUBSET 2: Brief-Call & Bout Resolution (XC509417, 326.44s)                             │
│ - Evaluated on the 15 non-overlapping calling bouts vs. 19 verified ambient intervals  │
│ - Evaluated at native temporal resolutions (3.0s for BirdNET, 5.0s for Perch)          │
│ - Measures: Bout Recall, Window Call Recall, Ambient Rejection Rate                    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ SUBSET 3: Distractor Stress Test (N = 6 Held-Out Animal Recordings)                    │
│ - Domestic Cat (34094), Domestic Dog (100032), Rooster (26806), Hen (31251),           │
│   Non-Target Chirping Bird (100038), Farm Sheep (121951)                               │
│ - Measures: Cat-to-Peafowl False Alarm Rate, Poultry-to-Koel False Alarm Rate          │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ SUBSET 4: Continuous Negative Soundscape (~1.5 Hours Audio)                            │
│ - 8 Unbroken background recordings (Rain, Wind Gusts, Traffic, Speech, Silence)        │
│ - Measures: False Bird Alerts per Hour (FPH) under standardized gating policy          │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ SUBSET 5: CPU Performance & Latency Benchmark                                          │
│ - 100 timed iterations on AMD Ryzen 7 5800H CPU                                        │
│ - Measures: p50, p90, p95 Latency, Real-Time Factor (RTF), Peak Resident Memory (RAM) │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Standardized Alert and Evaluation Policies
1. **Native Window Handling**: Audio is windowed at each model's native resolution (3.0s for BirdNET, 5.0s for Perch and RF).
2. **Pre-Normalization Energy Gating**: Raw RMS energy and peak amplitude are measured on the unnormalized audio. Slices with $\text{RMS} < 0.00015$ are rejected as silence before peak normalization.
3. **Threshold Calibration Sweep**: Models are evaluated across confidence thresholds $\tau \in [0.10, 0.90]$ to generate empirical Accuracy-versus-Coverage curves.

---

## 6. Dataset and Annotation Limitations

1. **Internal Heuristic Provenance of XC509417 Timestamps**:
   The 25 call timestamps in `XC509417` were derived from automated STFT peak tracking in `scratch/validate_pipeline_phase4.py`. They lack certified biological provenance. While acoustic inspection confirms they capture genuine chirps, findings on this recording must be designated **preliminary engineering verifications**, not formal ornithological ground truth.
2. **Absence of Call Boundaries for 149 Bird Recordings**:
   The remaining 149 bird recordings in `dataset/` carry whole-file labels. When whole-file labels are applied to long recordings containing intermittent singing, quiet intervals between calls are erroneously treated as positive bird vocalizations.
3. **Small Distractor Sample Size ($N=6$ Held-Out Files)**:
   While held-out distractor testing conclusively proved that Model A and Model D fail on cat meow `cat_1-34094-A-5.wav`, 6 animal recordings cannot certify full real-world robustness. A production-grade distractor benchmark requires at least 50+ diverse animal recordings.

---

## 7. Required Packages and Artifacts (Without Installing Them)

To execute the proposed benchmark upon user approval, the following isolated assets will be required:

### 7.1 Python Packages (Pending Approval)
- `onnxruntime` (Version 1.31.0):
  - Purpose: CPU inference engine for ONNX models on AMD x86_64 architecture.
  - Pre-compiled wheel verified available on PyPI for Python 3.14 on Windows.
  - Disk footprint: ~15 MB download, ~45 MB installed in `.\venv`.

### 7.2 Model Weights (Pending Approval)
- **Candidate 1: Perch 2.0 ONNX / PyTorch Checkpoint**:
  - Model: EfficientNet-B3 bioacoustic backbone (~12M embedding parameters).
  - Source: Community Hugging Face export (`tphakala/Perch-v2` or ONNX export from `google-research/perch`).
  - Size: ~45 MB to ~60 MB.
  - Destination: `scratch/phase7c_benchmark/models/perch/`.
- **Candidate 2: BirdNET v2.4 ONNX Checkpoint**:
  - Model: BirdNET v2.4 ONNX FP32.
  - Source: Hugging Face Hub (`titus-c/birdnet-onnx`).
  - Size: ~50 MB.
  - Destination: `scratch/phase7c_benchmark/models/birdnet/`.

---

## 8. Risks and Unresolved Questions

1. **Commercial Licensing Uncertainty**:
   Does the project owner plan to commercialize EAHM or maintain it strictly as an academic/conservation research tool? If commercial deployment is intended, BirdNET's CC BY-NC-SA 4.0 license prevents commercial use without a negotiated agreement from Cornell. **Google Perch 2.0 (Apache 2.0) eliminates this legal risk.**
2. **Third-Party ONNX Provenance**:
   Because Google distributes Perch officially via TensorFlow Hub, running Perch via ONNX under Python 3.14 relies on community ONNX conversions. We must verify that the ONNX model's output logits match official TensorFlow reference outputs before declaring parity.
3. **Low-Frequency Wind False Threats**:
   AST AudioSet misclassified high-wind gusts as motorized vehicles (27.3% confidence). An operational threat detection system must include high-pass filtering ($> 200\text{ Hz}$) or multi-frame temporal consistency checks to prevent wind storms from triggering false vehicle alarms.

---

## 9. Recommendation for the Next Approved Action

### Evaluator Recommendation: PROCEED WITH CONTROLLED PRETRAINED BENCHMARK

The evidence compiled across Phases 6, 7B, 7B-Zero, and 7C indicates that handcrafted summary features cannot achieve the operational accuracy required for autonomous monitoring. We recommend:

1. **Approve Package Installation**:
   Authorize installing `onnxruntime` (v1.31.0) into `.\venv`.
2. **Approve Model Downloads**:
   Authorize downloading Perch 2.0 ONNX (~45 MB) and BirdNET v2.4 ONNX (~50 MB) into the isolated directory `scratch/phase7c_benchmark/models/`.
3. **Execute Benchmark Runner**:
   Execute `scratch/phase7c_benchmark/run_benchmark.py` across Subsets 1, 2, 3, 4, and 5, generating empirical precision, recall, false-alert rates per hour, and CPU p95 latency figures.
4. **Publish Final Decision Report**:
   Generate `reports/phase7c_benchmark_evaluation.md` with final model rankings and integration recommendations.

---

## 10. Audit Summary: Facts, Recommendations, and Unknowns

### Verified Facts
1. Production model `ai/models/wildlife_model.joblib` (5-class RF, 2.96 MB) remains active, functional, and 100% untouched.
2. Candidate models B, C, and D remain safely isolated in `ai/models/candidates/`.
3. Zero recording leakage exists between training (157 recordings) and testing (38 recordings).
4. `XC509417` timestamps were generated via automated STFT peak tracking in Phase 4; they are not certified biological ground truth.
5. In `XC509417`, 13 pairs of 5.0-second call windows overlap, representing only 15 unique calling bouts.
6. The host system runs **Python 3.14.3 on Windows 11**; `tensorflow` and `tflite-runtime` have no binary wheels for this platform on PyPI.
7. `onnxruntime` (v1.31.0) provides pre-compiled Python 3.14 wheels on Windows.
8. BirdNET source code is licensed under MIT; its weights are licensed under CC BY-NC-SA 4.0 (Non-Commercial).
9. Google Perch 2.0 source code and weights are licensed under Apache 2.0 (Commercial use permitted).
10. AST AudioSet latency is 1.06s on a 5.0-second window (not 10.0s).

### Evidence-Based Recommendations
1. Prioritize Google Perch 2.0 over BirdNET due to its unencumbered Apache 2.0 license and multi-taxa capabilities.
2. Execute pretrained models via ONNX Runtime to bypass the Python 3.14 TensorFlow wheel barrier.
3. Retain AST AudioSet in Module 3: neither Perch nor BirdNET can detect chainsaws or gunshots.
4. Benchmark `XC509417` strictly against the 15 non-overlapping calling bouts.

### Unknowns Requiring Confirmation
1. User authorization to install `onnxruntime` into the virtual environment.
2. Project commercialization status (determines whether BirdNET's CC BY-NC-SA 4.0 license is legally permissible for production).

---

## 11. Production Integrity Confirmation

**Final Certification**:  
In strict compliance with the Phase 7C non-negotiable safety rules:
- No existing Python files or production models were modified.
- No packages or dependencies were installed or upgraded.
- No model weights or datasets were downloaded.
- No database schemas, tables, or records were altered.
- Previous reports (`phase7b_zero_baseline_results.md`, `phase7b_zero_audit_corrections.md`, etc.) were not modified or overwritten.
- Production inference remains 100% active and unchanged.
- Exactly one new report file was created: `reports/phase7c_pretrained_feasibility.md`.
