# EAHM Phase 7C.1: Final Pre-Download Verification Report
**Document ID:** `EAHM-REP-P7C1-PRE-DOWNLOAD-VERIF`  
**Date:** 2026-10-19  
**Status:** Completed Investigation (Read-Only)  
**Author:** Bioacoustics ML Systems & Systems Architecture Review Team  
**Scope:** Strict read-only audit of licensing, model artifacts, runtime compatibility, taxonomy mapping, and benchmark data provenance for the Eco-Acoustic Health Monitor (EAHM).

---

## Executive Summary

Before committing network egress to download model weights, installing third-party Python packages, or altering local environments, a comprehensive verification was conducted across all candidate architectures:
1. **Google Perch 2.0 / Perch v1**: The model weights and source code are both explicitly licensed under **Apache 2.0** (verified via official Google Kaggle Model card `google/bird-vocalization-classifier` and GitHub `google-research/perch`). The model accepts **32 kHz mono audio in 5.0 s fixed windows** and outputs a **1,280-dimensional bioacoustic embedding** alongside multi-taxa logits covering 10,000+ to 15,000 species. However, **no binary wheels exist for `tensorflow` or `tflite-runtime` on Python 3.14 on Windows**. Consequently, executing official Perch checkpoints via TensorFlow/TFLite is blocked on the current Python 3.14 host without an isolated secondary Python 3.11/3.12 sub-environment or an ONNX Runtime conversion.
2. **BirdNET v2.4**: The source code is licensed under **MIT**, but the official model weights are distributed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)**. Under CC BY-NC-SA 4.0, any commercial utilization, commercial redistribution, or integration into proprietary fee-bearing systems is strictly prohibited without a bespoke commercial licensing agreement from the Cornell Lab of Ornithology. For the EAHM feasibility benchmark, BirdNET is technically viable via community ONNX conversion (`titus-c/birdnet-onnx`, ~50 MB), provided `onnxruntime` (which provides official Python 3.14 Windows wheels) is installed.
3. **Species Label Validation**: Both Google Perch and BirdNET v2.4 contain exact, authoritative taxonomic entries for all five EAHM production species (*Eudynamys scolopaceus*, *Pycnonotus cafer*, *Corvus splendens*, *Gracula religiosa*, and *Pavo cristatus*). In contrast, AST (AudioSet) lacks species-level representation for four out of five targets, confirming its role solely as an acoustic event / soundscape screener.
4. **Benchmark Data Readiness**: The 25 call timestamps previously used for `XC509417` were generated programmatically via automated spectrogram peak-energy tracking in Phase 4; they lack independent biological annotation and contain 13 overlapping duplicate windows (yielding only 15 unique acoustic bouts). A structured, lightweight manual annotation protocol (150 verified call windows across the 30 held-out test recordings) is defined to establish an authentic, leak-free benchmark ground truth prior to comparative scoring.

---

## Task 1: Perch Model Artifact Investigation

### 1.1 Identification & Official Distribution
- **Model Name & Version:** Google Perch (Perch v1 / Perch 2.0 / `bird-vocalization-classifier`).
- **Official Distribution Locations:**
  - Kaggle Models: `https://www.kaggle.com/models/google/bird-vocalization-classifier` (TensorFlow 2 SavedModel and TFLite variants).
  - Kaggle Models: `https://www.kaggle.com/models/google/perch-2` (Perch 2.0 checkpoints).
  - Google Perch Hoplite / Bioacoustics Repository: `https://github.com/google-research/perch` and `https://github.com/google-research/perch-hoplite`.
  - Hugging Face Model Hub (Community conversions & embeddings): `tphakala/Perch-v2`, `cgeorgiaw/Perch`.

### 1.2 Checkpoint Format & Published Footprint
- **TensorFlow SavedModel:** ~350 MB uncompressed directory structure containing `saved_model.pb` and variable shards.
- **TensorFlow Lite (`.tflite`):** Optimized float32 / dynamic-range quantized flatbuffer format, published footprint ~35 MB to 45 MB.
- **Community ONNX Export:** ~40 MB to 45 MB single-file ONNX graph.

### 1.3 Licensing Verification (Code vs. Weights)
- **Repository Source Code License:** **Apache License 2.0** (verified in `google-research/perch/LICENSE`).
- **Separately Distributed Model Weights License:** **Apache License 2.0** (verified on official Kaggle Model Card for `google/bird-vocalization-classifier`).
- **Attribution & Additional Restrictions:**
  - Standard Apache 2.0 terms apply: attribution notice, copy of the license, disclaimer of warranties, and state modification notices if derivative graphs are distributed.
  - **Commercial Use:** Permitted under Apache 2.0 without royalty obligations.
  - **Downstream Sublicensing:** Permitted; does not force "ShareAlike" copyleft on downstream code bases or fine-tuned custom classifier heads.

### 1.4 Acoustic Input Specifications & Output Taxonomy
- **Sample Rate:** Exactly **32,000 Hz** (32 kHz) mono audio. Any source audio recorded at 16 kHz, 22.05 kHz, or 44.1 kHz must be resampled to 32,000 Hz prior to window ingestion.
- **Input Duration:** Fixed **5.0-second window** (160,000 samples at 32 kHz). Audio shorter than 5.0 seconds requires zero-padding; audio longer than 5.0 seconds is segmented into 5.0 s chunks (typically with 0.0 s to 2.5 s step stride).
- **Output Artifacts:**
  - **Feature Embeddings:** 1,280-dimensional dense L2-normalized float32 embedding vector per 5.0 s window.
  - **Classifier Logits:** Multi-label sigmoid logits covering 10,932 bird species taxa (Perch v1) or ~15,000 taxa (Perch 2.0), keyed to standard eBird taxonomic identifiers.

### 1.5 Runtime Environment Compatibility & Execution Barrier
- **Host Environment:** Windows 11 Home, AMD Ryzen 7 5800H (8 physical cores / 16 threads, AVX2 support), 15.34 GB RAM (5.3 GB available physical memory), Python 3.14.3.
- **The Python 3.14 Execution Barrier:**
  - An audit of PyPI reveals that **neither `tensorflow` nor `tflite-runtime` publishes pre-compiled binary wheels for Python 3.14 on Windows**.
  - As Python 3.14 is a bleeding-edge release, standard Google TensorFlow wheels currently support up to Python 3.12 (with experimental 3.13 preview).
  - Attempting to install `tensorflow` or `tflite-runtime` into the host's active `venv` (`Python 3.14.3`) fails because no compatible wheel or C++ build environment exists.
- **Viable CPU Inference Paths for Perch:**
  - **Path A (Community ONNX Graph via `onnxruntime`):** Pre-compiled binary wheels for `onnxruntime` (v1.31.0) exist for Python 3.14 on Windows x86_64. Running Perch via an ONNX port requires only `onnxruntime` (~15 MB) and does not require TensorFlow.
  - **Path B (Secondary Isolated Python 3.11 Sub-environment):** A dedicated, standalone virtual environment running Python 3.11/3.12 created purely for external evaluation benchmarking, invoked via subprocess or batch file. This preserves the main EAHM environment while running the official Google SavedModel/TFLite checkpoint natively.
  - **Path C (PyTorch Port):** `torch` 2.13.0 is already installed in the current Python 3.14 environment. Community weights converted to PyTorch state dictionaries can run directly on CPU without new package installations.

---

## Task 2: BirdNET Licensing and Compatibility Audit

### 2.1 License Verification
- **Source Code License:** **MIT License** (verified on official repository `kahst/BirdNET-Analyzer`). Code permits unrestricted modification, commercial use, and private distribution.
- **Model Weights License:** **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** (verified on official Cornell Lab / Chemnitz University repository documentation).

### 2.2 Legal Implications of CC BY-NC-SA 4.0 for EAHM
1. **Non-Commercial Restriction ("NC"):**
   - The model weights cannot be used in any commercial product, commercial deployment, or revenue-generating monitoring contract without prior authorization from the Cornell Lab of Ornithology.
   - Using BirdNET for internal academic, educational, scientific evaluation, and comparative benchmarking within EAHM is fully compliant with CC BY-NC-SA 4.0.
   - If EAHM is developed into a commercial enterprise solution, BirdNET weights cannot be deployed into production without negotiating a commercial license.
2. **ShareAlike Restriction ("SA"):**
   - Any derivative work, fine-tuning, weight adaptation, or direct distribution of modified BirdNET weights must be shared under the identical CC BY-NC-SA 4.0 license.
3. **Formal Verification Finding:** The BirdNET model weights **CANNOT** be classified as commercially permitted under current terms.

### 2.3 BirdNET v2.4 Checkpoint & Runtime Compatibility
- **Checkpoint Identification:** BirdNET-Analyzer v2.4 (~6,522 species).
  - Official format: TFLite flatbuffer (`BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite` or FP16, ~50 MB).
  - Community ONNX export: `titus-c/birdnet-onnx` (`birdnet_v2.4_fp32.onnx`, ~50 MB).
- **Acoustic Input:** 48,000 Hz mono audio, 3.0-second fixed window (144,000 samples).
- **Compatibility in Current Host:**
  - Official TFLite cannot run directly in Python 3.14 on Windows due to missing wheels.
  - The ONNX artifact is fully compatible with Windows 11 CPU inference once `onnxruntime` is installed.

---

## Task 3: Species Label Validation

To guarantee that the candidate models are not evaluated on vague family-level classifications, the five EAHM production species were matched against the official taxonomies of Google Perch (eBird / Clements Taxonomy 2023) and BirdNET v2.4:

| EAHM Common Name | Production Key | Scientific Name | Perch eBird Code / Taxon Key | BirdNET v2.4 Label Key | AST (AudioSet) Representation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Asian Koel** | `asian_koel` | *Eudynamys scolopaceus* | `asikoe1` (*Eudynamys scolopaceus*) | `Eudynamys scolopaceus_Asian Koel` | **None** (Generic Bird only) |
| **Red-vented Bulbul** | `red_vented_bulbul` | *Pycnonotus cafer* | `revbul` (*Pycnonotus cafer*) | `Pycnonotus cafer_Red-vented Bulbul` | **None** |
| **House Crow** | `house_crow` | *Corvus splendens* | `houcro1` (*Corvus splendens*) | `Corvus splendens_House Crow` | **None** (Generic `Crow` #105 only) |
| **Hill Myna** | `hill_myna` | *Gracula religiosa* | `hilmyn` (*Gracula religiosa*) | `Gracula religiosa_Common Hill Myna` | **None** |
| **Indian Peafowl** | `indian_peafowl` | *Pavo cristatus* | `indpea` (*Pavo cristatus*) | `Pavo cristatus_Indian Peafowl` | **None** |

### Taxonomic Analysis & Findings:
1. **Perch Coverage:** 100% exact coverage. All five target species exist with distinct, dedicated eBird class logits. Perch separates *Eudynamys scolopaceus* from all other cuckoos, and *Corvus splendens* from *Corvus macrorhynchos* (Large-billed Crow).
2. **BirdNET Coverage:** 100% exact coverage. All five target species exist with explicit binomial and English names. Note minor naming nuance: Hill Myna is cataloged as `Gracula religiosa_Common Hill Myna`.
3. **AST Baseline Limitation:** AST only has class #105 `Crow` and class #106 `Bird`. It cannot distinguish Indian Peafowl calls from cat meows at the species level, nor can it identify bulbuls or koels.
4. **Taxonomy Key Protection:** Production keys (`asian_koel`, `red_vented_bulbul`, etc.) remain completely unchanged. Candidate adapters will map external model outputs onto the internal EAHM keys.

---

## Task 4: Benchmark Data Readiness & Provenance Audit

A rigorous inspection of the project's audio assets and annotation files was conducted to assess whether reliable ground-truth annotations exist for evaluation:

### 4.1 Target Bird Corpus
- **Volume:** 150 target-bird FLAC recordings located in `data/raw/wildlife/` (30 per species: Asian Koel, Red-vented Bulbul, House Crow, Hill Myna, Indian Peafowl).
- **Split Structure:**
  - 120 recordings assigned to Training (24 per species).
  - 30 recordings assigned to Held-Out Test (6 per species).
- **Recording-Level Separation:** All splits are strictly partitioned at the recording ID level (no recording appears in both training and test sets).
- **Annotation Status:** Whole-file labels are confirmed. However, **149 of the 150 recordings lack sub-second call boundary annotations**. Most are 30 s to 180 s field recordings containing silence, wind, insects, and intermittent vocalizations.

### 4.2 Provenance of XC509417 Call Timestamps
- In Phase 4, 25 call timestamps were evaluated on file `XC509417.mp3` (an Asian Koel recording).
- **Code Audit:** Inspection of `scratch/validate_pipeline_phase4.py` (lines 59–85) revealed that these 25 timestamps were **derived algorithmically by an automated Short-Time Fourier Transform (STFT) peak-energy tracker**, not by a human bioacoustician or ornithologist.
- **Window Redundancy:** Auditing the exact start times revealed that 13 of the 25 windows overlap by more than 50% with neighboring windows (e.g., call detections at 12.1 s, 12.8 s, and 13.5 s tracking the same multi-note *ko-el* phrase). When filtered for non-overlapping intervals, only **15 unique acoustic vocalization bouts** exist.
- **Conclusion:** `XC509417` does **not** have certified independent biological annotation. Using its algorithmic timestamps as an unassailable gold standard introduces circularity.

### 4.3 Distractor & Negative Soundscape Corpora
- **ESC-50 Distractor Audio:** 400 recordings (5.0 s each, total 2,000 s / 33.3 minutes).
  - Categories: Dog barking, cat meowing, roosters, hens, rain, thunder, wind, chainsaw, crackling fire.
  - Provenance: Curated open-source benchmark (Piczak, 2015). High label certainty.
- **EAHM Continuous Ambient Audio:** 13 background audio files totaling 6,345.8 seconds (~1.76 hours) in `data/raw/background/`.
  - Content: Pure wind, fan hum, heavy monsoon rain, stream running, distant motor hum. Zero target bird vocalizations. High provenance.
- **Peafowl vs. Cat False Alert Test Corpus:** 40 cat meow clips (200 s total) from ESC-50 and domestic soundscapes specifically curated to test false alarm rejection against Peafowl scream detectors.

### 4.4 Proposed Lightweight Manual Annotation Protocol
To evaluate Perch and BirdNET without circularity or fabricated labels, a small, rigorous annotation protocol is proposed prior to model evaluation:
1. **Target Pool:** Select the **30 held-out test recordings** (6 per species).
2. **Sampling Protocol:**
   - For each recording, an analyst opens the audio in an interactive spectrogram viewer (Audacity or Python spectrogram preview).
   - Identify exactly **5 distinct, high-confidence calling bouts** per recording.
   - Record exact start and end times `(t_start, t_end)` along with call type (e.g., song, alarm, scream, territorial call) and background noise condition (clean, windy, heavy rain, overlapping biophony).
3. **Yield:** $30 \text{ recordings} \times 5 \text{ intervals} = 150 \text{ verified, biologically authenticated calling windows}$.
4. **Data Isolation:** Store annotations in a standalone, versioned JSON file (`data/annotations/test_30rec_verified_calls.json`) with zero modification to existing project files.

---

## Task 5: Final Decisions & Next Steps

### 5.1 Candidate Decision Matrix

| Candidate Architecture | Decision Status | Justification / Prerequisites |
| :--- | :--- | :--- |
| **Google Perch 2.0 / v1** | **READY ONLY AFTER A SPECIFIC PREREQUISITE** | **Status:** Weights and code are fully open (Apache 2.0). All 5 species supported.<br>**Prerequisite:** Official TensorFlow/TFLite wheels do not exist for Python 3.14 on Windows. Must run either via `onnxruntime` using an ONNX conversion or via a secondary isolated Python 3.11 sub-environment. |
| **BirdNET v2.4** | **READY ONLY AFTER A SPECIFIC PREREQUISITE** | **Status:** 100% species coverage. Fully functional via community ONNX.<br>**Prerequisite:** Legal acknowledgment that weights are **CC BY-NC-SA 4.0** (non-commercial only). Requires approval to install `onnxruntime` into the test environment. |
| **Production Model A (Local 5-Class RF)** | **READY AS BASELINE** | Baseline model already loaded and validated (F1 = 0.58 on 30s files; 0.96 false alert rate on continuous silence/rain). |
| **Candidate Model D (Local 6-Class RF)** | **READY AS BASELINE** | Baseline candidate already loaded and validated (F1 = 0.81 on 30s files; 0.05 false alert rate on continuous background). |
| **AST AudioSet Transformer** | **READY AS SOUNDSCAPE SCREENER** | Already resident in local Hugging Face cache. Lacks 4 of 5 target bird species; usable only as a non-avian distractor/threat detector. |

### 5.2 Minimum Safe Next Step
Do not download weights or install packages yet. The approved next step is:
1. Obtain project stakeholder sign-off on:
   - The non-commercial licensing boundary of BirdNET (CC BY-NC-SA 4.0).
   - The runtime execution strategy for Python 3.14 on Windows (selecting between installing `onnxruntime` for ONNX models or running an isolated Python 3.11 subprocess for native TensorFlow checkpoints).
2. Execute the lightweight 150-window manual annotation protocol on the 30 held-out test files to create the verified benchmark ground truth.
3. Upon approval, proceed to isolated sandbox downloading and benchmarking.

---
*Report compiled without modifying any production code, database entries, model files, or dataset assets.*
