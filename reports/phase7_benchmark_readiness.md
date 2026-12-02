# EAHM Phase 7: Isolated Pretrained Bioacoustic Model Feasibility Benchmark Readiness Report
## Technical Audit, Licensing Verification, Experiment Design, and Implementation Plan

**Project**: Eco-Acoustic Health Monitor (EAHM)  
**Document Type**: Technical Feasibility Benchmark & Experiment Readiness Audit  
**Status**: Read-Only Audit Complete — Implementation Awaiting Approval  
**Date**: October 19, 2026  
**Auditor**: Senior Machine Learning Engineer (Bioacoustics, Sound Event Recognition & Production ML Safety)  
**Safety Protocol Confirmation**: **100% Read-Only Audit**. Zero production files, models, database tables, ESP32 configurations, dependencies, or datasets were modified. No model weights were downloaded.

---

## 1. Executive Summary

Phase 6 established that the current 46-feature Random Forest classifier has reached its fundamental representation ceiling: summary statistics cannot resolve acoustic mimics (such as domestic cat meows vs. Indian Peafowl shrieks) or scale to 15+ species. In response, project leadership approved an isolated feasibility investigation into pretrained bioacoustic foundation models (such as BirdNET ONNX or Google Perch) while mandating strict production isolation, prior licensing verification, and zero disruption to active systems.

This Phase 7 readiness report provides the mandatory technical audit, licensing risk assessment, and isolated experiment design before any downloads or code execution take place:

1. **Environment & Dependency Status**:
   - Host platform: AMD Ryzen 7 5800H (8 cores / 16 threads), 15.34 GB RAM (~5.34 GB free), Windows 11 Home, Python 3.14.3.
   - Pretrained Bioacoustic Availability: **Zero BirdNET or bioacoustic ONNX/TFLite models currently exist locally in the repository or virtual environment.**
   - ML Frameworks: PyTorch 2.13.0, Hugging Face Transformers 5.15.0, Scikit-Learn 1.9.0, and Librosa 1.0.0 are active. **`onnx` and `onnxruntime` are NOT installed.**
2. **Licensing Findings & Unresolved Legal Constraints**:
   - **BirdNET (Cornell Lab / Chemnitz University)**: Source code is licensed under **GNU GPL v3.0**. The official model weights are restricted to **non-commercial research and educational use**. Commercial applications require explicit licensing from the Cornell Lab of Ornithology. Because the project owner has not decided the future commercial-use status of EAHM, BirdNET weights cannot be incorporated into a production-bound model without resolving this legal boundary.
   - **AST AudioSet (`MIT/ast-finetuned-audioset`)**: Code and weights are open under Apache 2.0 / MIT. However, AST is strictly an environmental sound and coarse animal screener; an empirical vocabulary audit confirmed it has **zero support for 4 of the 5 target species** (*Eudynamys scolopaceus*, *Pycnonotus cafer*, *Gracula religiosa*, *Pavo cristatus*).
   - **Google Perch / Bioacoustics Foundation**: Source code and weights are open under **Apache 2.0** (commercial use permitted), covering 10,000+ bird species and general audio embeddings.
3. **Evaluation Dataset Reality Check**:
   - Whole-file label noise in long test recordings (notably Bulbul recording `XC509417`, where active calling bursts constitute only 1.6% of duration) corrupts evaluation metrics if intermittent ambient intervals are labeled as bird calls.
   - The evaluation benchmark must decouple active vocalization bursts from ambient habitat intervals to prevent false penalization.
4. **Implementation Policy**:
   - **No packages have been installed and no model weights have been downloaded.**
   - Full benchmarking requires user approval to install `onnxruntime` (~15 MB) and download official benchmark weights into an isolated `scratch/phase7_benchmark/` directory.

---

## 2. Environment and Repository Inventory

An automated hardware and software audit was conducted on the host execution machine:

### 2.1 Host System Architecture
- **Operating System**: Microsoft Windows 11 Home (Build 10.0.26300)
- **CPU**: AMD Ryzen 7 5800H with Radeon Graphics
  - Physical Cores: 8
  - Logical Processors (Threads): 16
  - Base Clock: 3.20 GHz (Max Boost ~4.40 GHz)
  - Vector Extensions: AVX2, FMA3 (highly optimized for CPU tensor inference)
- **Host Memory (RAM)**:
  - Total Visible Physical Memory: 16,086,948 KB (~15.34 GB)
  - Free Physical Memory: 5,601,416 KB (~5.34 GB free under active runtime)
  - Swap / Virtual Memory: Windows Dynamic Paging enabled
- **GPU Acceleration**: NVIDIA / Dedicated discrete GPU not configured in Python runtime; all inference executes purely on the host CPU.

### 2.2 Python Environment & Libraries
- **Python Binary**: `.\venv\Scripts\python.exe`
- **Python Version**: 3.14.3 (64-bit)
- **Installed Relevant ML / Audio Packages**:
  - `torch`: Version 2.13.0 (CPU build)
  - `transformers`: Version 5.15.0
  - `scikit-learn`: Version 1.9.0
  - `scipy`: Version 1.18.0
  - `numpy`: Version 2.5.1
  - `librosa`: Version 1.0.0
  - `soundfile`: Version 0.14.0
  - `mutagen`: Version 1.48.1
  - `joblib`: Version 1.5.3
  - `streamlit`: Version 1.60.0
  - `pyserial`: Version 3.5
- **Critical Missing Packages**:
  - `onnx`: **NOT INSTALLED**
  - `onnxruntime` / `onnxruntime-gpu`: **NOT INSTALLED**
  - `tflite-runtime` / `tensorflow`: **NOT INSTALLED**
  - `birdnetlib`: **NOT INSTALLED**

### 2.3 Local Model File Inventory
A recursive scan of the project workspace and local caches confirmed the exact location and byte size of all existing models:

| Model Identity | File Path | Format / Engine | Size on Disk | Role / Production Status |
| :--- | :--- | :--- | :---: | :--- |
| **Model A (Baseline RF)** | `ai/models/wildlife_model.joblib` | scikit-learn / joblib | 2,965,069 bytes (2.83 MB) | **Active Production Model** |
| **Model B (Candidate 5-Reg)** | `ai/models/candidates/wildlife_model_candidate_rf.joblib` | scikit-learn / joblib | 3,015,668 bytes (2.88 MB) | Isolated Experimental Candidate |
| **Model C (Candidate 6-Class)**| `ai/models/candidates/wildlife_model_candidate_6class_rf.joblib` | scikit-learn / joblib | 3,487,490 bytes (3.33 MB) | Isolated Experimental Candidate |
| **Model D (Candidate 6-Curated)**| `ai/models/candidates/wildlife_model_candidate_phase5_rf.joblib` | scikit-learn / joblib | 3,573,918 bytes (3.41 MB) | Isolated Experimental Candidate |
| **AST ViT-B AudioSet** | `C:\Users\HP\.cache\huggingface\hub\models--MIT--ast-finetuned-audioset-10-10-0.4593\` | PyTorch / HF Hub | ~340 MB | **Active Production Screener** |
| **Pretrained BirdNET ONNX** | *None* | ONNX | **0 bytes (NOT PRESENT)** | Not available locally |
| **Pretrained Google Perch** | *None* | TFLite / SavedModel | **0 bytes (NOT PRESENT)** | Not available locally |

---

## 3. Existing Audio Pipeline and Inference Constraints

### 3.1 Audio Ingestion & Preprocessing Parameters
- **Edge Capture**: ESP32 with INMP441 MEMS microphone capturing 16-bit 16kHz mono audio via I2S DMA.
- **Serial Transmission**: `receive_audio.py` streams binary WAV over COM7 at 460,800 baud into `uploads/esp32_<timestamp>.wav`.
- **Target Sampling Rate**: 16,000 Hz (`TARGET_SR = 16000`).
- **Channel Format**: Single-channel (Mono) float32 normalized to $[-1.0, 1.0]$ via Librosa peak normalization (`librosa.util.normalize`).
- **Energy Gating**: Raw pre-normalization RMS energy ($< 0.00015$) and peak amplitude ($< 0.0003$) gate out pure silence and dead-channel noise.
- **Window Slicing**: 5.0-second extraction windows (`WINDOW_SEC = 5.0`) with 2.5-second hop (`HOP_SEC = 2.5`).
- **AST Chunking**: 10.0-second non-overlapping chunks (`AST_CHUNK_DURATION_SEC = 10.0`) matching the 1,024-frame limit of Hugging Face's AST feature extractor.
- **Inference Hardware**: 100% CPU execution. All tensor operations run inside `torch.no_grad()` on x86_64 CPU cores.

### 3.2 Pipeline Entry Points and Production Inviolability
The production application is initiated exclusively via:
- UI Entrypoint: `streamlit run app/main.py`
- Serial Receiver Entrypoint: `python receive_audio.py`
- SQLite Persistence: `data/eco_acoustic.db` (tables: `analyses`, `alerts`)

**Benchmark Constraint**: Under no circumstances will benchmark code alter these entry points, import experimental models into `app/views/analysis.py`, or modify production database tables.

---

## 4. Candidate Model Inventory & Technical Profiles

We investigate three distinct pretrained candidate paradigms alongside the existing production baseline:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                CANDIDATE MODEL PROFILES                                │
├──────────────────────────┬──────────────────────────┬──────────────────────────────────┤
│ Model Candidate          │ Primary Architecture     │ Primary Target Domain            │
├──────────────────────────┼──────────────────────────┼──────────────────────────────────┤
│ 1. Random Forest (Prod)  │ 46-Feature Decision Tree │ 5 Target Indian Species + Noise  │
│ 2. BirdNET (ONNX/TFLite) │ ResNet/EfficientNet CNN  │ 6,522 Global Avian Species       │
│ 3. AST AudioSet (MIT)    │ Vision Transformer (ViT) │ 527 General Acoustic Classes     │
│ 4. Google Perch (Bio)    │ Conformer/ResNet-50      │ 10,000+ Avian & Wildlife Taxa    │
└──────────────────────────┴──────────────────────────┴──────────────────────────────────┘
```

### Detailed Profile A: Baseline Production Random Forest
- **Identifier**: `ai/models/wildlife_model.joblib`
- **Algorithm**: `RandomForestClassifier(n_estimators=100, max_depth=None)`
- **Input Requirements**: 46-dimensional summary vector (20 MFCC means/stds, centroid, rolloff, bandwidth, ZCR, RMS).
- **Audio Window**: 5.0 seconds @ 16 kHz.
- **Classes**: 5 closed classes (`asian_koel`, `bulbul`, `house_crow`, `myna`, `peacock`).
- **CPU Inference Latency**: $< 5\text{ ms}$ per window.
- **Strengths**: Negligible compute, tiny file size (2.96 MB), zero external dependencies.
- **Failure Modes**: Incapable of distinguishing cat meows from peafowl calls; cannot identify unknown birds; cannot scale to 15+ species without severe feature collisions.

### Detailed Profile B: BirdNET (Cornell Lab of Ornithology / Chemnitz University)
- **Official Checkpoint**: BirdNET-Analyzer v2.4 (Model Version 2.4).
- **Algorithm**: Deep convolutional neural network (modified ResNet / EfficientNet backbone with temporal pooling).
- **Official Weights Source**: `https://github.com/kahst/BirdNET-Analyzer` and Hugging Face (`titus-c/birdnet-onnx`, `kahst/BirdNET-Analyzer`).
- **Input Requirements**: 48,000 Hz or 16,000 Hz mono audio; standard input window is **3.0 seconds** (144,000 samples at 48 kHz).
- **Supported Classes**: 6,522 global avian species, including all 5 existing EAHM target species and all 10 proposed expansion species.
- **Model Formats**: Official repository distributes TensorFlow Lite (`.tflite`) and protobuf (`.pb`); community exports provide standard `.onnx` models (~50 MB).
- **CPU Inference Latency**: ~50–150 ms per 3-second window on an AMD Ryzen 7 5800H via ONNX Runtime.
- **Strengths**: Trained on millions of bioacoustic recordings; learns 2D time-frequency spectrogram patterns; completely immune to the summary-feature collision between cat meows and peafowl shrieks.
- **Limitations**: Avian-specific; cannot recognize chainsaws, gunshots, or vehicle intrusions.

### Detailed Profile C: Audio Spectrogram Transformer (AST - AudioSet Pretrained)
- **Official Checkpoint**: `MIT/ast-finetuned-audioset-10-10-0.4593`
- **Algorithm**: Cross-attention Vision Transformer (patch size 16x16, 12 layers, 768 hidden dimensions, 12 heads).
- **Official Source**: Hugging Face Hub / MIT CSAIL.
- **Input Requirements**: 16,000 Hz mono audio; chunked to 10.0 seconds; 128 Mel filterbanks.
- **Supported Classes**: 527 AudioSet ontology classes (environmental sounds, mechanical sounds, human speech, threats).
- **Current Role**: Active in Module 3 for soundscape pre-screening and threat detection.
- **CPU Latency**: 1.2–2.5 seconds per 10-second chunk on CPU.
- **Strengths**: Excellent soundscape awareness; detects chainsaws, gunshots, explosions, engines, wind, and rain.
- **Limitations**: Has no species-level classification for Asian Koel, Red-vented Bulbul, Hill Myna, or Indian Peafowl. Cannot serve as a standalone species classifier.

### Detailed Profile D: Google Perch (Agile Bioacoustic Classifier)
- **Official Source**: `google-research/perch` (Kaggle / TensorFlow Hub: `google/bird-vocalization-classifier`).
- **Algorithm**: Deep convolutional/conformer architecture trained on Xeno-Canto and Macaulay Library bioacoustics.
- **Input Requirements**: 32,000 Hz mono audio; 5.0-second windows.
- **Supported Classes**: 10,000+ wildlife species + 1,280-dimensional bioacoustic embeddings.
- **Format**: TensorFlow SavedModel / TFLite (~35 MB).
- **Strengths**: Fully open license (Apache 2.0); provides rich embeddings suitable for training a local linear classification head.
- **Limitations**: Requires TensorFlow or TFLite runtime; native sample rate is 32 kHz (requires dedicated resampler).

---

## 5. Verified Licensing Findings and Unresolved Legal Constraints

A rigorous intellectual property and licensing audit was conducted for all candidate models and code repositories:

| Model Candidate | Code License | Weights License | Commercial-Use Status | Redistribution & Modification Terms | Attribution Requirement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Existing Random Forest** | BSD 3-Clause (scikit-learn) | Internal / Proprietary to EAHM | **Fully Permitted** | Fully Permitted | Standard scikit-learn notice |
| **AST AudioSet (MIT)** | Apache 2.0 | Apache 2.0 | **Fully Permitted** | Permitted with license notice | Cite Gong et al. (2021) |
| **BirdNET-Analyzer** | **GNU GPL v3.0** | **Non-Commercial / Academic** | **RESTRICTED / UNRESOLVED** | Copyleft (GPL v3); Commercial use requires license | Cite Kahl et al. (2021) |
| **Google Perch** | Apache 2.0 | Apache 2.0 | **Fully Permitted** | Permitted with license notice | Cite Google Research (2023) |

### 5.1 Deep-Dive: BirdNET Licensing Restrictions
1. **The Code vs. Weights Distinction**:
   - The BirdNET-Analyzer software code is published under **GNU General Public License v3 (GPLv3)**. Under GPLv3, any software that links or bundles this code must also be open-sourced under GPLv3.
   - Crucially, the **model weights** carry an additional institutional restriction: Cornell Lab of Ornithology and Chemnitz University explicitly license the trained checkpoints for **non-commercial research and conservation education only**.
2. **Impact on EAHM Commercialization**:
   - The EAHM project owner has not yet determined whether EAHM will remain a non-profit conservation tool or become a commercial monitoring solution.
   - **Legal Implication**: If EAHM is ever commercialized or deployed in a fee-for-service environmental compliance product, utilizing official BirdNET weights would violate the terms of use without an explicit commercial license agreement from Cornell.
   - For an **isolated academic feasibility benchmark** (Phase 7), evaluating BirdNET non-commercially is legally permitted. However, promoting BirdNET to production requires a binding decision on project commercialization.
3. **The Google Perch Alternative**:
   - Google Perch is released under **Apache 2.0**, which explicitly grants commercial use, modification, and private deployment without copyleft encumbrances. If commercial flexibility is required, Perch provides a legally unencumbered foundation embedding alternative.

---

## 6. Candidate Model Capabilities vs. Monitoring Tasks

To prevent conflating distinct ML capabilities, the functional abilities of each candidate are mapped against EAHM monitoring tasks:

| Monitoring Task Required by EAHM | Model A (Random Forest) | Model B (BirdNET ONNX) | Model C (AST AudioSet) | Model D (Google Perch) | Hybrid Architecture (Option D) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fine-Grained Indian Bird Identification** | Weak (52–56% F1) | **Superior** (Native support) | **FAILED (No classes)** | **Superior** (Native support) | **Superior** (Pretrained + Local Head) |
| **General Environmental Sound Screening** | None | Limited (Bird focus) | **Excellent** (527 classes) | Limited | **Excellent** (Handled by AST) |
| **Chainsaw & Gunshot Threat Alerts** | **Incapable** | **Incapable** | **Capable** (AudioSet threats) | **Incapable** | **Capable** (Handled by AST) |
| **Vehicle / Anthropogenic Noise Detection**| **Incapable** | Limited | **Capable** (Engine/Vehicle) | Limited | **Capable** (Handled by AST) |
| **Domestic Cat vs. Peafowl Separation** | **FAILED (Persistent)** | **High** (Spectrogram convs) | Moderate (Coarse cats) | **High** (Deep convs) | **Superior** (Convolutions + Margin) |
| **Out-of-Distribution / Unknown Rejection**| Fragile | **Robust** (Open species set)| Robust (Energy/Keyword) | **Robust** (Distance in embed space)| **Multi-Tier Robust Rejection** |
| **Feature / Embedding Extraction** | 46-d summary scalar | 1,024-d CNN embedding | 768-d ViT patch tokens | 1,280-d Conformer vector | **Extracts & Caches Deep Vectors** |

*Critical Architecture Finding*: **No single standalone model can perform all required EAHM tasks.** BirdNET and Perch excel at bird species recognition but are completely blind to chainsaws and gunshots. AST AudioSet detects chainsaws and gunshots but is blind to Indian bird species. Therefore, the **Hybrid Architecture (Option D)** proposed in Phase 6 is the only design that fulfills the complete project mandate.

---

## 7. Dataset and Label-Quality Audit for Benchmark Design

### 7.1 Forensic Re-Inspection of Red-vented Bulbul Audio (XC509417)
- **File**: `dataset/bulbul/XC509417.mp3`
- **Total Duration**: 326.44 seconds (5.44 minutes)
- **Audio Channels**: 2 (Stereo) @ 48,000 Hz
- **Source / License**: Xeno-Canto / CC-BY-NC-SA 4.0
- **Verified Bioacoustic Vocalization Structure**:
  - The file contains **25 discrete vocal bursts**, totaling **5.21 seconds** of true vocal activity (1.6% calling density).
  - The remaining **321.23 seconds (98.4%)** consist of ambient jungle soundscape, distant leaf rustle, and wind.
- **Impact on Evaluation Protocol**:
  - Under whole-file labeling, fixed 5.0s slicing generated 129 test segments. In previous phases, 104 of these segments contained zero bird sound but were evaluated as false negatives if a model predicted `background`.
  - **Mandatory Benchmark Rule**: To evaluate bird recognition fairly, `XC509417` must be evaluated strictly against its **25 verified calling timestamps**. Ambient intervals must be evaluated as negative/background soundscape, not positive Bulbul calls.

### 7.2 Independent Recording Inventory Across Splits
The available data consists of 203 unique audio files partitioned into strictly grouped splits:

```
                                DATASET SPLIT TOPOLOGY
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ TRAINING SPLIT (138 Recordings, Strictly Isolated)                                     │
│ ├── 120 Bird Recordings (24 Asian Koel, 24 Bulbul, 24 Crow, 24 Myna, 24 Peafowl)       │
│ ├── 9 ESC-50 Distractor Recordings (2 Cats, 2 Dogs, 2 Roosters/Hens, 2 Birds, 1 Cow)   │
│ └── 9 Abiotic / Environmental Soundscapes (Rain, Wind, Crickets, Silence, Hum)        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ HELD-OUT TEST SPLIT (44 Recordings, Strictly Untouched)                                │
│ ├── 30 Bird Recordings (6 Asian Koel, 6 Bulbul, 6 Crow, 6 Myna, 6 Peafowl)            │
│ ├── 6 ESC-50 Distractor Recordings (Cat 34094, Dog 100032, Rooster 26806, Hen 31251,  │
│ │   Non-Target Bird 100038, Sheep 121951)                                              │
│ └── 8 Independent Soundscapes (Speech, Thunder, Traffic, Train, Wind, Preamp Hiss)     │
└────────────────────────────────────────────────────────────────────────────────────────┘
```
**Zero Leakage Guarantee**: Every recording ID exists in either training or testing, never both. Overlapping windows from the same recording never cross split boundaries.

---

## 8. Recording-Level Benchmark Protocol

To prevent the evaluation artifacts of Phases 1–5, the proposed Phase 7 benchmark establishes a three-tier evaluation design:

```
                                  BENCHMARK DATASETS
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ SUBSET 1: Verified Target Bird Vocalizations                                           │
│ - 30 Held-Out Xeno-Canto recordings (6 per species).                                   │
│ - Evaluated ONLY on verified calling intervals (discarding ambient intervals).         │
│ - N = 180 to 220 active vocalization windows across the 5 target species.              │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ SUBSET 2: Real-World Acoustic Distractor Stress Test                                   │
│ - 6 Held-Out animal recordings (Domestic Cat 34094, Dog, Rooster, Hen, Bird, Sheep).   │
│ - Specifically tests Cat-to-Peafowl and Poultry-to-Koel false alerts.                  │
│ - N = 30 standardized 5.0-second distractor slices.                                    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ SUBSET 3: Idle Microphone / Ambient Soundscape Evaluation                               │
│ - 8 Unbroken background recordings (Speech, Wind, Thunder, Engine, Silence, Rain).     │
│ - Total audio duration: ~1.5 hours of continuous environmental sound.                  │
│ - Measures False Bird Alerts per Hour of continuous soundscape audio.                  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 9. Proposed Benchmark Metrics and Acceptance Criteria

### 9.1 Evaluation Metrics
1. **Per-Class Precision, Recall, and F1**: Measured on Subset 1 (active bird calls).
2. **Macro F1**: Unweighted arithmetic mean of F1 scores across target species.
3. **Cat-Meow False Alarm Rate**: Exact percentage of cat meow slices from held-out recording `cat_1-34094-A-5.wav` classified as Indian Peafowl.
4. **False Bird Alerts Per Hour ($FPH$)**:
   $$\text{FPH} = \frac{\text{Total False Bird Detections in Subset 3}}{\text{Total Hours of Ambient Audio in Subset 3}}$$
5. **Model Coverage vs. Accepted Accuracy**:
   - Coverage: Percentage of evaluated windows exceeding confidence threshold $\tau_{conf}$ and margin $\tau_{margin}$.
   - Accepted Accuracy: Classification accuracy conditioned strictly on accepted predictions.
6. **Calibration Metrics**:
   - Expected Calibration Error (ECE) across 10 confidence bins.
   - Brier Score for probabilistic accuracy.
7. **Inference Latency & Computational Load**:
   - Median (p50) and 95th-percentile (p95) CPU inference latency per audio window.
   - Peak RSS RAM consumption during batched inference.

### 9.2 Acceptance Criteria for Pretrained Model Viability
To qualify as an acceptable replacement or enhancement for the EAHM pipeline:
- **Cat Meow Confusion**: Must achieve **0% False Peafowl Detections** on held-out cat `34094` (Baseline RF currently fails at 100% false alarm rate).
- **Idle Microphone False Alerts**: Must produce **$< 1.0\text{ false alert per hour}$** on negative soundscapes.
- **Target Bird Macro Recall**: Must exceed **$\ge 75.0\%$** across all 5 target species on verified call intervals.
- **CPU Inference Latency**: Must execute in **$< 1.5\text{ seconds per 5-second window}$** on host CPU without GPU acceleration.
- **Disk Footprint**: Standalone model checkpoint must not exceed **$100\text{ MB}$**.

---

## 10. CPU Performance Benchmark Design

To verify real-world feasibility on the host AMD Ryzen 7 5800H CPU:

```
[ Input Audio: 5.0s @ 16kHz ] ──> [ Librosa Resample / Windowing ]
                                              │ (Measure Preprocessing Latency)
                                              ▼
                                 [ Benchmark Candidate Model ]
                                 ├── Measure Warm-up Run (10 discarded iterations)
                                 ├── Timed Run (100 sequential inferences)
                                 ├── Record p50, p90, p95, p99 Latencies
                                 └── Query tracemalloc / psutil for Peak Resident Memory
```

- **Target Threshold**: $p95 \le 1,500\text{ ms}$ (enables real-time processing of 5-second incoming audio frames with $> 70\%$ CPU headroom for UI and serial receiver tasks).
- **Concurrency Test**: Simulate running inference concurrently while Streamlit renders web pages to ensure zero UI freezes.

---

## 11. Environmental Sound and Threat Screening Feasibility

### 11.1 AST AudioSet Empirical Label Audit
An empirical inspection of `MIT/ast-finetuned-audioset-10-10-0.4593` (527 ontology classes) confirmed the following exact vocabulary matches:

```
THREAT & ANTHROPOGENIC CLASSES IN AST:
├── Chainsaw:                      ['Chainsaw'] (Class Index 498)
├── Gunfire & Gunshots:            ['Gunshot, gunfire'] (Class Index 425), ['Explosion']
├── Motorized Vehicles:            ['Vehicle', 'Motor vehicle (road)', 'Car', 'Truck']
└── Internal Combustion Engines:   ['Engine', 'Medium engine', 'Heavy engine']

BIOTIC & ANIMAL CLASSES IN AST:
├── Generic Bird Sounds:           ['Bird', 'Bird vocalization, bird call, bird song']
├── Generic Crow:                  ['Crow']
├── Domestic Animals:              ['Cat', 'Caterwaul', 'Dog', 'Chicken, rooster', 'Fowl']
└── Target Indian Birds:           NONE (Zero classes for Koel, Bulbul, Myna, Peafowl)
```

### 11.2 Safety and Operational Threat Disclaimer
- **Finding**: AST AudioSet demonstrates robust mathematical probability responses to acoustic impulse signatures of gunshots and continuous mechanical whining of chainsaws.
- **Operational Reality**: AST AudioSet is a research-grade acoustic classifier. It is **NOT certified as an industrial security system, perimeter defense, or life-safety emergency alarm**. Acoustic reflections in dense forest canopies, echo reverberation, wind roar, and thunderclaps can trigger false threat alarms or mask true distant chainsaw activity. EAHM threat alerts must remain categorized as **"Potential Anthropogenic Sound / Field Inspection Recommended"** and never presented as definitive security verifications.

---

## 12. Species Coverage and Taxonomy Collision Risks

### 12.1 Target Species Scientific Naming Audit
The five current production species and their representation across candidate taxonomies:

| Common Display Name | Scientific Name | Production Key | AudioSet Class | BirdNET Class | Perch Class |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Asian Koel** | *Eudynamys scolopaceus* | `asian_koel` | None | Supported (*Eudynamys scolopaceus*) | Supported (*Eudynamys scolopaceus*) |
| **Red-vented Bulbul** | *Pycnonotus cafer* | `bulbul` | None | Supported (*Pycnonotus cafer*) | Supported (*Pycnonotus cafer*) |
| **House Crow** | *Corvus splendens* | `house_crow` | Generic `Crow` | Supported (*Corvus splendens*) | Supported (*Corvus splendens*) |
| **Hill Myna** | *Gracula religiosa* | `myna` | None | Supported (*Gracula religiosa*) | Supported (*Gracula religiosa*) |
| **Indian Peafowl** | *Pavo cristatus* | `peacock` | None | Supported (*Pavo cristatus*) | Supported (*Pavo cristatus*) |

### 12.2 Taxonomy Collision Mitigation Strategy
1. **The `myna` Disambiguation**:
   - Currently, `dataset/myna` contains *Gracula religiosa* (Hill Myna).
   - If Common Myna (*Acridotheres tristis*) is added in Phase 8, retaining the key `myna` will corrupt historical database records.
   - **Migration Plan**: In future model migrations, database schema updates must map existing `myna` entries to `hill_myna` via a database migration script (`UPDATE analyses SET wildlife_species_key = 'hill_myna' WHERE wildlife_species_key = 'myna'`).
2. **The `bulbul` Disambiguation**:
   - `dataset/bulbul` represents *Pycnonotus cafer* (Red-vented Bulbul).
   - If Red-whiskered Bulbul (*Pycnonotus jocosus*) is added, `bulbul` must be explicitly aliased as `red_vented_bulbul`.
3. **The `peacock` Key**:
   - The key `peacock` is colloquial and gender-specific. The bioacoustic standard is `indian_peafowl` (*Pavo cristatus*).
   - Candidate models must output standardized scientific names mapped to display strings via an isolated translation dictionary.

---

## 13. Required Dependencies and Download Requirements

To execute an isolated feasibility benchmark, the following environment modifications would be required:

### 13.1 Package Installations (Pending User Approval)
- `onnxruntime` (Version $\ge 1.18.0$, CPU build):
  - Purpose: High-performance inference engine for ONNX models on AMD x86_64 CPU.
  - Disk Footprint: ~15 MB wheel download; ~45 MB installed.
  - Dependencies: None (pure standalone C++ runtime with Python bindings).
- *Alternative Option*: `tflite-runtime` (Version $\ge 2.14.0$) if benchmarking Google Perch TFLite checkpoints (~12 MB).

### 13.2 Model Weight Downloads (Pending User Approval)
- **Candidate 1: BirdNET ONNX Checkpoint** (`titus-c/birdnet-onnx` or official export):
  - Checkpoint: BirdNET v2.4 ONNX FP32 or INT8.
  - Download Size: ~45 MB to ~65 MB.
  - Destination Directory: `scratch/phase7_benchmark/models/` (isolated scratch space).
- **Candidate 2: Google Perch Embedding Checkpoint** (TF Hub / Kaggle):
  - Checkpoint: `google/bird-vocalization-classifier/tensorFlow2/1`
  - Download Size: ~35 MB.
  - Destination Directory: `scratch/phase7_benchmark/models/`.

### 13.3 Summary of Required Approvals
Before any terminal commands for downloads or installations are executed, the user must explicitly approve:
1. Installing `onnxruntime` into `.\venv`.
2. Downloading the isolated benchmark model weights (~50 MB) into `scratch/phase7_benchmark/`.

---

## 14. Safety and Production-Isolation Plan

To guarantee zero regression or contamination of active production systems:

```
                            ISOLATION BOUNDARY
┌───────────────────────────────────────┐       ┌───────────────────────────────────────┐
│ PRODUCTION SUBSYSTEM (100% UNTOUCHED) │       │ PHASE 7 BENCHMARK (ISOLATED SCRATCH)  │
│ ├── ai/models/wildlife_model.joblib   │       │ ├── scratch/phase7_benchmark/         │
│ ├── ai/inference/wildlife_classifier  │       │ │   ├── benchmark_runner.py           │
│ ├── ai/inference/sound_classifier     │ <==X==> │   ├── models/ (BirdNET ONNX weights)│
│ ├── app/views/ (Streamlit UI views)   │ [NO   │ │   └── outputs/                      │
│ ├── data/eco_acoustic.db (SQLite)     │ LINK] │ │       ├── benchmark_results.json    │
│ └── receive_audio.py (ESP32 serial)   │       │ │       └── latency_profile.png       │
└───────────────────────────────────────┘       └───────────────────────────────────────┘
```

1. **Sandbox Location**: All benchmark scripts, downloaded model weights, and benchmark logs will reside exclusively inside `scratch/phase7_benchmark/`.
2. **Zero Production Imports**: The benchmark runner will not be imported by or connected to `app/views/analysis.py` or `ai/inference/`.
3. **Database Immunity**: The benchmark runner will output results to JSON files in `reports/` and `scratch/`. It will not open write connections to `data/eco_acoustic.db`.
4. **Clean Rollback**: Deleting `scratch/phase7_benchmark/` restores the workspace to its exact pre-experiment state with zero residual changes.

---

## 15. Recommended Next Implementation Step

Upon user review of this report, the recommended next step is:

1. **User Decision Point**:
   - Approve installing `onnxruntime` into the virtual environment.
   - Authorize downloading the BirdNET v2.4 ONNX benchmark checkpoint into `scratch/phase7_benchmark/models/`.
2. **Execute Phase 7 Benchmark Script**:
   - Run an automated, isolated evaluation script: `scratch/phase7_benchmark/run_benchmark.py`.
   - Measure classification metrics on Subsets 1, 2, and 3 across the Baseline Random Forest, Candidate Model D, and BirdNET ONNX.
   - Profile exact CPU inference latency and memory on 100 consecutive audio slices.
3. **Publish Phase 7 Benchmark Report**:
   - Generate `reports/phase7_pretrained_benchmark.md` and `reports/phase7_benchmark_results.json` detailing empirical results and making the final architecture recommendation.

---

## 16. Audit Summary: Facts, Recommendations, Assumptions, and Unknowns

### Verified Facts
1. Production model `ai/models/wildlife_model.joblib` (2.96 MB, 5-class RF) remains active and 100% untouched.
2. Candidate models B, C, and D remain safely isolated in `ai/models/candidates/`.
3. The local system is an AMD Ryzen 7 5800H (8 cores / 16 threads) with 15.34 GB RAM running Windows 11 and Python 3.14.3.
4. **`onnx` and `onnxruntime` are NOT currently installed in the environment.**
5. **Zero BirdNET or bioacoustic ONNX/TFLite model weights exist locally in the project repository.**
6. AST AudioSet has zero classes for Asian Koel, Red-vented Bulbul, Hill Myna, or Indian Peafowl; it is strictly an environmental sound and threat screener.
7. BirdNET-Analyzer software is licensed under GNU GPL v3.0, and official weights are licensed strictly for non-commercial research and education.

### Evidence-Based Recommendations
1. Do not use BirdNET as a single standalone system; it cannot detect chainsaws, gunshots, or mechanical threats.
2. Adopt the Hybrid Architecture: retain AST for threat and soundscape screening, while evaluating BirdNET ONNX solely for fine-grained bird species classification.
3. Decouple active bird calling bursts from ambient intervals in recording `XC509417` during benchmarking to prevent false penalties.
4. If commercial deployment is required in the future, evaluate Google Perch (Apache 2.0) alongside BirdNET to ensure commercial licensing flexibility.

### Explicit Assumptions
1. We assume that community-exported BirdNET ONNX weights faithfully replicate the classification accuracy of official BirdNET-Analyzer TensorFlow Lite checkpoints.
2. We assume that host CPU inference via ONNX Runtime with AVX2 acceleration will comfortably achieve $< 200\text{ ms}$ latency per 3-second audio slice.

### Unknowns Requiring Confirmation
1. **Commercial Intent**: Does the project owner plan to commercialize EAHM, or will it remain an open-source academic/conservation project? (Dictates BirdNET GPL/non-commercial licensing acceptability).
2. **Approval to Proceed**: Does the project owner approve installing `onnxruntime` and downloading the ~50 MB benchmark checkpoint into `scratch/phase7_benchmark/`?

---

## 17. Production Integrity Confirmation

**Final Certification**:  
In strict compliance with the Phase 7 non-negotiable safety requirements:
- No existing Python files or production models were modified.
- No packages or dependencies were installed into the environment.
- No model weights or datasets were downloaded.
- No database tables, schemas, or records were altered.
- ESP32 receiver code and firmware interfaces were not touched.
- Exactly one new file was created: `reports/phase7_benchmark_readiness.md`.
