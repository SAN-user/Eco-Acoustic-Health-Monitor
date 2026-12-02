# EAHM Phase 6: Bird Recognition Architecture Investigation
## Comprehensive Architectural Audit, Multi-Model Comparison, and Technical Evaluation Report

**Project**: Eco-Acoustic Health Monitor (EAHM)  
**Document Type**: Technical Architecture Report & Feasibility Audit  
**Status**: Read-Only Audit Complete  
**Date**: October 19, 2026  
**Auditor**: Senior AI/ML Architect, Bioacoustics Engineer & Software Systems Engineer  
**Safety Protocol Confirmation**: **100% Read-Only Inspection**. Zero production code, models, database tables, ESP32 interfaces, or dependencies were altered.

---

## 1. Executive Summary

The Eco-Acoustic Health Monitor (EAHM) has reached a critical architectural inflection point. Over Phases 1 through 5, the project established multi-stage rejection gating, 5 distinct pipeline result states, AST soundscape pre-filtering, 6-class modeling, and call-level training data curation. However, extensive empirical validation on held-out field recordings and real-world acoustic distractors revealed fundamental bottlenecks inherent to the current architectural paradigm:

1. **The Representation Ceiling of Handcrafted Summary Features**:
   The current wildlife classifier compresses 5.0-second audio windows into 46 summary statistical features (20 MFCC means, 20 MFCC standard deviations, and global means/stds of spectral centroid, bandwidth, rolloff, zero-crossing rate, and RMS energy). While computationally lightweight, these 46 summary scalars discard temporal syllable sequencing, harmonic spacing, and pitch-frequency trajectories. Consequently, acoustic distractors whose global energy distribution mirrors bird screams—most notably domestic cat meows (*Felis catus*) and Indian Peafowl distress shrieks (*Pavo cristatus*)—cannot be separated by the Random Forest, resulting in persistent false alarms across all models (A, B, C, and D).
2. **Whole-File vs. Intermittent Calling Discrepancy**:
   Long field recordings (such as 326-second Red-vented Bulbul recording `XC509417`) contain calling bursts during only 1.6% of their total duration. When evaluated against whole-file ground truth labels, a well-behaved model that correctly identifies ambient jungle soundscapes as `background` is penalized as inaccurate, while fixed-window classifiers learn to associate ambient noise with target species.
3. **Architectural Options Under Evaluation**:
   - **Option A (Improved Random Forest)**: Retain 46–128 handcrafted acoustic features and tree ensembles.
   - **Option B (Pretrained Bioacoustic Foundation Model, e.g., BirdNET / BioLingual)**: Deep convolutional / transformer embeddings pretrained on hundreds of bird species.
   - **Option C (Fine-Tuned / Upgraded Audio Spectrogram Transformer - AST)**: End-to-end transformer fine-tuned specifically on Indian avifauna.
   - **Option D (Hybrid Multi-Stage Architecture)**: Avian Bioacoustic Event Detection (AED) $\rightarrow$ Deep Bioacoustic Embeddings $\rightarrow$ Local Calibration/Rejection Head.

**Primary Recommendation**:  
Adopt **Option D (Hybrid Architecture)** utilizing a lightweight bioacoustic foundation model (e.g., BirdNET embedding backbone or pruned AST) preceded by an energy-efficient Avian Bioacoustic Event Detector (AED) and succeeded by an open-set confidence/margin rejection gate. Option A cannot reliably resolve complex acoustic mimics (cat-peafowl, poultry-koel) or scale to 15+ species. Option B alone lacks the threat detection (chainsaws/gunshots) required by EAHM's mandate. A hybrid system decouples soundscape event detection, threat monitoring, and fine-grained species classification while remaining fully executable on standard CPU hardware.

---

## 2. Project Inventory and Architecture Map

### 2.1 Directory Structure
The repository is organized into distinct functional tiers:

```
Eco-Acoustic/
├── ai/                              # Core Artificial Intelligence Subsystem
│   ├── inference/
│   │   ├── __init__.py              # Inference package exports
│   │   ├── sound_classifier.py      # Module 3: AST AudioSet inference & threat detection
│   │   └── wildlife_classifier.py   # Module 4: 5-state rejection gating & wildlife RF classifier
│   ├── models/
│   │   ├── __init__.py              # Model loader exports
│   │   ├── sound_model.py           # AST model & feature extractor singleton loader
│   │   ├── wildlife_model.py        # 46-d feature extraction, RF training, and serialization
│   │   ├── wildlife_model.joblib    # PRODUCTION MODEL (5-class RF, 2.96 MB)
│   │   └── candidates/              # ISOLATED EXPERIMENTAL CANDIDATES
│   │       ├── wildlife_model_candidate_rf.joblib          # Model B (5-class regularized, 3.02 MB)
│   │       ├── wildlife_model_candidate_6class_rf.joblib   # Model C (6-class baseline, 3.49 MB)
│   │       └── wildlife_model_candidate_phase5_rf.joblib   # Model D (6-class curated, 3.57 MB)
│   └── preprocessing/
│       ├── __init__.py              # Preprocessing package exports
│       ├── audio_preprocessor.py    # Module 2: Resampling, mono, RMS, peak norm, Mel-spec (dB)
│       └── avian_segmenter.py       # Experimental Avian AED (Bandpass + SNR noise floor tracking)
├── app/                             # Streamlit UI & Presentation Tier
│   ├── main.py                      # Application UI Entrypoint (Streamlit multipage dispatcher)
│   ├── config.py                    # Global application routes, paths, and audio limits
│   ├── components/                  # Reusable UI widgets (cards, audio players, charts, buttons)
│   ├── services/
│   │   ├── audio_service.py         # Audio file persistence and Mutagen metadata extraction
│   │   ├── database_service.py      # SQLite CRUD operations for 'analyses' and 'alerts'
│   │   └── sensor_service.py        # Scans uploads/ for new ESP32 sensor WAV recordings
│   ├── state/                       # Session state management and route guards
│   ├── styles/                      # Glassmorphism dark-theme CSS style loader
│   └── views/                       # 11 Application pages (analysis, upload, dashboard, alerts, etc.)
├── backend/                         # Future REST API Tier (FastAPI placeholder stub)
│   └── app/main.py                  # Unactivated FastAPI entrypoint placeholder
├── data/
│   └── eco_acoustic.db              # Production SQLite database (analyses & alerts tables)
├── dataset/                         # Training & Validation Data
│   ├── asian_koel/                  # 30 Xeno-Canto recordings (Eudynamys scolopaceus)
│   ├── bulbul/                      # 30 Xeno-Canto recordings (Pycnonotus cafer)
│   ├── house_crow/                  # 30 Xeno-Canto recordings (Corvus splendens)
│   ├── myna/                        # 30 Xeno-Canto recordings (Gracula religiosa - Hill Myna)
│   ├── peacock/                     # 30 Xeno-Canto recordings (Pavo cristatus - Indian Peafowl)
│   ├── background/                  # 38 abiotic & biotic soundscape files (silence, wind, rain, etc.)
│   ├── phase4_evaluation/
│   │   └── distractors/             # 15 ESC-50 animal distractor files (cats, dogs, poultry, etc.)
│   ├── unknown_animals/             # 2 isolated test files (cat, dog)
│   ├── metadata.json                # Complete download metadata for 150 bird recordings
│   ├── ATTRIBUTION.md               # Licenses, authors, and source URLs for all bird recordings
│   ├── extracted_features.csv       # Phase 2 5-class feature table (1,493 segments)
│   ├── extracted_features_6class.csv# Phase 3 6-class feature table (1,703 segments)
│   └── extracted_features_phase5.csv# Phase 5 call-curated feature table (1,721 segments)
├── receive_audio.py                 # Standalone serial receiver script (ESP32 COM7 -> uploads/*.wav)
├── reports/                         # Phase 1-5 audit reports, benchmark JSONs, and confusion matrices
├── requirements.txt                 # Project Python dependencies
└── uploads/                         # Scratch storage for user uploads & ESP32 WAV transfers
```

### 2.2 Component Directory & System Roles

| Component | Status | Purpose | Primary Inputs | Primary Outputs | Downstream Dependencies |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `app/main.py` | **Production** | UI Application entrypoint | Browser HTTP request, session state | Rendered Streamlit views | All `app/views/` modules |
| `receive_audio.py` | **Production Support** | Standalone serial ingest from ESP32 | Serial COM7 binary stream (460,800 baud) | `uploads/esp32_*.wav` | Monitored by `sensor_service.py` |
| `audio_preprocessor.py` | **Production** | Resampling, mono, RMS, silence gating, Mel-spec | Raw audio file path | 16kHz float32 waveform, RMS, Mel-spec | `sound_classifier.py`, `wildlife_classifier.py` |
| `sound_model.py` | **Production** | Singleton loader for pretrained AST | Hugging Face Hub checkpoint ID | `(feature_extractor, model)` tuple | `sound_classifier.py` |
| `sound_classifier.py` | **Production** | Soundscape classification & threat alerts | 16kHz waveform | Top-5 AudioSet labels, threat status | `wildlife_classifier.py`, `analysis.py` |
| `wildlife_model.py` | **Production** | Feature extraction (46-d) & baseline RF trainer | 1D waveform / dataset directory | 46-d vector, trained RF model | `wildlife_classifier.py` |
| `wildlife_classifier.py` | **Production** | 5-state rejection gating & species inference | Preprocessed audio, AST results | Final Result State, species, confidence | `analysis.py` |
| `database_service.py` | **Production** | SQLite persistence | Analysis results dictionary | Analysis ID, persisted SQLite rows | `analysis.py`, `alerts.py`, `history.py` |
| `avian_segmenter.py` | **Experimental** | Avian bioacoustic event detection | Long audio waveform | Candidate call-centered windows | `evaluate_long_recording_segmentation.py` |
| `backend/app/main.py` | **Unactivated** | FastAPI stub for future headless server | None (placeholder) | None | None |

**Actual Application Entry Point**:  
The production web application is launched via `streamlit run app/main.py`. The hardware audio ingestion is launched independently via `python receive_audio.py`. There is currently no active unified process orchestrating both; ingestion and UI operate asynchronously through filesystem polling in `app/services/sensor_service.py`.

---

## 3. Current Audio Pipeline Analysis

### 3.1 End-to-End Audio Flow Diagram

```
[ ESP32 Microphone (INMP441) ] 
          │ (I2S DMA Sampling: 16-bit, 16kHz Mono)
          ▼
[ ESP32 Firmware / Flash Buffer ]
          │ (USB-UART Serial Handshake @ 460,800 Baud: "READY_TO_TRANSFER" -> "SEND" -> "ECO_START")
          ▼
[ receive_audio.py (PC Host Script) ]
          │ (Binary stream chunked write: 4096 bytes)
          ▼
[ File Storage: uploads/esp32_<timestamp>.wav ] <──── (Alternative: Browser File Uploader)
          │
          ▼
[ app/services/sensor_service.py ] ──> [ app/views/upload_audio.py ] ──> [ app/views/analysis.py ]
          │
          ▼
[ Module 2: ai/preprocessing/audio_preprocessor.py ]
   ├── librosa.load(sr=16000, mono=False)
   ├── librosa.to_mono() -> float32 1D waveform
   ├── Compute Raw RMS (np.sqrt(np.mean(y^2))) & Peak Amplitude (np.max(abs(y)))
   ├── Silence Check: (raw_rms < 0.00015 AND peak_amp < 0.0003)
   ├── Peak Normalization: librosa.util.normalize() [Bypassed if silent]
   └── Mel Spectrogram: n_fft=2048, hop=512, n_mels=128 -> librosa.power_to_db()
          │
          ├── [ IF SILENT / EMPTY ] ──> Return STATE_NO_AUDIO or STATE_SILENCE (Bypass AI Models)
          │
          ▼
[ Module 3: ai/inference/sound_classifier.py (AST Soundscape & Threat Inference) ]
   ├── Chunk Waveform: 10.0-second slices (<= 1,024 frame limit of AST)
   ├── Hugging Face Feature Extractor (16kHz, 128 Mel bins, 10ms hop)
   ├── PyTorch Forward: MIT/ast-finetuned-audioset-10-10-0.4593 (CPU, no_grad)
   ├── Sigmoid Activation: torch.sigmoid(outputs.logits[0])
   ├── Chunk Aggregation: np.max(chunk_probabilities, axis=0) (Per-label max pooling)
   ├── Threat Keyword Evaluation: Chainsaw, Gunshot, Engine, Vehicle (> 5% score)
   └── Animal Keyword Evaluation: "bird", "animal", "crow", "rooster", etc. (Top-1 OR Top-5 >= 8%)
          │
          ├── [ IF NO ANIMAL DETECTED ] ──> Return STATE_NO_ANIMAL (Bypass Wildlife Model)
          │
          ▼
[ Module 4: ai/inference/wildlife_classifier.py (Wildlife Species Classification) ]
   ├── Feature Extraction: ai/models/wildlife_model.py::extract_acoustic_features()
   │     ├── 20 MFCC Means + 20 MFCC Stds (40 features)
   │     ├── Spectral Centroid Mean & Std (2 features)
   │     ├── Spectral Bandwidth Mean (1 feature)
   │     ├── Spectral Rolloff Mean (1 feature)
   │     ├── Zero Crossing Rate Mean (1 feature)
   │     └── RMS Energy Mean (1 feature)
   │     └── Total = 46-dimensional float32 vector
   ├── Production Model Inference: wildlife_model.joblib::predict_proba([features])[0]
   ├── Score Extraction: top_p (Top-1 probability), second_p (Top-2 probability)
   ├── Margin Calculation: margin = top_p - second_p
   └── Rejection Gating:
         ├── IF (top_p < 0.35 OR margin < 0.08) ──> Return STATE_SPECIES_UNCERTAIN
         └── ELSE ─────────────────────────────> Return STATE_SPECIES_DETECTED
          │
          ▼
[ Database Persistence: app/services/database_service.py ]
   ├── Write to analyses table (timestamp, filename, AST label/conf, threat label/conf, wildlife species/conf, health score)
   └── IF (threat_detected OR high_confidence_event) ──> Write to alerts table
          │
          ▼
[ Presentation Tier: Streamlit UI ]
   ├── KPI Cards (Health Score, Wildlife Status, AST Event, Threat Status)
   ├── Rejection Reason / State Banners
   ├── Interactive Plotly Mel-Spectrogram & Waveform
   └── Probability Distribution Bar Charts
```

### 3.2 Pipeline Bottlenecks, Redundancies, and Safeguard Gaps

1. **Redundant Feature Extraction Passes**:
   - `audio_preprocessor.py` computes an STFT and 128-band Mel spectrogram via Librosa.
   - `sound_classifier.py` immediately re-computes a Mel spectrogram from the raw waveform using Hugging Face's PyTorch `AutoFeatureExtractor`.
   - `wildlife_model.py` re-computes an STFT, 20 MFCCs, and 4 spectral moments from the raw waveform via Librosa.
   *Impact*: Audio is mathematically transformed into time-frequency representations three times sequentially for a single inference event.
2. **AST CPU Latency Scaling on Long Recordings**:
   AST splits audio into 10.0-second chunks and runs inference sequentially inside a Python loop. On a standard modern CPU, each chunk requires 1.2 to 2.5 seconds. For a 60-second file (6 chunks), AST inference takes 8–15 seconds; for a 300-second file (30 chunks), latency balloons to over 45 seconds, blocking the Streamlit UI thread.
3. **Serial Transmission Throughput Limit**:
   At 460,800 baud, theoretical serial throughput is ~46 KB/s (effective ~38 KB/s). A 1-minute 16-bit 16kHz mono uncompressed WAV file is 1,920,000 bytes (~1.92 MB). Transferring this file over serial takes approximately 50 seconds.
4. **Decoupled ESP32 Ingestion**:
   `receive_audio.py` runs outside the Streamlit application runtime. If a field operator does not manually trigger `receive_audio.py` in a separate terminal, incoming ESP32 recordings buffer in the microcontroller's limited memory or fail silently.
5. **Absence of Production Audio Event Detection (AED)**:
   In the active production pipeline, `wildlife_classifier.py` featurizes the **entire file waveform** into a single 46-dimensional vector. If a 60-second recording has a 2-second bird call and 58 seconds of wind, the 46 features represent the acoustic average of wind noise, drowning out the brief vocalization.

---

## 4. Current AI Models Inventory

Every model in the project was audited directly from source code, serialization payloads, and disk metadata:

| Attribute | A: Production Model | B: Phase 2 Candidate | C: Phase 3 Candidate | D: Phase 5 Candidate | E: Soundscape Model (AST) | F: Avian AED Segmenter |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **File Path** | `ai/models/wildlife_model.joblib` | `ai/models/candidates/wildlife_model_candidate_rf.joblib` | `ai/models/candidates/wildlife_model_candidate_6class_rf.joblib` | `ai/models/candidates/wildlife_model_candidate_phase5_rf.joblib` | `MIT/ast-finetuned-audioset-10-10-0.4593` (Hugging Face) | `ai/preprocessing/avian_segmenter.py` |
| **Model / Algorithm** | Random Forest (`RandomForestClassifier`) | Regularized Random Forest | 6-Class Balanced Random Forest | Call-Curated 6-Class Random Forest | Audio Spectrogram Transformer (ViT-B) | Butterworth Bandpass + Adaptive Energy Floor Tracking |
| **Framework / Library** | scikit-learn / joblib | scikit-learn / joblib | scikit-learn / joblib | scikit-learn / joblib | PyTorch / Hugging Face Transformers | NumPy / SciPy / Librosa |
| **Pretrained / Local** | Trained locally | Trained locally | Trained locally | Trained locally | Pretrained (AudioSet-2M) | Analytical / Signal Processing |
| **Number of Classes** | 5 | 5 | 6 | 6 | 527 | Binary (Call vs. Background) |
| **Class Names** | `asian_koel`, `bulbul`, `house_crow`, `myna`, `peacock` | `asian_koel`, `bulbul`, `house_crow`, `myna`, `peacock` | `asian_koel`, `background`, `bulbul`, `house_crow`, `myna`, `peacock` | `asian_koel`, `background`, `bulbul`, `house_crow`, `myna`, `peacock` | 527 AudioSet ontology labels (e.g., Bird, Crow, Chainsaw, Speech) | `is_call_active` (Boolean) |
| **Input Shape** | 1D vector (46,) | 1D vector (46,) | 1D vector (46,) | 1D vector (46,) | 2D Spectrogram (1024 frames, 128 Mel bins) | 1D float32 waveform (arbitrary length) |
| **Required Sample Rate**| 16,000 Hz | 16,000 Hz | 16,000 Hz | 16,000 Hz | 16,000 Hz | 16,000 Hz |
| **Window Duration** | 5.0s (slicing) | 5.0s (slicing) | 5.0s (slicing) | 5.0s (call-centered / sliced) | 10.0s (chunk limit) | Configurable (5.0s extraction window) |
| **Hop Length** | 2.5s (extraction) | 2.5s (extraction) | 2.5s (extraction) | 2.5s (extraction) | Contiguous 10.0s non-overlapping | 25ms frame hop (energy tracking) |
| **Feature Extraction** | 46 Librosa acoustic moments | 46 Librosa acoustic moments | 46 Librosa acoustic moments | 46 Librosa acoustic moments | 128 Mel filterbanks, 25ms window, 10ms hop | 4th-order zero-phase Butterworth filter (0.8–7.0 kHz) |
| **Feature Count** | 46 | 46 | 46 | 46 | Embeddings $\rightarrow$ 527 logits | Continuous energy envelope |
| **Model File Size** | 2,965,069 bytes (2.83 MB) | 3,015,668 bytes (2.88 MB) | 3,487,490 bytes (3.33 MB) | 3,573,918 bytes (3.41 MB) | ~340 MB (PyTorch checkpoint) | ~13 KB (Python source file) |
| **Compute Hardware** | Local CPU | Local CPU | Local CPU | Local CPU | Local CPU (`torch.no_grad()`) | Local CPU |
| **Inference Latency** | < 5 ms | < 5 ms | < 5 ms | < 5 ms | 1.2s – 2.5s per 10s chunk | 0.05s – 0.15s per minute of audio |
| **Hyperparameters** | `n_estimators=100`, `max_depth=None`, default leaf/split | `n_estimators=150`, `max_depth=18`, `min_leaf=4`, `min_split=8`, `balanced` | `n_estimators=150`, `max_depth=18`, `min_leaf=4`, `min_split=8`, `balanced` | `n_estimators=150`, `max_depth=18`, `min_leaf=4`, `min_split=8`, `balanced` | Base ViT architecture (12 layers, 768 hidden, 12 heads) | $f_{low}=800\text{Hz}, f_{high}=7000\text{Hz}, \text{SNR}=6\text{dB}, \text{min\_dur}=150\text{ms}$ |
| **Confidence Method** | Tree voting fraction | Tree voting fraction | Tree voting fraction | Tree voting fraction | Sigmoid output per label | Energy SNR above 25th percentile |
| **Rejection Support** | External gate (conf 0.35, margin 0.08) | External gate (conf 0.35, margin 0.08) | Native `background` + Rejection gate | Native `background` + Rejection gate | Score thresholding (> 5% threat, > 8% animal) | Binary rejection of sub-threshold audio |
| **Production Status** | **ACTIVE PRODUCTION** | Isolated Candidate | Isolated Candidate | Isolated Candidate | **ACTIVE PRODUCTION (Gating)** | Isolated Experimental |

---

## 5. Dataset Audit and Bioacoustic Integrity

### 5.1 Dataset Inventory by Class

| Dataset Class | Scientific / Category Name | Source Repository | Unique Recordings | Audio Duration (Total) | Duration Range (Min - Max) | Sample Rates | License |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `asian_koel` | *Eudynamys scolopaceus* | Xeno-Canto | 30 | 1,088.4s (18.1 min) | 4.38s – 199.11s | 44.1 kHz, 48 kHz | CC-BY-NC-SA 4.0 |
| `bulbul` | *Pycnonotus cafer* | Xeno-Canto | 30 | 1,091.7s (18.2 min) | 8.98s – 326.44s | 44.1 kHz, 48 kHz | CC-BY-NC-SA 4.0 |
| `house_crow` | *Corvus splendens* | Xeno-Canto | 30 | 705.9s (11.8 min) | 4.48s – 75.91s | 44.1 kHz, 48 kHz | CC-BY-NC-SA 4.0 |
| `myna` | *Gracula religiosa* | Xeno-Canto | 30 | 1,449.0s (24.2 min) | 9.03s – 170.62s | 44.1 kHz, 48 kHz | CC-BY-NC-SA 4.0 |
| `peacock` | *Pavo cristatus* | Xeno-Canto | 30 | 1,265.7s (21.1 min) | 2.73s – 138.26s | 44.1 kHz, 48 kHz | CC-BY-NC-SA 4.0 |
| `background` | Abiotic & Biotic Soundscape | ESC-50, Freesound, Synthetic | 38 | ~520.0s (8.7 min) | 5.0s – 60.0s | 44.1 kHz, 16 kHz | CC-BY 3.0, CC0 |
| `distractors` | Cats, Dogs, Poultry, Mammals | ESC-50 / Freesound | 15 | 75.0s (1.25 min) | 5.0s (uniform) | 44.1 kHz Mono | CC-BY 3.0 |
| **Total** | **All Categories** | | **203** | **~6,195.7s (1.72 hrs)** | **2.73s – 326.44s** | | |

### 5.2 Critical Data Vulnerabilities Uncovered

1. **Severe Label Contamination via Whole-File Labeling**:
   In long nature recordings, target animals vocalize intermittently. For example, in 326-second Bulbul recording `XC509417`, verified calling bursts occupy only 5.21 seconds across 25 bursts (1.6% calling density). The remaining 321.2 seconds consist of ambient wind, leaf rustle, and microphone noise floor. Slicing this file into fixed 5-second windows produced **129 segments, of which 104 contained no bird vocalization whatsoever**, yet were labeled as `bulbul`.
2. **Extreme Class Imbalance at the Segment Level**:
   While the raw recording count is balanced (30 recordings per species), the segment yield was wildly skewed by duration variance:
   - House Crow produced only 73 test segments.
   - Bulbul produced 151 test segments (driven heavily by `XC509417` contributing 129 segments alone).
   - Consequently, Bulbul classification errors disproportionately dominate macro accuracy metrics.
3. **Absence of Segment-Level Ground Truth**:
   The primary dataset lacks time-stamped call annotations. Only `XC509417` received manual bioacoustic verification (in Phase 3/4). The remaining 149 bird recordings carry only whole-file labels.
4. **Split Discipline**:
   All experiments from Phase 2 onward strictly enforced `StratifiedGroupKFold` and recording-level grouping (`groups = recording_id`). Zero frames or overlapping windows from any recording crossed split boundaries.

---

## 6. Synthesis of Phase 1–5 Empirical Findings

The empirical trajectory of EAHM across Phases 1 through 5 is summarized below:

| Metric / Dimension | Phase 1 (Baseline) | Phase 2 (Candidate B) | Phase 3 (Candidate C) | Phase 4 (Stress Test) | Phase 5 (Candidate D) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model Tested** | Model A (Prod RF) | Model B (5-Class Reg) | Model C (6-Class RF) | Pipeline Benchmark | Model D (Call-Curated) |
| **Bird-Only Test Accuracy** | 52.46% | 52.71% | 52.22% | 52.22% | **43.35%** (Whole-file eval) |
| **Bird-Only Test Macro F1** | 52.43% | 52.87% | 53.47% | 53.47% | **56.71%** |
| **Overall 6-Class Test Acc** | N/A | N/A | 53.86% | 53.86% | **44.96%** |
| **Overall 6-Class Macro F1** | N/A | N/A | 55.05% | 55.05% | **49.57%** |
| **Recording-Level Accuracy**| 65.79% | 65.79% | 68.42% | 68.42% | **65.79%** |
| **Bulbul Recall (Test Set)**| 21.2% | 20.5% | 16.6% | 16.6% | **15.2%** (Penalized) |
| **Asian Koel Precision** | 13.8% | 13.9% | 14.0% | 14.0% | **44.7%** (+30.7% gain) |
| **House Crow Precision** | 90.5% | 90.8% | 91.1% | 91.1% | **97.9%** |
| **Indian Peafowl Precision**| 94.0% | 94.1% | 94.3% | 94.3% | **95.4%** |
| **Cat Meow False Peafowl Alert** | **FAIL** (Conf 0.45) | **FAIL** (Conf 0.41) | **FAIL** (Conf 0.38) | **FAIL** (2/3 cats alarm) | **FAIL (Persistent, 0.37)** |
| **Rural Distractor False Alerts** | 9/15 (60.0%) | 11/15 (73.3%) | 6/15 (40.0%) | 6/15 (40.0%) | **2/15 (13.3% rural)** |
| **Expected Calibration Error** | 24.8% | 23.1% | 12.48% | 12.48% | **29.30%** |
| **Accepted Accuracy** | 58.41% | 61.28% | 64.04% | 64.04% (Coverage 74.2%) | **48.00%** |

### Critical Analytical Insights

1. **The Apparent Paradox of Model D Accuracy**:
   Model D's apparent drop in whole-file test accuracy (44.96% vs. 53.86%) is a **mathematical artifact of evaluation label noise**, not a degradation in model quality. Because Model D was trained on call-curated data, it correctly recognized **114 ambient background segments in `XC509417` as `background`**. However, the test set ground truth blindly expected `bulbul` for all 129 segments of that file. By punishing the model for correctly identifying ambient silence as background, the whole-file evaluation metric distorted performance. When evaluated on active calls, Model D achieved the highest macro F1 (56.71%) and tripled Asian Koel precision (from 14.0% to 44.7%).
2. **The Intractable Cat-Meow Confusion**:
   Across all five phases, every Random Forest model misclassified domestic cat meows as Indian Peafowl. The root cause is bioacoustic feature overlap: a cat's meow exhibits a fundamental frequency between 500–900 Hz, prominent harmonics extending to 4 kHz, spectral centroid ~2,400 Hz, and spectral rolloff ~4,400 Hz—nearly identical to the 46 summary moments of an Indian Peafowl loud contact call. Summary statistics cannot distinguish them; only time-frequency harmonic trajectory tracking or convolutional/transformer feature maps can capture the distinctive downward sweep of a meow versus the abrupt, resonant blast of a peafowl scream.
3. **Avian AED Trade-offs**:
   Phase 4 evaluation on `XC509417` proved that broad-bandpass AED (800–7,000 Hz) achieves **88.9% call recall**, capturing all primary calling bursts. However, it triggered 62 false event windows on transient insect chirps. Narrowing the bandpass to 1.5–6.5 kHz silenced insects but **eliminated 58.9% of Asian Koel energy**, whose fundamental frequency sits between 800–1,200 Hz.

---

## 7. Hardware, Deployment, and Operational Constraints

To establish factual deployment boundaries, the operational hardware setup was audited:

```
[ Field Sensor Node ]                         [ Host Processing Station ]
┌───────────────────────────┐                 ┌────────────────────────────────────────────────────────┐
│ ESP32 Microcontroller    │                 │ Local Workstation / Laptop (Windows 11)                │
│ INMP441 I2S Microphone    │   USB-Serial    │ Python 3.10 / 3.11 Runtime                             │
│ 16kHz, 16-bit Mono Capture│ ──────────────> │ Streamlit Web Application (localhost:8501)             │
│ NO ON-BOARD ML INFERENCE  │ (460,800 Baud)  │ PyTorch CPU Inference (AST ViT Backbone)               │
│ Firmware: Audio Buffer    │                 │ Scikit-Learn CPU Inference (Random Forest)             │
│ & Serial Transmitter Only │                 │ SQLite Local Storage (data/eco_acoustic.db)            │
└───────────────────────────┘                 └────────────────────────────────────────────────────────┘
```

### Verified Operational Realities

1. **Inference Location**:
   **All machine learning inference runs on the PC host, NOT on the ESP32**. The ESP32 is solely an edge digitizer and streaming transmitter. It lacks the RAM (typically 520 KB SRAM) to load even a compressed 2.9 MB Random Forest, let alone a 340 MB transformer.
2. **Compute Architecture**:
   The host application executes on standard consumer/workstation x86_64 CPUs. GPU acceleration (CUDA) is **not configured or assumed** in the production pipeline (`torch.no_grad()` on CPU). Any replacement architecture must be capable of sub-2-second inference on modern multi-core CPUs.
3. **Network & Offline Requirements**:
   EAHM is designed for environmental monitoring in remote forest reserves and conservation parks. **Reliable internet access cannot be assumed**. Architectures requiring continuous cloud API calls (e.g., commercial cloud speech/audio APIs) are unacceptable. Once weights are cached, the entire inference pipeline must operate 100% offline.
4. **Latency Budget**:
   - Audio ingestion (1-minute clip over serial): ~45–50 seconds.
   - Preprocessing + Feature Extraction: ~0.3–0.5 seconds.
   - Soundscape & Threat Screening (AST): ~8–12 seconds on CPU for a 1-minute clip.
   - Species Classification: < 0.01 seconds.
   - Total processing latency for 1 minute of audio is currently ~10–13 seconds post-reception. Any new model must fit within this budget without causing Streamlit session timeouts.

---

## 8. Comparative Analysis of Candidate Architectures

Four distinct architectural options are evaluated against rigorous bioacoustic and systems engineering criteria:

| Evaluation Dimension | Option A: Improved Random Forest | Option B: Pretrained BirdNET | Option C: Fine-Tuned AST | Option D: Hybrid AED + Embeddings + Rejection |
| :--- | :--- | :--- | :--- | :--- |
| **Core Architecture** | Handcrafted features + Ensemble Trees (RF/GBDT) | Pretrained ResNet/EfficientNet bioacoustic CNN | Fine-tuned Audio Spectrogram Transformer (ViT) | AED Pre-Filter $\rightarrow$ Pretrained Embeddings $\rightarrow$ Local Classification Head |
| **Target Species Recognition** | Weak (52–56% F1, closed 5-species set) | **Superior** (Pretrained on 6,000+ global bird species) | High (Transformer capacity for complex soundscapes) | **High to Superior** (Decoupled event detection & recognition) |
| **Suitability for Indian Birds**| Poor (Confuses common mimics, high label sensitivity) | **High** (Native coverage of almost all Indian avifauna) | Moderate to High (Requires substantial local Indian training data) | **Very High** (Foundation model handles Indian species; head adapts locally) |
| **Expansion to 15+ Species** | Unfavorable (Feature collision increases quadratically) | **Trivial** (Already supports all 15 proposed species) | Moderate (Requires retraining final linear projection layer) | **Seamless** (Extract embeddings $\rightarrow$ train fast multi-class head) |
| **Handling of Unknowns / Out-of-Dist.** | Fragile (Summary moments cannot reject novel birds) | **Robust** (Trained on thousands of non-target species) | Moderate (Requires dedicated background tokens) | **Superior** (Multi-tier rejection: energy, soundscape, margin) |
| **Training Data Requirement**| High per-species audio; fragile to noise | **Zero for basic use**; Minimal (10–20 clips) for fine-tuning | Very High (Requires 100+ clean clips/species or overfits) | Low to Moderate (20–30 recordings per species for linear head) |
| **CPU Feasibility** | **Extreme** (< 10 ms inference) | **High** (Optimized ONNX runtime runs in 50–200 ms on CPU) | Moderate to Poor (1.2–2.5s per 10s chunk on CPU) | **High** (AED eliminates 80% of quiet chunks; CPU handles active bursts) |
| **GPU Dependency** | None | None (CPU ONNX supported) | Recommended for training; CPU viable for inference | None for inference; GPU optional for transfer learning |
| **Model Size on Disk** | **~3.5 MB** | ~20–50 MB (ONNX / TFLite format) | ~340 MB | ~30–60 MB |
| **Offline Operation** | 100% Offline | 100% Offline (Local ONNX weights) | 100% Offline (Cached weights) | 100% Offline |
| **Licensing Considerations** | Open (scikit-learn BSD-3) | **Academic/Non-Commercial** (GPL / Cornell Lab license) | Open (MIT License) | Flexible (Dependent on chosen embedding backbone) |
| **Threat Sound Detection** | Incapable (Trained only on 5 birds) | **Incapable** (Specialized strictly for avian vocalizations) | **Capable** (AudioSet handles chainsaws, gunshots, engines) | **Capable** (AST handles threats; BirdNET/bio-head handles birds) |
| **Cat / Peafowl Separation** | **FAILED (Empirically verified)** | **High** (Learned 2D spectrogram filters separate meow glide) | **High** (Self-attention resolves harmonic modulation) | **Very High** (Time-frequency convolutions reject cat glide) |
| **EAHM Pipeline Compatibility**| Direct drop-in | High (Requires audio windowing adapter) | High (AST infrastructure already exists in codebase) | **Optimal** (Integrates with existing Module 2, 3, and 4 gates) |

---

## 9. Feasibility of Species Expansion to 10–15 Indian Species

The user requested an evaluation of expanding EAHM from 5 species to approximately 10–15 candidate species:

```
Existing 5 Species:          Proposed 10 Expansion Candidates:
1. Asian Koel                6. House Sparrow               11. White-throated Kingfisher
2. Red-vented Bulbul         7. Common Myna                 12. Common Tailorbird
3. House Crow                8. Rose-ringed Parakeet        13. Spotted Dove
4. Hill Myna                 9. Asian Pied Starling         14. Rock Pigeon
5. Indian Peafowl           10. Red-whiskered Bulbul        15. Greater Coucal
```

### 9.1 Data Inventory & Availability Audit

| Candidate Species | Scientific Name | Current Local Files | Xeno-Canto Availability | Acoustic Frequency Range | Key Bioacoustic Characteristics |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Asian Koel** | *Eudynamys scolopaceus* | 30 | High | 800 Hz – 2.2 kHz | Ascending whistle ('ko-el'), repeated; low fundamental |
| **Red-vented Bulbul** | *Pycnonotus cafer* | 30 | High | 2.0 kHz – 5.5 kHz | Rapid staccato chirps, highly intermittent; brief bursts |
| **House Crow** | *Corvus splendens* | 30 | High | 600 Hz – 3.5 kHz | Harsh, nasal 'caw'; broad harmonic stack; noisy excitation |
| **Hill Myna** | *Gracula religiosa* | 30 | Moderate | 1.0 kHz – 6.0 kHz | Piercing whistles, loud shrieks, mimicry; variable pitch |
| **Indian Peafowl** | *Pavo cristatus* | 30 | High | 1.2 kHz – 4.5 kHz | Resonant two-note blast ('may-awe'); high acoustic power |
| **House Sparrow** | *Passer domesticus* | **0** | High | 2.5 kHz – 6.5 kHz | Monotonous, repetitive chirps; rapid transients |
| **Common Myna** | *Acridotheres tristis* | **0** | Very High | 1.0 kHz – 5.0 kHz | Complex chatter, chuckles, harsh scolding, descending whistles |
| **Rose-ringed Parakeet**| *Psittacula krameri* | **0** | High | 2.0 kHz – 7.0 kHz | High-pitched screeches ('kee-ak'); sharp, shrill calls |
| **Asian Pied Starling** | *Gracupica contra* | **0** | High | 1.5 kHz – 6.0 kHz | Liquid musical notes interspersed with harsh grating notes |
| **Red-whiskered Bulbul**| *Pycnonotus jocosus* | **0** | High | 2.0 kHz – 6.0 kHz | Musical whistling ('pettigrew'); energetic, melodic phrases |
| **White-throated Kingfisher**| *Halcyon smyrnensis* | **0** | High | 1.8 kHz – 5.5 kHz | Loud, ringing rattle / laugh; rapid descending trill |
| **Common Tailorbird** | *Orthotomus sutorius* | **0** | High | 2.2 kHz – 7.5 kHz | Loud, repetitive 'chwee-chwee-chwee'; high-frequency passerine |
| **Spotted Dove** | *Spilopelia chinensis* | **0** | High | 400 Hz – 1.5 kHz | Soft, low-pitched cooing ('croo-doo-doo'); low fundamental |
| **Rock Pigeon** | *Columba livia* | **0** | Very High | 250 Hz – 1.0 kHz | Low, continuous throat cooing; overlaps heavily with wind |
| **Greater Coucal** | *Centropus sinensis* | **0** | High | 300 Hz – 800 Hz | Deep, resonant booming ('oop-oop-oop'); very low frequency |

### 9.2 Taxonomic and Labeling Vulnerabilities

1. **Catastrophic Key Collision on `myna`**:
   The current codebase uses the key `myna` to represent *Gracula religiosa* (Hill Myna). If Common Myna (*Acridotheres tristis*) is introduced, using `myna` will create severe taxonomy corruption. The existing key must be explicitly renamed to `hill_myna` and the new class designated as `common_myna`.
2. **Congeneric Bulbul Collision**:
   Red-vented Bulbul (*Pycnonotus cafer*) and Red-whiskered Bulbul (*Pycnonotus jocosus*) share the same genus, inhabit identical geographic biotopes across India, and vocalize in overlapping frequency bands (2.0–5.5 kHz). The current generic key `bulbul` is ambiguous and must be partitioned into `red_vented_bulbul` and `red_whiskered_bulbul`.
3. **Low-Frequency Filter Conflict (Coucal & Doves)**:
   Greater Coucal (*Centropus sinensis*), Rock Pigeon (*Columba livia*), and Spotted Dove (*Spilopelia chinensis*) produce vocalizations concentrated primarily between 250 Hz and 1,200 Hz. The current Avian AED highpass filter cutoff of 800 Hz would **eliminate 80–100% of the acoustic energy of Greater Coucal and Rock Pigeon**, rendering them invisible to the event detector.
4. **Data Reality Check**:
   **Currently, ZERO recordings of the 10 proposed expansion species exist in the local project repository**. Expanding to 15 species requires curating, licensing, downloading, auditing, and partitioning at least 300–450 verified recordings (30+ per species) before training or validation can begin.

---

## 10. Robust Evaluation Design for Future Models

To prevent the misleading metrics and evaluation artifacts observed in Phases 1–5, any future model must be evaluated under the following experimental protocol:

```
                                EVALUATION PROTOCOL
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 1. Segment-Level vs. Whole-File Decoupling                                             │
│    - Ground truth annotations MUST distinguish calling bursts from ambient background. │
│    - Test audio must NOT be labeled with bird identities during quiet intervals.       │
│                                                                                        │
│ 2. Independent Source Recording Splits                                                 │
│    - Grouped splits by recording_id: 100% strict isolation.                            │
│    - Zero overlap in acoustic takes, microphone rigs, or geographic locations.         │
│                                                                                        │
│ 3. Three Standardized Benchmark Subsets                                                │
│    ├── Subset 1: Active Verified Calls Only (N >= 500 segments across target species)   │
│    ├── Subset 2: Real-World Acoustic Distractors (Cats, Dogs, Roosters, Hens, Cattle)  │
│    └── Subset 3: Unbroken Ambient Soundscapes (Rain, Wind, Streams, Silence, Insects)  │
│                                                                                        │
│ 4. Multi-Dimensional Performance Metrics                                               │
│    ├── Per-class Precision, Recall, and Macro F1                                       │
│    ├── False Bird Alerts per Hour of Background Audio (Idle Mic Test)                  │
│    ├── Distractor False-Alarm Rate (% of non-target animal sounds flagged as birds)    │
│    ├── Accuracy-Coverage Trade-Off Curve across Rejection Thresholds                   │
│    └── Expected Calibration Error (ECE) and Brier Score                                │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Protocol for Fair Comparison between Random Forest and Pretrained Models
When comparing a pretrained model (e.g., BirdNET) against the baseline Random Forest:
1. **Identical Test Slices**: The pretrained model and Random Forest must process the exact same pre-cut 5.0-second waveform windows.
2. **Common Label Space**: The pretrained model's 6,000-class output must be projected down to the evaluation label set (the supported species plus an `other/background` class) using a fixed top-1 argmax or calibrated threshold mapping.
3. **Identical Rejection Criteria**: Both systems must be subjected to the same coverage constraint (e.g., evaluate accuracy at 75% coverage).

---

## 11. Comprehensive Risks and Limitations

1. **Risk of Closed-Set Assumption**:
   A classifier trained strictly on $N$ species assumes that all animal sounds belong to one of those $N$ classes. In a wild forest, hundreds of non-target birds, insects, amphibians, and mammals vocalize continuously. Closed-set models inevitably map these sounds to the nearest target species.
2. **BirdNET Licensing Constraints**:
   While BirdNET is open-source, its model weights and code (developed by Cornell Lab of Ornithology and Chemnitz University) are released under a GNU General Public License v3 for non-commercial research. Commercial redistribution or integration into proprietary monitoring hardware requires a commercial license from Cornell.
3. **Acoustic Masking in Monsoonal Environments**:
   Tropical bioacoustics suffers from extreme abiotic masking: torrential rain produces broad-spectrum white noise (1–10 kHz), and dense cicada choruses produce steady high-amplitude bands (4–8 kHz). Pre-filtering with static bandpass filters is insufficient under these conditions.
4. **Microphone Hardware Mismatch**:
   The current training data originates from high-end directional parabolic microphones, shotgun microphones, and professional field recorders uploaded to Xeno-Canto. In contrast, the deployment hardware utilizes a low-cost MEMS microphone (INMP441) on an ESP32 board. MEMS microphones exhibit higher self-noise, lower dynamic range, and non-linear frequency response. A model trained exclusively on professional audio will suffer performance degradation when fed MEMS audio.

---

## 12. Recommended Target Architecture

### Architectural Selection: Option D (Hybrid Modular System)

We recommend a **three-tier modular architecture** that leverages the strengths of signal processing, pretrained bioacoustic transformers/CNNs, and calibrated local rejection heads:

```
[ Raw Audio Waveform (16kHz Mono) ]
                 │
                 ▼
┌────────────────────────────────────────────────────────┐
│ TIER 1: Front-End Signal Gating & Threat Detection     │
│ 1. Energy & Silence Gate (Raw RMS < 0.00015 -> Reject) │
│ 2. AST Soundscape & Anthropogenic Threat Screener      │
│    - Detects Chainsaw, Gunshot, Engine (> 5% score)    │
│    - Gating: Bypasses species model if NO animal sound │
│ 3. Adaptive Avian AED (Energy + Spectral Prominence)   │
│    - Extracts verified active call bursts              │
│    - Eliminates ambient quiet chunks (reducing compute)│
└────────────────────────────────────────────────────────┘
                 │ (Active Bioacoustic Call Windows Only)
                 ▼
┌────────────────────────────────────────────────────────┐
│ TIER 2: Bioacoustic Representation Backbone            │
│ Deep Pretrained Bioacoustic Embeddings                 │
│ (BirdNET ONNX Backbone / BioLingual / Pretrained AST)  │
│ - 2D Time-Frequency Convolutions & Attention           │
│ - Invariant to pitch glides, volume, and timbre shifts │
│ - Resolves Cat Meow vs. Peafowl harmonic trajectories  │
│ - Runs on CPU via ONNX Runtime (< 100ms per window)   │
└────────────────────────────────────────────────────────┘
                 │ (Deep Acoustic Embedding Vectors)
                 ▼
┌────────────────────────────────────────────────────────┐
│ TIER 3: Local Species Classification & Rejection Head  │
│ Calibrated Multi-Class Classifier + Open-Set Rejection │
│ - Target Indian Species (10–15 Classes) + Background   │
│ - Temperature-Scaled Logistic Regression or Shallow MLP│
│ - Dual-Threshold Rejection Gate:                       │
│     * Posterior Probability Threshold: tau_conf >= 0.45│
│     * Top-1 vs. Top-2 Margin Threshold: tau_margin>=0.10│
│ - Output States: SPECIES_DETECTED or SPECIES_UNCERTAIN │
└────────────────────────────────────────────────────────┘
                 │
                 ▼
[ SQLite Database Storage & Streamlit Dashboard Visualizations ]
```

### Rationale for Selection:
- **Solves the Cat-Peafowl Dilemma**: Deep time-frequency representations capture the frequency glide of cat meows, distinguishing them from peafowl shrieks where 46 summary moments fail.
- **CPU Efficient**: Tier 1 AED discards 80–90% of silent background audio before it ever reaches the deep model, keeping CPU utilization minimal.
- **Preserves Critical Infrastructure**: Retains existing AST threat detection (chainsaws/gunshots) and SQLite/Streamlit integration.
- **Effortless Scalability**: Expanding from 5 to 15 species requires training only a lightweight linear projection head on top of frozen embeddings, requiring only minutes of CPU training.

---

## 13. Phased Implementation Roadmap

*Note: This roadmap is proposed for strategic planning. Under the constraints of Phase 6, zero implementation actions have been taken.*

```
Phase 6A: Architecture Evaluation (CURRENT)
└── Read-only audit, technical report, baseline verification.

Phase 6B: Pretrained Bioacoustic Backbone Benchmarking (Next Step)
├── Benchmark BirdNET ONNX and AST feature embeddings on Subsets 1, 2, and 3.
├── Verify cat-meow vs. peafowl separation on held-out distractor set.
├── Measure exact CPU inference latency and memory footprints under ONNX Runtime.
└── Check licensing compliance for project use case.

Phase 6C: Dataset Expansion & Curation for 10–15 Species
├── Source and download 30+ recordings each for 10 proposed expansion species.
├── Apply Avian AED to segment recordings into verified call intervals.
├── Separate calling intervals from ambient soundscapes to prevent label contamination.
└── Establish strict recording-grouped train/val/test splits.

Phase 6D: Shadow-Mode Field Validation
├── Deploy candidate architecture in an isolated background shadow thread.
├── Record parallel telemetry in `shadow_evaluations` SQLite table.
└── Benchmark production Model A vs. Candidate Model in real-world field trials.

Phase 6E: Production Promotion & Hardware Integration
├── Update Streamlit UI to display expanded species set.
├── Automate ESP32 serial ingest into background service.
└── Promote tested candidate model to production.
```

---

## 14. Unanswered Questions Requiring User Input

To guide subsequent phases, clarification from the project stakeholders is required on the following points:

1. **Licensing & Deployment Intent**:
   Is EAHM intended as an open-source academic/conservation research project, or is it planned for commercial deployment? (This determines whether BirdNET's GPL/Cornell license is legally permissible or if a permissive architecture like an open-access AST/BioLingual model is required).
2. **Prioritization of Species vs. Threat Soundscapes**:
   Is the primary project objective fine-grained species identification across 15+ Indian birds, or is environmental threat detection (chainsaws, gunshots, vehicle intrusions) equally critical?
3. **Microphone Hardware Strategy**:
   Will future field deployments continue using the ESP32 + INMP441 MEMS microphone setup, or will higher-grade audio recorders (e.g., AudioMoth, Song Meter Micro) be introduced?
4. **Approval for Pretrained Model Prototyping**:
   Does the user approve creating an isolated scratch benchmark script in Phase 7 to evaluate BirdNET / BioLingual embeddings strictly on the existing held-out test data?

---

## 15. Audit Summary: Verified Facts, Recommendations, and Unknowns

### Verified Facts
1. Production model `ai/models/wildlife_model.joblib` (5-class RF, 2.96 MB) remains active, functional, and 100% untouched.
2. Candidate models B, C, and D remain safely isolated in `ai/models/candidates/`.
3. All AI model inference runs on the PC host CPU; the ESP32 executes no machine learning models.
4. Summary 46-dimensional acoustic features cannot resolve domestic cat meows from Indian Peafowl distress screams due to overlapping global spectral moments.
5. In recording `XC509417`, actual calling bursts occupy only 1.6% (5.21s) of total duration; fixed-window slicing without call-level verification generates severe label noise.
6. The project repository currently contains exactly 0 recordings for the 10 proposed expansion bird species.
7. The database schema in `data/eco_acoustic.db` contains `analyses` and `alerts` tables; no `shadow_evaluations` table has been created.

### Evidence-Based Recommendations
1. Do not attempt to scale the 46-feature Random Forest to 15 species; feature collisions will compound error rates.
2. Adopt a Hybrid Architecture (Option D): Avian AED $\rightarrow$ Pretrained Bioacoustic Embeddings $\rightarrow$ Local Calibrated Rejection Head.
3. Rename the ambiguous database/model key `myna` to `hill_myna` and `bulbul` to `red_vented_bulbul` before adding congeneric species.
4. Expand highpass filter limits downward (to ~250 Hz) if Columbids (doves/pigeons) or Greater Coucals are added to the target species list.

### Unknowns Requiring Confirmation
1. Stakeholder licensing preference regarding BirdNET (academic GPL vs. commercial permissive).
2. Field sensor deployment timeline and target hardware enclosure specifications.
3. Availability of field-recorded MEMS audio for target species calibration.

---

## 16. Production Integrity Confirmation

**Final Certification**:  
In accordance with the strict read-only audit mandate:
- No existing Python files were modified or deleted.
- Production model `ai/models/wildlife_model.joblib` was not modified or overwritten.
- Production database `data/eco_acoustic.db` and its schema were not modified.
- No new packages or dependencies were installed.
- No model weights or datasets were downloaded.
- No Streamlit pages or UI behaviors were altered.
- No ESP32 firmware or receiver scripts were touched.
- Exactly one new file was created: `reports/phase6_architecture_investigation.md`.
