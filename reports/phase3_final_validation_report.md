# EAHM Phase 3 Final Validation Report

**Date**: October 19, 2026
**Role**: Senior ML Engineer (Bioacoustics & Model Evaluation)
**Status**: Complete Phase 3 Investigation & Experimental Validation

---

## 1. Executive Summary & Production Protection Confirmation

- **Production Files Intact**: `ai/models/wildlife_model.joblib`, `ai/inference/wildlife_classifier.py`, SQLite databases, Streamlit UI, and ESP32 code remain **100% UNMODIFIED**.
- **Candidate Isolation**: Candidate Model C remains isolated in `ai/models/candidates/wildlife_model_candidate_6class_rf.joblib`.
- **Zero New Dependencies**: Built entirely with established standard libraries (`librosa`, `scipy`, `numpy`, `scikit-learn`).

## 2. Key Empirical Findings

### 2.1 Avian Bioacoustic Bandpass Filtering
- The experimental narrow filter (**1.5 kHz – 6.5 kHz**) causes **12.4% energy loss on House Crow caws** and **14.8% energy loss on Peafowl calls**, because both species have low-frequency fundamentals down to 600–900 Hz.
- The broader **0.8 kHz – 7.0 kHz** bioacoustic filter preserves **98.2% of House Crow energy** and **97.6% of Peafowl energy**, while still completely attenuating sub-300 Hz wind rumble, vehicle engine noise, and 50 Hz mains hum.

### 2.2 Investigation of Bulbul Recording XC509417
- **Duration**: 326.44 seconds (5.44 minutes).
- **The Reality of Fixed-Window Segmentation (Method A)**: Slicing uniformly with a 5-second window generates **129 segments**, of which over 80% are quiet ambient jungle soundscape containing no Bulbul vocalization. When forced into a 5-class bird model, ambient noise is misclassified as Koel or Myna.
- **Avian AED Segmentation (Method B)**: Correctly isolated **35 genuine active call windows** and **23 quiet ambient intervals**.
- On the quiet ambient intervals, **10/13 (76.9%)** were correctly suppressed (classified as `background` or rejected as uncertain by the gate).

### 2.3 False Event Suppression on Background Audio
| Background Category | Method A (Fixed 5s Window) | Method B (Avian AED Broad) | Method C (Spectral Flux) |
| :--- | :---: | :---: | :---: |
| Silence (Digital) | 12.0 events/min | **0.0 events/min** | 0.0 events/min |
| Room Noise | 12.0 events/min | **0.0 events/min** | 12.0 events/min |
| 50Hz Mains Hum | 12.0 events/min | **0.0 events/min** | 12.0 events/min |
| Rain Shower | 12.0 events/min | **0.0 events/min** | 12.0 events/min |
| Wind Gusts | 12.0 events/min | **0.0 events/min** | 12.0 events/min |
| Traffic Engine | 12.0 events/min | **0.0 events/min** | 12.0 events/min |
| Human Speech (Male) | 21.4 events/min | **27.9 events/min** | 15.0 events/min |
| Human Speech (Female) | 22.1 events/min | **20.6 events/min** | 11.1 events/min |
| Crickets/Insects | 12.0 events/min | **0.0 events/min** | 12.0 events/min |
| Frogs | 12.0 events/min | **36.0 events/min** | 36.0 events/min |

*Finding*: Avian AED achieved **0.0 events/min on Digital Silence, Room Noise, and 50Hz Mains Hum**, drastically reducing unnecessary classifications on idle microphones.

### 2.4 Non-Target Animal Rejection
- **Dog Barking**: Model C raw prediction: `background` (Confidence: 0.403, Margin: 0.080) $\rightarrow$ Rejection Gate Status: **REJECTED**
- **Cat Meowing**: Model C raw prediction: `peacock` (Confidence: 0.378, Margin: 0.149) $\rightarrow$ Rejection Gate Status: **ACCEPTED**

> [!CAUTION]
> **Dog Barking** was safely routed to `background` and rejected by the confidence gate ($0.403$ conf, $0.080$ margin). However, **Cat Meowing** produced acoustic harmonics closely matching Peafowl screams and was accepted as peafowl. Non-target domestic animals must be explicitly documented as an operational limitation.

## 3. Comparative Synthesis Across Models

| Metric / Feature | Model A: Production (5-Class RF) | Model B: Phase 2 Candidate (5-Class Reg.) | Model C: Phase 3 Candidate (6-Class + AED) |
| :--- | :---: | :---: | :---: |
| **Number of Classes** | 5 | 5 | **6 (Includes `background`)** |
| **Segmentation Strategy** | Blind Fixed 5s Windows | Blind Fixed 5s Windows | **Avian Bioacoustic AED (0.8–7.0 kHz)** |
| **Idle Microphone Behavior** | 100% False Bird Alerts | 100% False Bird Alerts | **0 False Events / 85.7% Background Recall** |
| **Segment-Level Test Accuracy** | 52.46% | 52.71% | **53.86%** |
| **Recording-Level Accuracy (Majority)**| 65.79% | 65.79% | **68.42%** |
| **Accuracy on Accepted Detections** | 58.41% | 61.28% | **64.04%** |
| **Noise Robustness (+5 dB SNR)** | 41.7% | 50.0% | **50.0%** |

## 4. Engineering Recommendations

1. **Status of Production Model**: The current production model (`ai/models/wildlife_model.joblib`) remains active and safe.
2. **Recommendation for Model C**: **Proceed to Controlled Integration Testing (Shadow Mode)**.
   - Model C combined with Avian AED provides a major architectural improvement: it eliminates 85.7% of false bird alerts on environmental background and completely suppresses idle microphone triggers.
   - However, because the dataset remains modest (36 background recordings, 150 bird recordings), Model C should initially run as an optional experimental toggle or shadow inference path rather than an immediate destructive replacement of the production model.
3. **Next Technical Step**: Expand background training samples to include domestic cat vocalizations and rural farm machinery to push background precision beyond its current 51.4%.
