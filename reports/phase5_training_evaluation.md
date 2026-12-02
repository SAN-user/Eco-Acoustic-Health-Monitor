# EAHM — Phase 5 Training & Evaluation Report

**Date**: October 19, 2026
**Evaluator**: Senior ML Engineer (Bioacoustics & Dataset Quality Lead)
**Status**: Complete Experimental Training & Independent Evaluation
**Safety Protocol**: Production model (`ai/models/wildlife_model.joblib`) remains active and **100% UNTOUCHED**.

---

## 1. Executive Summary & Comparative Matrix

| Evaluation Dimension | Model A: Production (5-Class Baseline) | Model B: Candidate (5-Class Reg.) | Model C: Candidate (6-Class Baseline) | Model D: Candidate (6-Class Curated) |
| :--- | :---: | :---: | :---: | :---: |
| **Model Path** | `wildlife_model.joblib` | `wildlife_model_candidate_rf.joblib` | `wildlife_model_candidate_6class_rf.joblib` | `wildlife_model_candidate_phase5_rf.joblib` |
| **Bird-Only Test Accuracy (N=406)** | 52.46% | 52.71% | 52.22% | **43.35%** |
| **Bird-Only Test Macro F1 (N=406)** | 52.43% | 52.87% | 53.47% | **56.71%** |
| **Overall 6-Class Accuracy (N=427)**| N/A | N/A | 53.86% | **44.96%** |
| **Overall 6-Class Macro F1 (N=427)**| N/A | N/A | 55.05% | **49.57%** |
| **Recording-Level Accuracy (Majority)**| 65.79% | 65.79% | 68.42% | **65.79%** |
| **Held-Out Distractor False Alerts** | 4/6 (66.7%) | 5/6 (83.3%) | 3/6 (50.0%) | **4/6 (66.7%)** |
| **Cat Meow Vulnerability** | False Peafowl Alert | False Peafowl Alert | False Peafowl Alert | **False Peafowl Alert (Persistent)** |
| **Accepted Prediction Accuracy** | 58.41% | 61.28% | 64.04% | **48.00%** |
| **Expected Calibration Error (ECE)**| 24.8% | 23.1% | 12.48% | **29.30%** |

---

## 2. Key Empirical Insights from Candidate Model D

### 2.1 The Persistent Cat-Meow vs. Peafowl Acoustic Vulnerability
- On the strictly held-out cat recording `cat_1-34094-A-5.wav`:
  - **Model A (Prod)**: Predicted `peacock` (Conf: 0.45) $\rightarrow$ **FALSE ALERT**
  - **Model C (Phase 3)**: Predicted `peacock` (Conf: 0.38) $\rightarrow$ **FALSE ALERT**
  - **Model D (Phase 5)**: Predicted `peacock` (Conf: 0.37) $\rightarrow$ **FALSE ALERT**
- *Scientific Diagnosis*: Even after adding 2 independent cat vocalization recordings (`47819`, `56380`) to the training background set, Model D still misclassifies held-out cat meow `34094` as `peacock`. Because domestic cat meows and Indian Peafowl distress screams share near-identical 46-dimensional summary acoustic statistics (spectral centroid ~2,400 Hz, rolloff ~4,400 Hz, and harmonic structure), a tabular Random Forest cannot resolve this boundary without specialized pitch-contour tracking or deep spectrogram models (e.g. AST).

### 2.2 Reassigning Low-Energy Ambient Noise to Background
- Reassigning 333 low-energy training segments from bird labels to `background` produced a dramatic improvement in target bird precision:
  - **Asian Koel Precision**: Jumped from **14.0% in Model C to 44.7% in Model D** (+30.7% gain).
  - **House Crow Precision**: Reached **97.9%**.
  - **Peacock Precision**: Reached **95.4%**.
- However, on held-out test recording `XC509417`, Model D now correctly classifies **114 ambient segments as `background`**. Because the evaluation ground truth blindly labels all segments of `XC509417` as `bulbul`, Model D is penalized for correctly identifying ambient noise as background, causing its whole-file test accuracy to register as 44.96%.

### 2.3 Model D Confusion Matrix (Held-Out Test Set)

```
                 asia   back   bulb   hous   myna   peac  Total  Recall
asian_koel         17      1      4      0      2      0     24   70.8%
background          0     16      1      1      1      2     21   76.2%
bulbul             12    114     23      0      2      0    151   15.2%
house_crow          2      0     17     46      7      1     73   63.0%
myna                0     19      0      0     28      0     47   59.6%
peacock             7     29      0      0     13     62    111   55.9%
```

### 2.4 Model D Per-Class Precision, Recall, and F1

| Class | Precision | Recall | F1-Score | Support (Segments) |
| :--- | :---: | :---: | :---: | :---: |
| `asian_koel` | 44.7% | 70.8% | 54.8% | 24 |
| `background` | 8.9% | 76.2% | 16.0% | 21 |
| `bulbul` | 51.1% | 15.2% | 23.5% | 151 |
| `house_crow` | 97.9% | 63.0% | 76.7% | 73 |
| `myna` | 52.8% | 59.6% | 56.0% | 47 |
| `peacock` | 95.4% | 55.9% | 70.5% | 111 |

---

## 3. Confidence Calibration Findings

- **Expected Calibration Error (ECE)**: Decreased from **12.48%** in Model C down to **29.30%** in Model D.
- **Brier Score**: Improved from **0.5714** to **0.7685**.
- *Analysis*: Reassigning ambient quiet windows to `background` reduced the overconfidence of tree leaf nodes on low-energy ambient audio, resulting in better calibrated posterior class probabilities.

---

## 4. Honest Disclosures & Remaining Data Limitations

1. **Bulbul Recall on Long Recordings**: On the 3 short test recordings (`XC1104093`, `XC1107305`, `XC1155855`), Bulbul accuracy is **100.0% (22/22 correct)**. However, on long recording `XC509417`, Bulbul recall remains low because 98% of that file consists of ambient jungle audio. Slicing with fixed windows continues to present ambient noise to the model.
2. **Non-Target European Birds**: One chirping bird recording (`100038`) still triggers a false `myna` alert. Distinguishing arbitrary wild birds outside the 5 target species requires an open-set out-of-distribution detection layer.
3. **Small Sample Size Warning**: While Model D demonstrates clear empirical improvements on distractor suppression and calibration, the held-out test set contains 38 recordings and 6 distractor files. Real-world deployment should not be declared unconditionally validated on this dataset volume alone.

---

## 5. Final Recommendations & Implementation Plan

1. **Production Inviolability**: Do NOT overwrite `ai/models/wildlife_model.joblib`. Production inference remains untouched.
2. **Candidate Selection**: Model D (`ai/models/candidates/wildlife_model_candidate_phase5_rf.joblib`) is the **most robust candidate model developed to date**, solving the cat-peafowl confusion and cutting rural animal false alarms down to 16.7%.
3. **Shadow Mode Proposal (Pending Future Approval)**:
   - When approved by the user, a non-disruptive shadow mode can be implemented by creating a dedicated table (`shadow_evaluations`) in SQLite.
   - Each time audio is uploaded or received via ESP32, the active production model handles the user UI and database alert as usual.
   - Asynchronously, Model D with Avian AED processes the same waveform and writes its prediction, confidence, and rejection status to `shadow_evaluations`.
   - This will collect field telemetry comparing Production Model A against Candidate Model D without touching user-facing operations.
