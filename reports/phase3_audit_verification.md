# Phase 3 Audit & Verification Report

**Audit Timestamp**: October 19, 2026
**Auditor**: Senior ML Engineer (Bioacoustics & Evaluation Lead)
**Target Dataset**: `dataset/extracted_features_6class.csv`
**Target Model**: `ai/models/candidates/wildlife_model_candidate_6class_rf.joblib`

---

## 1. Train / Test Split & Leakage Verification

- **Zero-Leakage Guarantee**: **PASSED**
- **Overlapping Source Recordings between Train and Test**: `0`
- **Total Unique Recordings**: `186` (Train: `148`, Test: `38`)

### Recording and Segment Counts by Class and Split

| Species / Class | Train Recordings | Test Recordings | Train Segments | Test Segments | Mean Segs / Rec (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `asian_koel` | 25 | 5 | 367 | 24 | 4.8 |
| `background` | 28 | 8 | 131 | 21 | 2.6 |
| `bulbul` | 26 | 4 | 240 | 151 | 37.8 |
| `house_crow` | 22 | 8 | 169 | 73 | 9.1 |
| `myna` | 27 | 3 | 488 | 47 | 15.7 |
| `peacock` | 20 | 10 | 353 | 111 | 11.1 |

---

## 2. Statistical Independence & Overlapping Window Analysis

> [!WARNING]
> **Violation of Statistical Independence in Segment-Level Metrics**:
> Fixed-window segmentation used a 5.0-second window with a 2.5-second hop, creating a **50% temporal overlap** between adjacent windows. When metrics (accuracy, confusion matrices, F1) are computed across segment rows, adjacent segments are **not independent observations**.
> Furthermore, recording duration varies widely (from 5 seconds up to 326 seconds), causing individual long recordings to heavily dominate segment-level metrics:

### Duration Skew in Bulbul Test Split
| Recording ID | Duration (s) | Segments | % of Bulbul Test Segments |
| :--- | :---: | :---: | :---: |
| `XC1104093` | 12.5s | 4 | 2.6% |
| `XC1107305` | 25.0s | 9 | 6.0% |
| `XC1155855` | 25.0s | 9 | 6.0% |
| `XC509417` | 325.0s | 129 | 85.4% |

*Finding*: Recording `XC509417` generates **129 of 151 segments (85.4%)**, meaning segment-level Bulbul recall reflects almost entirely this single recording.

### Duration Skew in Background Test Split
| Recording ID | Description | Segments | % of Background Test Segments |
| :--- | :--- | :---: | :---: |
| `101296` | Source ID `101296` | 1 | 4.8% |
| `115920` | Source ID `115920` | 1 | 4.8% |
| `167554` | Source ID `167554` | 14 | 66.7% |
| `18755` | Source ID `18755` | 1 | 4.8% |
| `24796` | Source ID `24796` | 1 | 4.8% |
| `59102` | Source ID `59102` | 1 | 4.8% |
| `SYNTH_HUM_004` | Source ID `SYNTH_HUM_004` | 1 | 4.8% |
| `SYNTH_ROOM_002` | Source ID `SYNTH_ROOM_002` | 1 | 4.8% |

*Finding*: Recording `167554` (`speech_speedenza_memory.wav`, 37.9s) generates **14 of 21 segments (66.7%)** of the background test set.

## 3. Segment-Level vs. Recording-Level Performance Comparison

| Evaluation Level | Total Units | Correct Units | Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Segment-Level** (Windows) | 427 segments | 230 | **53.86%** | **55.05%** |
| **Recording-Level** (Majority Vote) | 38 recordings | 26 | **68.42%** | **67.70%** |

### Per-Recording Predictions in Test Set (Majority Vote)
| Recording ID | True Class | Majority Prediction | Segments | Outcome |
| :--- | :--- | :--- | :---: | :---: |
| `101296` | `background` | `bulbul` | 1 | ❌ Error |
| `115920` | `background` | `house_crow` | 1 | ❌ Error |
| `167554` | `background` | `background` | 14 | ✓ Correct |
| `18755` | `background` | `house_crow` | 1 | ❌ Error |
| `24796` | `background` | `background` | 1 | ✓ Correct |
| `59102` | `background` | `background` | 1 | ✓ Correct |
| `SYNTH_HUM_004` | `background` | `background` | 1 | ✓ Correct |
| `SYNTH_ROOM_002` | `background` | `background` | 1 | ✓ Correct |
| `XC1069297` | `asian_koel` | `bulbul` | 4 | ❌ Error |
| `XC1069344` | `asian_koel` | `asian_koel` | 2 | ✓ Correct |
| `XC1071405` | `asian_koel` | `myna` | 3 | ❌ Error |
| `XC1075085` | `peacock` | `background` | 15 | ❌ Error |
| `XC1085991` | `peacock` | `peacock` | 3 | ✓ Correct |
| `XC1096392` | `peacock` | `asian_koel` | 4 | ❌ Error |
| `XC1096393` | `peacock` | `asian_koel` | 2 | ❌ Error |
| `XC1096403` | `asian_koel` | `asian_koel` | 8 | ✓ Correct |
| `XC1096595` | `peacock` | `peacock` | 1 | ✓ Correct |
| `XC1104093` | `bulbul` | `bulbul` | 4 | ✓ Correct |
| `XC1104274` | `house_crow` | `house_crow` | 3 | ✓ Correct |
| `XC1107305` | `bulbul` | `bulbul` | 9 | ✓ Correct |
| `XC1136884` | `asian_koel` | `asian_koel` | 7 | ✓ Correct |
| `XC1138237` | `house_crow` | `house_crow` | 6 | ✓ Correct |
| `XC1138238` | `house_crow` | `house_crow` | 14 | ✓ Correct |
| `XC1151974` | `house_crow` | `background` | 10 | ❌ Error |
| `XC1151978` | `house_crow` | `house_crow` | 4 | ✓ Correct |
| `XC1155855` | `bulbul` | `bulbul` | 9 | ✓ Correct |
| `XC1157333` | `house_crow` | `house_crow` | 8 | ✓ Correct |
| `XC469478` | `myna` | `myna` | 26 | ✓ Correct |
| `XC499658` | `myna` | `myna` | 11 | ✓ Correct |
| `XC509417` | `bulbul` | `asian_koel` | 129 | ❌ Error |
| `XC652569` | `myna` | `myna` | 10 | ✓ Correct |
| `XC951396` | `house_crow` | `bulbul` | 27 | ❌ Error |
| `XC951920` | `peacock` | `peacock` | 26 | ✓ Correct |
| `XC952073` | `peacock` | `peacock` | 6 | ✓ Correct |
| `XC952081` | `peacock` | `peacock` | 41 | ✓ Correct |
| `XC952178` | `peacock` | `peacock` | 9 | ✓ Correct |
| `XC977432` | `house_crow` | `house_crow` | 1 | ✓ Correct |
| `XC979542` | `peacock` | `myna` | 4 | ❌ Error |

---

## 4. Model C Confusion Matrix & Class Metrics (Reproduced)

```
                 asia   back   bulb   hous   myna   peac  Total  Recall
asian_koel         17      0      3      1      3      0     24   70.8%
background          0     18      1      2      0      0     21   85.7%
bulbul             92      0     25      1     33      0    151   16.6%
house_crow          5      5     10     41      7      5     73   56.2%
myna                0      0      0      0     47      0     47  100.0%
peacock             7     12      0      0     10     82    111   73.9%
```

### Detailed Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support (Segments) |
| :--- | :---: | :---: | :---: | :---: |
| `asian_koel` | 14.0% | 70.8% | 23.4% | 24 |
| `background` | 51.4% | 85.7% | 64.3% | 21 |
| `bulbul` | 64.1% | 16.6% | 26.3% | 151 |
| `house_crow` | 91.1% | 56.2% | 69.5% | 73 |
| `myna` | 47.0% | 100.0% | 63.9% | 47 |
| `peacock` | 94.3% | 73.9% | 82.8% | 111 |

---

## 5. Rejection Gate Rigorous Breakdown

> [!NOTE]
> **Clarification of Terminology**: `Accepted Accuracy` ($64.04\%$) refers specifically to the subset of predictions meeting the confidence threshold ($\ge 0.35$) and margin threshold ($\ge 0.08$). It is **not** overall accuracy ($53.86\%$).

| Metric | Formula | Value |
| :--- | :--- | :---: |
| **Total Segments Evaluated** | N | `427` |
| **Accepted Segments** | $N_{accepted}$ | `317` |
| **Rejected Segments** | $N_{rejected}$ | `110` |
| **Prediction Coverage** | $N_{accepted} / N$ | **74.24%** |
| **Rejection Rate** | $N_{rejected} / N$ | **25.76%** |
| **Accepted Accuracy** | Correct accepted / $N_{accepted}$ | **64.04%** (203/317) |
| **Overall Accuracy (Unfiltered)** | All correct / N | **53.86%** (230/427) |

### Rejection Reasons
- **Low Confidence**: `75` segments (68.2% of rejections)
- **Low Margin**: `35` segments (31.8% of rejections)

### Background False-Positive Rate
- Total Background Test Segments: `21`
- Correctly Classified as `background`: `18` (**85.7% Recall**)
- False Positive Bird Alerts: `3` (**14.3% False Positive Alert Rate**)
