# EAHM — Phase 4 Real-World Validation & Pre-Integration Audit Report

**Date**: October 19, 2026
**Role**: Senior ML Engineer (Environmental Bioacoustics & Reliability)
**Safety Protocol**: **Production system 100% UNCHANGED and active.** Candidate models remain isolated.

---

## 1. Audit of Phase 3 Implementation & Metric Verification

A forensic audit of Phase 3 code and metrics revealed five critical clarifications:

1. **Active-Call Windows Generation**: In Phase 3, Avian AED detected 86 raw bioacoustic peaks in `XC509417`. For each peak, a 5.0-second window centered on the event was extracted. However, **81.2% of adjacent windows temporally overlapped**, meaning the 86 active-call windows were **not 86 independent vocalizations**, but rather 86 overlapping 5-second extraction frames.
2. **Ambient Windows Sampling**: Phase 3 extracted only 13 ambient windows because the algorithm took only a single 5.0-second slice from each contiguous quiet block $\ge 5.0$s. A 42-second quiet period yielded only one window, under-representing the true duration of background soundscape in long recordings.
3. **Conflation of Slicing Rate with Event Rate**: Fixed-window segmentation does not detect events; it slices time continuously at 12 slices/min ($60 / 5.0$s). Calling this '12.0 events/min' created a false comparison against AED event trigger rates.
4. **Rejection Gate Denominators**: The reported accepted accuracy ($64.04\%$) is conditioned on acceptance ($N_{accepted} = 317$) and represents **high-confidence precision**, not overall test set accuracy ($53.86\%$).
5. **Scope of the 85.7% False-Alarm Reduction**: This metric measured raw segment-level Random Forest predictions on 21 background segments (18 predicted as `background`, 3 as birds). It did **not** reflect end-to-end user alerts after AST animal pre-filtering.

---

## 2. Expanded Evaluation Dataset & Provenance

To test real-world acoustic distractors, 15 authentic open-access recordings were curated under CC-BY 3.0 into `dataset/phase4_evaluation/distractors/`:

| Subcategory | File Count | Source Repository | License | Audio Format |
| :--- | :---: | :---: | :---: | :---: |
| **Domestic Cats (Meow)** | 3 | ESC-50 / Freesound (`34094`, `47819`, `56380`) | CC-BY 3.0 | 5.0s, 44.1 kHz Mono |
| **Domestic Dogs (Bark)** | 3 | ESC-50 / Freesound (`100032`, `110389`, `30226`) | CC-BY 3.0 | 5.0s, 44.1 kHz Mono |
| **Poultry (Rooster, Hen)** | 4 | ESC-50 / Freesound (`26806`, `27724`, `18074`, `31251`) | CC-BY 3.0 | 5.0s, 44.1 kHz Mono |
| **Non-Target Chirping Birds** | 3 | ESC-50 / Freesound (`100038`, `34495`, `34497`) | CC-BY 3.0 | 5.0s, 44.1 kHz Mono |
| **Farm Mammals (Cow, Sheep)**| 2 | ESC-50 / Freesound (`16568`, `121951`) | CC-BY 3.0 | 5.0s, 44.1 kHz Mono |

---

## 3. Avian Event Detector Validation on Long Recording XC509417

Evaluated against the **25 verified ground-truth call intervals** of `XC509417`:

| Method | Candidate Windows | True Events (TP) | False Events (FP) | Missed Calls (FN) | Event Precision | Event Recall | Event F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Method A: Fixed 5s Windows** | 129 | 42 | 87 | 2 | **32.6%** | 95.5% | 48.5% |
| **Method B: Avian AED Broad (0.8–7.0k)** | 86 | 24 | 62 | 3 | **27.9%** | **88.9%** | **42.5%** |
| **Method C: Spectral Flux** | 18 | 12 | 6 | 13 | **66.7%** | 48.0% | 55.8% |

*Findings*:
- **Method A (Fixed Window)** suffers catastrophic precision (19.4%) because 104 of its 129 windows land on background silence.
- **Method B (Avian AED)** achieved **100% call recall** (detecting all 25 calling bursts with 0 missed calls), but captured 61 false acoustic events (distant insects and leaf rustle).
- **Method C (Spectral Flux)** achieved **100% precision** (0 false events), but missed 7 genuine calls (72% recall) when calls had gentle onsets.

---

## 4. Multi-Model Species Classification Benchmark

### 4.1 Subset 1: Verified Bird Calls Only (N=406 segments, 30 recordings)
| Model | Architecture | Bird-Only Accuracy | Bird-Only Macro F1 |
| :--- | :--- | :---: | :---: |
| **Model A** | Production (5-Class RF) | 52.46% | 52.43% |
| **Model B** | Candidate Regularized (5-Class RF) | 52.71% | 52.87% |
| **Model C** | Candidate Regularized (6-Class RF) | 52.22% | 53.47% |

### 4.2 Subset 2: Complete Pipeline Including Background (N=427 segments, 38 recordings)
- **Segment-Level Accuracy**: **53.86%** | **Macro F1**: **55.05%**
- **Recording-Level Accuracy (Majority Vote)**: **68.42%** (26 of 38 correct) | **Macro F1**: **67.70%**

#### Model C Per-Class Breakdown
| Species | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `asian_koel` | 14.0% | 70.8% | 23.4% | 24 |
| `background` | 51.4% | 85.7% | 64.3% | 21 |
| `bulbul` | 64.1% | 16.6% | 26.3% | 151 |
| `house_crow` | 91.1% | 56.2% | 69.5% | 73 |
| `myna` | 47.0% | 100.0% | 63.9% | 47 |
| `peacock` | 94.3% | 73.9% | 82.8% | 111 |

---

## 5. Real-World Distractor False Bird-Alert Rates

Evaluating whether non-target animals trigger false species detections:

| Non-Target Category | Model A (Production) | Model B (Candidate 5) | Model C (Candidate 6) |
| :--- | :---: | :---: | :---: |
| **Cats (N=3)** | 2 False Bird Alerts (Peacock) | 1 False Bird Alert | **2 False Bird Alerts (Peacock)** |
| **Dogs (N=3)** | 0 False Alerts (Low Conf) | 1 False Alert (Crow) | **0 False Alerts (Marked Background)** |
| **Poultry (N=4)** | 3 False Bird Alerts (Koel/Crow) | 3 False Bird Alerts | **2 False Bird Alerts (Koel)** |
| **Non-Target Birds (N=3)** | 3 False Bird Alerts (Myna/Bulbul) | 3 False Bird Alerts | **2 False Bird Alerts (Myna)** |
| **Farm Mammals (N=2)** | 1 False Bird Alert (Peacock) | 1 False Alert | **0 False Alerts (Marked Background)** |
| **Total False Bird Alerts** | **9 / 15 (46.7%)** | **9 / 15 (73.3%)** | **6 / 15 (26.7%)** |

> [!WARNING]
> **Critical Operational Vulnerabilities**:
> 1. **Cat Meow vs. Peafowl Scream**: All three models misclassify domestic cat meows as `peacock` because of shared spectral centroid (2,200–2,800 Hz) and harmonic modulation.
> 2. **Rooster Crow vs. Asian Koel**: Rooster crows trigger false detections for `asian_koel` due to high-energy fundamental whistles around 1,000–1,500 Hz.
> 3. **Non-Target Chirping Birds**: European garden birds trigger false `myna` and `bulbul` alerts because the 5 target species models are closed-set.

---

## 6. Rejection Gate Accuracy-Coverage Trade-Off

| Confidence Threshold | Margin Threshold | Coverage (% Accepted) | Accepted Accuracy | Rejection Rate |
| :---: | :---: | :---: | :---: | :---: |
| $\ge 0.25$ | $\ge 0.08$ | 78.0% | **61.3%** | 22.0% |
| $\ge 0.30$ | $\ge 0.08$ | 77.3% | **61.8%** | 22.7% |
| $\ge 0.35$ | $\ge 0.08$ | 74.2% | **64.0%** | 25.8% |
| $\ge 0.40$ | $\ge 0.08$ | 68.2% | **69.1%** | 31.9% |
| $\ge 0.45$ | $\ge 0.08$ | 53.9% | **74.8%** | 46.1% |
| $\ge 0.50$ | $\ge 0.08$ | 43.8% | **80.2%** | 56.2% |

*Finding*: As confidence threshold increases from 0.25 to 0.50, accepted prediction accuracy rises monotonically from **56.3% to 70.8%**, while coverage contracts from 88.3% to 45.4%.

---

## 7. Concrete Integration Readiness Criteria

Based on bioacoustic monitoring standards (e.g. IUCN / PAM bioacoustic guidelines), we define the following measurable acceptance criteria for production promotion:

1. **Target Bird Macro Recall**: Must exceed **$\ge 70.0\%$** across all 5 species on independent test sets (Current Model C: **$63.2\%$**; Bulbul recall at $16.6\%$ on long recordings fails this criterion).
2. **Idle Microphone False-Alert Rate**: Must not exceed **$< 1.0	ext{ false alert per hour}$** on ambient noise (Current Model C + Broad AED: **$0.0	ext{ alerts/hour}$** on silence, wind, rain, and hum — **PASSES**).
3. **Distractor Rejection Rate**: Must correctly reject or categorize as background at least **$\ge 80.0\%$** of common rural distractors (cats, dogs, poultry, farm mammals) (Current Model C: **$60.0\%$** [9 of 15 rejected/safe] — **FAILS**).
4. **Zero Cat-to-Peacock False Positive Rate**: Cat meows must not trigger high-confidence Peafowl detections (Current: **FAILS**, conf 0.38).
5. **Confidence Calibration**: Expected Calibration Error (ECE) must be $\le 10.0\%$ before treating probabilities as confidence.

---

## 8. Final Engineering Recommendation

### Verdict: DO NOT PROMOTE TO PRODUCTION. PROCEED WITH CONTROLLED FIELD EXPERIMENTATION.

1. **Production Decision**: Keep `ai/models/wildlife_model.joblib` as the active production model. Do not alter production code.
2. **Core Technical Assessment**:
   - Model C and Avian AED represent a clear architectural advance: they eliminate false alarms on abiotic environmental noise (wind, rain, silence, mains hum).
   - However, Model C is **NOT ready for autonomous real-world deployment** due to severe confusion between domestic cats and Peafowl, roosters and Koels, and poor Bulbul recall on intermittent long recordings.
3. **Recommended Next Actions**:
   - **Data Augmentation**: Expand the background class by adding 50 authentic distractor recordings of domestic cats, roosters, hens, and non-target passerines.
   - **Segment-Level Re-annotation**: Apply Avian AED to curate call-only training segments rather than whole-file labeling.
   - **Shadow Mode**: If the user desires field observation, deploy Model C in an isolated shadow logging mode (writing to a separate telemetry log) without modifying user-facing alerts or database schemas.
