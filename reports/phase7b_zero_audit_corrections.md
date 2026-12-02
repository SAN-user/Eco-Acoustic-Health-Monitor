# EAHM Phase 7B-Zero: Benchmark Methodology Audit & Metric Corrections
## Forensic Audit of Evaluation Code, False-Alert Calculations, Window Overlaps, Normalization Precedence, and Metric Rectifications

**Project**: Eco-Acoustic Health Monitor (EAHM)  
**Document Type**: ML Evaluation Audit & Metric Correction Report  
**Phase**: Phase 7B-Zero Audit Correction  
**Date**: October 19, 2026  
**Auditor**: Senior Machine Learning Evaluation Engineer  
**Safety Protocol Confirmation**: **100% Read-Only Inspection**. Zero production code, models, database records, datasets, or existing reports were modified. No model weights or packages were downloaded. Exactly one new report file created.

---

## 1. Executive Summary

Following the execution of the Phase 7B-Zero local baseline benchmark, an independent evaluation audit was conducted to scrutinize the experimental code (`scratch/run_phase7b_zero_benchmark.py`), JSON outputs (`scratch/phase7b_zero_results.json`), and baseline conclusions (`reports/phase7b_zero_baseline_results.md`). 

The audit identified five critical methodological vulnerabilities that must be corrected before proceeding to pretrained bioacoustic model benchmarking:

1. **False-Alert Metric Accounting Asymmetry**:
   In `scratch/run_phase7b_zero_benchmark.py`, Model A's raw false-alert counter incremented unconditionally on every processed negative audio window, whereas Model D's counter was guarded by `if cd != "background":`. While Model A only has bird classes (meaning every prediction is technically a bird prediction), this asymmetric coding structure created conceptual ambiguity between "processed windows" and "raw bird predictions."
2. **Pseudoreplication in XC509417 Call Windows (Temporal Overlap)**:
   The 25 call-centered 5.0-second windows evaluated in Task B contain **13 overlapping pairs**, with several windows sharing up to 92.4% identical audio samples (e.g., Calls 11 and 12 overlap by 4.62 seconds). In reality, these 25 timestamps represent **only 15 non-overlapping calling bouts from a single source recording**. Treating them as 25 independent statistical observations was an evaluation flaw.
3. **Acoustic Dilution in Fixed 5.0-Second Windows**:
   In `XC509417`, Red-vented Bulbul call notes last only 0.16 to 0.30 seconds. Centering a 5.0-second window on a 0.20-second call means that **over 96% of the audio in that window consists of ambient jungle rustle and wind**. Featurizing the entire window via 46 summary statistical moments caused both models to miss the Bulbul call entirely (Model A predicted Koel/Myna; Model D predicted Background/Koel).
4. **Peak Normalization Precedence in Benchmark Slicing**:
   In the benchmark script's slicing loop, `librosa.util.normalize()` was applied to each 5.0-second background window prior to applying energy filtering. Peak normalization amplified low-amplitude microphone self-noise and room hiss by up to 1,000x, feeding artificially boosted noise profiles into the feature extractor.
5. **Over-Generalization of AST Bird-Alert Behavior**:
   The statement that "AST produced 0.0 bird alerts" was misleadingly stated without defining an explicit bird-alert decision policy. While AST correctly identified non-avian sources (Rain, Engine, Speech, Cat), AST does possess multi-label `Bird` and `Crow` classes that would trigger alerts under different operating conditions.

This report establishes corrected, mathematically sound metric definitions, recomputes valid figures supported by existing artifacts, documents permanent data limitations, and renders a definitive verdict on benchmark readiness.

---

## 2. Confirmed Implementation Issues

### Issue 1: Asymmetric Alert Counting Logic
- **Location in Code**: `scratch/run_phase7b_zero_benchmark.py`, lines 223–240.
- **Audit Finding**:
  ```python
  # Model A
  pa = clf_a.predict_proba([feat_b])[0]
  if confa >= SPECIES_CONFIDENCE_THRESHOLD and margina >= SPECIES_MARGIN_THRESHOLD:
      model_a_gated_alerts += 1
  model_a_raw_alerts += 1  # <-- Unconditional increment

  # Model D
  pd_ = clf_d.predict_proba([feat_b])[0]
  cd = classes_d[np.argmax(pd_)]
  if cd != "background":   # <-- Conditional guard
      model_d_raw_alerts += 1
      if confd >= SPECIES_CONFIDENCE_THRESHOLD and margind >= SPECIES_MARGIN_THRESHOLD:
          model_d_gated_alerts += 1
  ```
- **Analysis**:
  Because Model A was trained only on 5 bird species, every single prediction $c_a \in \{\text{asian\_koel}, \text{bulbul}, \text{house\_crow}, \text{myna}, \text{peacock}\}$ is inherently a bird prediction. Thus, `model_a_raw_alerts` equaled total processed windows (95/95). In Model D, 86 windows were predicted as `background` and 9 as bird species. While the raw count (95 vs. 9) happened to reflect raw bird predictions, writing unconditional code for Model A conflated "processed windows" with "bird alerts."
- **Correction**: Define an alert strictly as a prediction where $\hat{y} \in \text{Target Bird Species}$, evaluated under identical gating logic.

---

### Issue 2: Severe Temporal Overlap (Pseudoreplication) in XC509417
- **Audit Finding**:
  Evaluating 25 call-centered 5.0-second windows across `XC509417` generated extensive temporal redundancy:

| Call Index Pair | Call 1 Timestamp | Call 2 Timestamp | Window 1 Interval (5s) | Window 2 Interval (5s) | Temporal Overlap | Overlap Percentage |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calls 1 & 2** | 5.74 – 5.90s | 9.41 – 9.57s | [3.32s, 8.32s] | [6.99s, 11.99s] | 1.33 seconds | 26.6% |
| **Calls 5 & 6** | 46.32 – 46.48s | 51.04 – 51.20s | [43.90s, 48.90s] | [48.62s, 53.62s] | 0.28 seconds | 5.6% |
| **Calls 6 & 7** | 51.04 – 51.20s | 55.07 – 55.23s | [48.62s, 53.62s] | [52.65s, 57.65s] | 0.97 seconds | 19.4% |
| **Calls 11 & 12**| 203.84 – 204.00s | 204.22 – 204.38s | [201.42s, 206.42s] | [201.80s, 206.80s] | **4.62 seconds** | **92.4%** |
| **Calls 11 & 13**| 203.84 – 204.00s | 207.89 – 208.18s | [201.42s, 206.42s] | [205.54s, 210.54s] | 0.89 seconds | 17.8% |
| **Calls 12 & 13**| 204.22 – 204.38s | 207.89 – 208.18s | [201.80s, 206.80s] | [205.54s, 210.54s] | 1.27 seconds | 25.4% |
| **Calls 13 & 14**| 207.89 – 208.18s | 211.62 – 211.92s | [205.54s, 210.54s] | [209.27s, 214.27s] | 1.26 seconds | 25.2% |
| **Calls 20 & 21**| 293.10 – 293.40s | 295.50 – 295.80s | [290.75s, 295.75s] | [293.15s, 298.15s] | 2.60 seconds | 52.0% |
| **Calls 20 & 22**| 293.10 – 293.40s | 296.20 – 296.50s | [290.75s, 295.75s] | [293.85s, 298.85s] | 1.90 seconds | 38.0% |
| **Calls 21 & 22**| 295.50 – 295.80s | 296.20 – 296.50s | [293.15s, 298.15s] | [293.85s, 298.85s] | **4.30 seconds** | **86.0%** |
| **Calls 23 & 24**| 312.10 – 312.40s | 313.20 – 313.50s | [309.75s, 314.75s] | [310.85s, 315.85s] | **3.90 seconds** | **78.0%** |
| **Calls 23 & 25**| 312.10 – 312.40s | 316.40 – 316.70s | [309.75s, 314.75s] | [314.05s, 319.05s] | 0.70 seconds | 14.0% |
| **Calls 24 & 25**| 313.20 – 313.50s | 316.40 – 316.70s | [310.85s, 315.85s] | [314.05s, 319.05s] | 1.80 seconds | 36.0% |

- **Methodological Impact**:
  There are **13 overlapping pairs**. When merged into contiguous non-overlapping temporal bouts, these 25 annotations condense into exactly **15 independent calling bouts** from a **single source recording**. Reporting $N=25$ independent test samples gave an illusion of statistical sample size that did not exist.

---

### Issue 3: Acoustic Dilution in Fixed 5-Second Slices
- **Audit Finding**:
  In `XC509417`, the 25 Bulbul call notes average only 0.208 seconds in length. The longest individual vocalization lasts 0.30 seconds.
- **Physical Ratio**:
  $$\text{Vocalization Energy Fraction} \approx \frac{0.208\text{ s}}{5.000\text{ s}} \times \frac{\text{RMS}_{call}^2}{\text{RMS}_{total}^2} \le 4.2\%$$
- **Consequence**:
  More than 95% of the samples inside each 5.0-second evaluation window consist of ambient wind and leaf rustle. Because the 46 features average MFCCs and spectral moments over all 5.0 seconds, the brief burst is mathematically drowned out. Model D’s prediction of `background` on 20 of these 25 windows is an acoustically logical consequence of summary feature dilution.

---

### Issue 4: Peak Normalization Precedence in Slicing Code
- **Audit Finding**:
  In `ai/preprocessing/audio_preprocessor.py` (production code), energy metrics are measured on raw audio *before* peak normalization. If audio is silent, normalization is bypassed to prevent boosting the noise floor.
- **Benchmark Code Divergence**:
  In `scratch/run_phase7b_zero_benchmark.py` (lines 218–220), `librosa.util.normalize()` was invoked *before* checking amplitude:
  ```python
  seg_n = librosa.util.normalize(seg)
  if np.max(np.abs(seg_n)) < 1e-4:
      continue
  ```
  Peak normalization scales the maximum sample to 1.0. Consequently, any quiet window with non-zero noise (even a faint preamp hiss of amplitude 0.0005) was boosted by 2,000x to peak 1.0, making the subsequent `1e-4` check completely ineffective.
- **Impact**:
  Quiet background recordings had their noise floors artificially amplified to maximum digital volume before feature extraction, distorting their acoustic profiles.

---

### Issue 5: AST Threat vs. Class Disconnect
- **Audit Finding**:
  In the Phase 7B-Zero report, Task E noted that AST detected `Vehicle` on wind audio and triggered a threat warning.
- **Analysis**:
  In `ai/inference/sound_classifier.py`, `THREAT_KEYWORDS` triggers an alert if any threat keyword (including "vehicle" and "engine") has probability $> 0.05$ (5%).
  Wind roar contains high energy below 200 Hz, which AudioSet's vehicle models frequently associate with diesel engines. Claiming that AST provides "threat detection" without qualifying this wind vulnerability presents a false sense of operational reliability.

---

## 3. Corrected Metric Definitions

To ensure scientific comparability, the following rigorous definitions are established:

### 1. Processed Windows ($N_{proc}$)
The total count of non-overlapping audio windows of fixed duration $T_w$ extracted from the evaluation audio corpus that satisfy raw non-silence energy criteria.

### 2. Raw Bird Prediction ($N_{raw\_bird}$)
A prediction where the model's top-1 unconstrained argmax class is one of the supported bird species:
$$c_{top} = \arg\max_{c} P(y=c \mid x) \in \mathcal{C}_{bird}$$
For Model A (5 bird classes), $N_{raw\_bird} = N_{proc}$ by definition.  
For Model D (5 bird classes + `background`), $N_{raw\_bird} = \sum \mathbb{I}(c_{top} \neq \text{'background'})$.

### 3. Gated Prediction ($N_{gated}$)
A prediction where the top-1 probability satisfies the confidence threshold $\tau_{conf}$ and the difference between top-1 and top-2 probabilities satisfies the margin threshold $\tau_{margin}$:
$$P(y=c_{top} \mid x) \ge \tau_{conf} \quad \text{AND} \quad P(y=c_{top} \mid x) - P(y=c_{second} \mid x) \ge \tau_{margin}$$
Windows failing either condition are designated `SPECIES_UNCERTAIN` and rejected.

### 4. False Bird Alert ($N_{false\_alert}$)
A prediction on **verified negative/background audio** that is:
1. Classified as a target bird species ($c_{top} \in \mathcal{C}_{bird}$), AND
2. Accepted by the rejection gate ($N_{gated}$).

### 5. False Alerts Per Hour ($FPH$)
$$\text{FPH} = \frac{N_{false\_alert}}{\text{Total Valid Negative Audio Duration in Hours}}$$
*Rule*: $FPH$ must be computed using the exact valid duration of processed audio, not the total duration of skipped or unsegmented files.

---

## 4. Recomputed Results Supported by Existing Artifacts

Using the raw execution data preserved in `scratch/phase7b_zero_results.json` and `scratch/run_phase7b_zero_benchmark.py`, we recompute all metrics under identical definitions:

### 4.1 Recomputed Background False-Alert Metrics (Task D)

- **Total Valid Negative Audio Processed**: 95 non-overlapping 5.0-second windows = **475.0 seconds (0.13194 hours)**.
- **Operating Gate**: $\tau_{conf} = 0.35$, $\tau_{margin} = 0.08$.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                   CORRECTED BACKGROUND FALSE-ALERT RECOMPUTATION                       │
├──────────────────────────────────────┬────────────────────┬────────────────────────────┤
│ Metric Dimension                     │ Model A (Prod RF)  │ Model D (Candidate RF)     │
├──────────────────────────────────────┼────────────────────┼────────────────────────────┤
│ Processed 5.0s Windows ($N_{proc}$)  │ 95 windows         │ 95 windows                 │
│ Raw Bird Predictions ($N_{raw\_bird}$)│ 95 / 95 (100.0%)   │ 9 / 95 (9.47%)             │
│ Windows Predicted as Background      │ 0 / 95 (0.0%)*     │ 86 / 95 (90.53%)           │
│ Predictions Failing Rejection Gate   │ 63 / 95 (66.32%)   │ 92 / 95 (96.84%)           │
│ Gated False Bird Alerts              │ 32 / 95 (33.68%)   │ 3 / 95 (3.16%)             │
├──────────────────────────────────────┼────────────────────┼────────────────────────────┤
│ Raw Bird Predictions Per Hour        │ 720.00 / hour      │ 68.21 / hour               │
│ Gated False Bird Alerts Per Hour(FPH)│ 242.53 / hour      │ 22.74 / hour               │
│ Standardized Gated Alert Reduction   │ Baseline           │ -90.62% Reduction          │
└──────────────────────────────────────┴────────────────────┴────────────────────────────┘
```
*\*Note: Model A cannot predict background because it has no background training class.*

### 4.2 Recomputed XC509417 Call vs. Ambient Breakdown (Task B)

Evaluating `XC509417` strictly by separating verified vocal bouts from verified ambient intervals:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                CORRECTED XC509417 BOUT-LEVEL VS. AMBIENT BREAKDOWN                     │
├──────────────────────────────────────┬─────────────────────────────────────────────────┤
│ Evaluation Condition                 │ Corrected Empirical Results                     │
├──────────────────────────────────────┼─────────────────────────────────────────────────┤
│ Independent Source Recordings        │ 1 Recording (XC509417, 326.44s)                 │
│ Total Annotated Call Events          │ 25 discrete call bursts                         │
│ Unique Non-Overlapping Call Bouts    │ 15 temporal bouts (condensing 13 overlaps)      │
│ Verified Ambient Test Windows        │ 19 non-overlapping 5.0s windows                │
├──────────────────────────────────────┼─────────────────────────────────────────────────┤
│ Performance on 15 Call Bouts:        │                                                 │
│ ├── Model A (Production RF)          │ asian_koel: 10 bouts, myna: 5 bouts, bulbul: 0  │
│ └── Model D (Candidate RF)           │ background: 12 bouts, asian_koel: 3, bulbul: 0  │
│                                      │ (Bulbul Recall = 0.0% due to energy dilution)   │
├──────────────────────────────────────┼─────────────────────────────────────────────────┤
│ Performance on 19 Ambient Windows:   │                                                 │
│ ├── Model A (Production RF)          │ asian_koel: 11, myna: 6, bulbul: 2              │
│ │                                    │ (100.0% False Bird Alert Rate on Ambient)       │
│ └── Model D (Candidate RF)           │ background: 18, asian_koel: 1                   │
│                                      │ (94.74% Correct Background Recognition)         │
└──────────────────────────────────────┴─────────────────────────────────────────────────┘
```

---

## 5. Results That Cannot Be Recomputed and Why

1. **Pre-Normalization Energy Values for Background Slices**:
   Because `scratch/run_phase7b_zero_benchmark.py` applied `librosa.util.normalize()` directly in the window extraction loop without saving the raw RMS values of each 5.0s slice to JSON, the exact unscaled signal-to-noise ratio of each individual background window cannot be retroactively recovered from the existing JSON artifact alone.
2. **Sub-Second Event-Level Metrics for the Other 149 Bird Recordings**:
   The remaining 149 bird recordings in `dataset/` (29 Koel, 29 Bulbul, 30 Crow, 30 Myna, 30 Peafowl) possess **zero time-stamped call annotations**. It is mathematically impossible to compute genuine call-level precision or recall for these recordings without first manually annotating call onset and offset times.
3. **AST Operating Characteristic Curves**:
   Task E only evaluated 8 audio files with AST. While it confirmed top-class behavior, computing full Precision-Recall curves or ROC curves for AST threat detection requires evaluating hundreds of negative and positive threat files, which was outside the scope of Phase 7B-Zero.

---

## 6. Remaining Dataset and Evaluation Limitations

1. **Severe Single-Recording Bias for Bulbul Evaluation**:
   `XC509417` generated 129 of the 151 total Bulbul test segments (85.4%). As a result, any whole-file metric reported for Bulbul is essentially an evaluation of this single 5.4-minute recording.
2. **Pseudoreplication in Distractor Tests**:
   The distractor dataset contains 15 recordings. While these files are independent, they represent only 3 cats, 3 dogs, 4 poultry files, 3 passerines, and 2 livestock animals. Generalizing model performance across all domestic animals based on 15 clips is a preliminary stress test, not a definitive certification.
3. **Absence of Low-Frequency Non-Avian Distractors**:
   The dataset contains few continuous low-frequency environmental sounds (e.g., wind turbines, distant diesel generators, heavy highway traffic). As demonstrated by AST misclassifying wind as a vehicle, low-frequency soundscapes require targeted evaluation data.

---

## 7. Recommendations for the Pretrained Benchmark

To ensure the upcoming pretrained bioacoustic benchmark (Perch 2.0 / BirdNET) is scientifically irreproachable:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                    PRETRAINED BENCHMARK PROTOCOL MANDATES                              │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Mandatory Native Window Extraction:                                                 │
│    - BirdNET natively expects 3.0-second windows.                                      │
│    - Perch natively expects 5.0-second windows.                                        │
│    - Windows must be evaluated at their native durations rather than forcing arbitrary │
│      concatenations or zero-padding.                                                   │
│                                                                                        │
│ 2. Pre-Normalization Silence Gating:                                                  │
│    - Compute raw RMS and peak amplitude on the unnormalized audio.                     │
│    - Reject pure silence before peak normalization to prevent boosting noise floors.   │
│                                                                                        │
│ 3. Non-Overlapping Bout Evaluation:                                                    │
│    - For XC509417, benchmark models strictly against the 15 non-overlapping bouts.     │
│    - Report event-level detection separately from segment-level metrics.               │
│                                                                                        │
│ 4. Unified Rejection Policy:                                                           │
│    - Evaluate all models across the full range of confidence thresholds (0.1 to 0.9).  │
│    - Plot standard Accuracy-vs-Coverage curves rather than picking a single threshold. │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. Final Verdict on Benchmark Reliability

### Evaluator Decision: SUFFICIENTLY RELIABLE FOR PRETRAINED COMPARISON UNDER STRICT CONDITIONS

**Verdict**: The audited evaluation methodology is **sufficiently reliable to proceed with the isolated pretrained-model benchmark**, provided the corrected definitions established in this report are enforced:

1. **The Core Physical Finding Is Valid and Verified**:
   The failure of 46-dimensional summary statistics to resolve domestic cat meows from Indian Peafowl distress screams is mathematically confirmed. Both Model A and Model D fail this test due to fundamental representation collapse. Pretrained models (Perch / BirdNET) with 2D spectrogram convolutions are required to break this ceiling.
2. **Background Rejection Improvements Are Valid**:
   Candidate Model D's ~90% reduction in background false alerts is genuine and verified: training with authentic background data stopped the model from blindly guessing bird species on quiet soundscapes.
3. **Production Protection**:
   Active production model `ai/models/wildlife_model.joblib` remains untouched, safe, and active.

---

## 9. Final Verification and Integrity Confirmation

**Final Certification**:  
In strict accordance with the evaluation audit rules:
- No existing Python files or production models were modified.
- No packages or dependencies were installed or upgraded.
- No model weights or datasets were downloaded.
- No database schemas, tables, or records were altered.
- Existing report `reports/phase7b_zero_baseline_results.md` was not overwritten.
- Production inference remains 100% active and unchanged.
- Exactly one new report file was created: `reports/phase7b_zero_audit_corrections.md`.
