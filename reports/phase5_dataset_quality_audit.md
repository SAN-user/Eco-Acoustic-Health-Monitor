# EAHM — Phase 5 Dataset Quality Audit Report

**Date**: October 19, 2026  
**Auditor**: Senior ML Engineer (Bioacoustics & Dataset Quality Lead)  
**Target Codebase**: Eco-Acoustic Health Monitor (EAHM)  
**Safety Protocol**: **Production assets and original datasets remain 100% untouched.**

---

## 1. Executive Summary & Audit Purpose

Phase 4 revealed two major operational failure modes in the 6-class candidate pipeline:
1. **Red-vented Bulbul Recall Suppression**: Bulbul test recall was only 16.6% due to ambient soundscape dominance in long recording `XC509417`.
2. **Real-World Distractor Vulnerability**: Domestic cats triggered false Peafowl alarms (cat meow acoustics mimic peafowl shrieks), and poultry triggered false Asian Koel alarms.

This Phase 5 audit investigates the root cause of these issues in the training dataset labels and feature extraction pipeline, and establishes a scientifically sound methodology for call-level training and distractor integration.

---

## 2. Audit of the Five-Class Bird Dataset

### 2.1 Duration Disparity and Label Noise
An automated audit of all 150 Xeno-Canto bird recordings (30 per species) revealed extreme duration variance:

| Species | Total Recordings | Min Duration | Median Duration | Mean Duration | Max Duration | Recordings > 60s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Asian Koel** | 30 | 4.38s | 20.68s | 36.28s | 199.11s | 5 |
| **Red-vented Bulbul** | 30 | 8.98s | 23.58s | 36.39s | **326.44s** | 3 |
| **House Crow** | 30 | 4.48s | 22.74s | 23.53s | 75.91s | 2 |
| **Hill Myna** | 30 | 9.03s | 36.06s | 48.30s | 170.62s | 10 |
| **Indian Peafowl** | 30 | 2.73s | 19.65s | 42.19s | 138.26s | 8 |
| **Total** | **150** | | | | | **28** |

### 2.2 Forensic Analysis of Red-vented Bulbul Training Audio
Inspecting the 30 Bulbul recordings revealed a critical dichotomy:

1. **High-Density Calling Recordings (N=10)**:
   * Recordings such as `XC1103797` (11.5s, 98.7% active call fraction), `XC1103798` (20.8s, 94.0% active), `XC1103800` (12.4s, 90.7% active), and `XC1107306` (22.4s, 82.4% active) feature loud, continuous, high-energy vocalizations (RMS > 0.08, peak > 0.8).
2. **Low-Density / Ambient Soundscape Recordings (N=8)**:
   * Recordings such as `XC1135925` (20.2s, file RMS 0.010, **0.0% active calling fraction**), `XC1030847` (12.2s, 2.9% active), `XC876447` (43.4s, 2.8% active), `XC1155858` (81.3s, 8.5% active, generating 31 training segments), and `XC1135926` (61.0s, 10.2% active, generating 23 training segments).
3. **The Label Poisoning Mechanism**:
   * Fixed-window segmentation without activity verification blindly sliced `XC1155858`, `XC1135926`, and `XC1135925` into **over 60 training segments** containing only quiet background rustle, wind, and microphone self-noise.
   * Because the entire file was labeled `bulbul`, the Random Forest learned that **ambient quiet noise with spectral centroid ~2,200 Hz is `bulbul`**.
   * Consequently, when presented with ambient quiet sections in other recordings, the model either predicted `bulbul` with low confidence or confused it with other ambient birds (Asian Koel and Hill Myna).

---

## 3. Distractor Dataset Audit & Split Discipline

In Phase 4, 15 authentic distractor recordings were downloaded from ESC-50 / Freesound (CC-BY 3.0). To enable Model D to learn the decision boundary between target birds and distractors **without data leakage**, we partition the distractors as follows:

| Category | Total Available | Training Split (Added to `background`) | Held-Out Test Split (Strictly Reserved) |
| :--- | :---: | :--- | :--- |
| **Domestic Cats** | 3 | 2 recordings (`47819`, `56380`) | **1 recording (`34094`)** — The exact recording that caused Peafowl false alarms in Phase 4 |
| **Domestic Dogs** | 3 | 2 recordings (`110389`, `30226`) | **1 recording (`100032`)** |
| **Poultry (Roosters & Hens)** | 4 | 2 recordings (Rooster `27724`, Hen `18074`) | **2 recordings (Rooster `26806`, Hen `31251`)** |
| **Non-Target Chirping Birds** | 3 | 2 recordings (`34495`, `34497`) | **1 recording (`100038`)** |
| **Farm Mammals (Cow, Sheep)**| 2 | 1 recording (Cow `16568`) | **1 recording (Sheep `121951`)** |
| **Total** | **15** | **9 Training Recordings** | **6 Held-Out Evaluation Recordings** |

### Anti-Leakage Guarantee:
* Each recording ID exists in **either training or testing, never both**.
* Zero takes or overlapping frames from any test distractor appear in the training set.

---

## 4. Call-Level Feature Extraction Strategy

To eliminate label noise without discarding genuine difficult recordings:
1. **Target Bird Training**:
   * For all training bird recordings, apply Avian AED to detect vocalization bursts.
   * Windows with confirmed avian energy (local SNR $\ge +6\text{ dB}$, RMS $\ge 0.020$) are retained with the target species label.
   * Ambient quiet windows ($\ge 5\text{s}$ quiet intervals with RMS $< 0.015$) from bird recordings are **NOT** labeled as the bird species. They are re-assigned to the `background` class as authentic habitat soundscapes.
2. **Target Bird Testing**:
   * The 38 held-out test recordings (including `XC509417`) remain **100% UNCHANGED** to guarantee an apples-to-apples benchmark against Models A, B, and C.
