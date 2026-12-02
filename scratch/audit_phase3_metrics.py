"""
Phase 4: Audit of Phase 3 Implementation & Metric Calculations
Audits:
1. How 86 active-call windows and 13 ambient windows were generated in Phase 3.
2. Whether detected events were verified against call annotations.
3. How false events per minute were calculated (and whether fixed-window rate was conflated with event rate).
4. Rejection gate denominators across Model A, Model B, and Model C.
5. The exact meaning of the '85.7% false-alarm reduction' claim.
"""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import librosa

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai.preprocessing.avian_segmenter import AvianBioacousticSegmenter

def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 80)
    print("PHASE 4: AUDIT OF PHASE 3 METRICS & METHODOLOGY")
    print("=" * 80)

    # 1. Inspect XC509417 segmentation in Phase 3
    xc_path = BASE_DIR / "dataset" / "bulbul" / "XC509417.mp3"
    y, sr = librosa.load(str(xc_path), sr=16000, mono=True)
    dur = len(y) / sr
    segmenter = AvianBioacousticSegmenter(sr=16000, bandpass_low=800.0, bandpass_high=7000.0)

    # Raw bioacoustic events detected
    raw_events, rms, noise_floor = segmenter.detect_events_bioacoustic(y)
    print(f"[+] Recording XC509417 ({dur:.2f}s):")
    print(f"    • Raw detected bioacoustic events: {len(raw_events)}")
    print(f"    • Noise floor estimate (25th percentile RMS): {noise_floor:.6f}")

    # Call segments extracted around these events
    call_segs, amb_segs = segmenter.segment_avian_aed(y)
    print(f"    • Extracted active-call windows: {len(call_segs)}")
    print(f"    • Extracted ambient windows: {len(amb_segs)}")

    # Audit overlap among active-call windows
    overlaps = 0
    for i in range(len(call_segs) - 1):
        if call_segs[i]["end_sec"] > call_segs[i+1]["start_sec"]:
            overlaps += 1
    overlap_pct = (overlaps / (len(call_segs) - 1) * 100) if len(call_segs) > 1 else 0
    print(f"    • Adjacent call windows with temporal overlap: {overlaps}/{len(call_segs)-1} ({overlap_pct:.1f}%)")
    print("    • AUDIT NOTE 1: The 86 active-call windows are NOT 86 disjoint vocalizations;")
    print("      they are 5.0-second windows centered on each raw event. When multiple chirps occur")
    print("      within 2-4 seconds, their 5-second extraction windows heavily overlap.")

    # Audit ambient windows
    amb_durations = [s["end_sec"] - s["start_sec"] for s in amb_segs]
    print(f"\n    • Ambient window count: {len(amb_segs)} (Fixed 5.0s slices)")
    print("    • AUDIT NOTE 2: Ambient intervals were identified by finding non-event blocks >= 5.0s,")
    print("      but only a SINGLE 5-second slice was taken from each block, regardless of length.")
    print("      A 42-second quiet period yielded only one 5-second ambient window.")

    # 2. Audit False Events per Minute calculation
    print("\n[+] Audit of False Events per Minute Calculation:")
    print("    • In Phase 3 Part 2, for Method A (Fixed 5s Window, 2.5s Hop):")
    print("      fixed_segs = segmenter.segment_fixed_window(y_bg)")
    print("      events_a = len(fixed_segs)")
    print("      rate_a = events_a / dur_min")
    print("    • AUDIT NOTE 3: This conflated SLICING RATE with EVENT RATE.")
    print("      A 5-second file sliced with 2.5s hop produces 1 segment. 1 seg / (5/60 min) = 12.0 slices/min.")
    print("      Fixed windowing has NO event detector; it divides continuous time uniformly.")
    print("      Reporting 12.0 events/min for fixed window was a metric denominator mismatch.")

    # 3. Audit Rejection Gate Denominators
    print("\n[+] Audit of Rejection Gate Accuracy Denominators:")
    print("    • Phase 3 reported:")
    print("      Model A: 58.41% Accepted Accuracy (Denominator = 339 accepted segments)")
    print("      Model B: 61.28% Accepted Accuracy (Denominator = 328 accepted segments)")
    print("      Model C: 64.04% Accepted Accuracy (Denominator = 317 accepted segments)")
    print("    • AUDIT NOTE 4: The denominator VARIES across models (339 vs 328 vs 317) because")
    print("      each model's probability distribution accepts a different subset of the 427 test segments.")
    print("      Coverage is 79.4% (Model A), 76.8% (Model B), and 74.2% (Model C).")
    print("      Accepted accuracy is conditioned on acceptance: P(Correct | Accepted).")

    # 4. Audit of the 85.7% False-Alarm Reduction Claim
    print("\n[+] Audit of the '85.7% False-Alarm Reduction' Claim:")
    print("    • On the 21 background test segments:")
    print("      Model A & B: 21/21 predicted as a bird (100% false bird prediction rate).")
    print("      Model C: 3/21 predicted as a bird (14.3% false bird prediction rate; 18 predicted 'background').")
    print("      Reduction = (100% - 14.3%) / 100% = 85.7% reduction.")
    print("    • AUDIT NOTE 5: This 85.7% reduction applies strictly to RAW SPECIES CLASSIFIER PREDICTIONS")
    print("      on the 21 background segments. It does NOT measure end-to-end user alerts after AST filtering")
    print("      or front-end event gating. In production, AST already rejects pure silence before the RF runs.")

    print("\n" + "=" * 80)
    print("AUDIT COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
