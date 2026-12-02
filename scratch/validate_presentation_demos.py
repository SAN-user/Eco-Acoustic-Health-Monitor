"""
EAHM Presentation Demo Validation Script
Tests 3 audio samples through the exact production inference pipeline:
1. Silent or near-silent audio sample
2. Non-target / background sample (speech or traffic)
3. Known target-bird sample
"""

import time
import json
import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.preprocessing import preprocess_audio_pipeline
from ai.inference import run_ast_inference, run_wildlife_inference

def test_pipeline(file_path: str, label_category: str):
    p = Path(file_path).resolve()
    if not p.exists():
        return {
            "status": "ERROR_FILE_NOT_FOUND",
            "file_path": str(p)
        }
    
    t0 = time.time()
    # Step 1: Preprocessing
    t_prep_start = time.time()
    prep_data = preprocess_audio_pipeline(p, target_sr=16000)
    prep_latency = time.time() - t_prep_start

    # Step 2: AST Sound Classification
    t_ast_start = time.time()
    ast_results = run_ast_inference(prep_data, top_k=5)
    ast_latency = time.time() - t_ast_start

    # Step 3: Wildlife Classifier & Rejection Gating
    t_wildlife_start = time.time()
    wildlife_results = run_wildlife_inference(prep_data, ast_results=ast_results)
    wildlife_latency = time.time() - t_wildlife_start

    total_latency = time.time() - t0

    return {
        "status": "SUCCESS",
        "file_path": str(p),
        "filename": p.name,
        "category": label_category,
        "preprocessing": {
            "duration_sec": prep_data["duration"],
            "raw_rms": prep_data["raw_rms"],
            "peak_amplitude": prep_data["peak_amplitude"],
            "is_silent": prep_data["is_silent"],
            "prep_latency_sec": round(prep_latency, 3)
        },
        "ast_inference": {
            "predicted_class": ast_results["predicted_class"],
            "confidence": ast_results["confidence"],
            "confidence_pct": ast_results["confidence_pct"],
            "category": ast_results["category"],
            "top_5": [{"class": x["class"], "pct": x["pct"]} for x in ast_results["top_5_predictions"]],
            "threat_detected": ast_results["threat_status"]["has_threat"],
            "threat_title": ast_results["threat_status"]["status_title"],
            "ast_latency_sec": round(ast_latency, 3)
        },
        "wildlife_inference": {
            "result_state": wildlife_results["result_state"],
            "state_title": wildlife_results["state_title"],
            "predicted_species": wildlife_results["predicted_species"],
            "raw_species_key": wildlife_results["raw_species_key"],
            "confidence": wildlife_results["confidence"],
            "confidence_pct": wildlife_results["confidence_pct"],
            "margin": wildlife_results["margin"],
            "is_animal_detected": wildlife_results["is_animal_detected"],
            "is_species_confident": wildlife_results["is_species_confident"],
            "top_predictions": wildlife_results.get("top_predictions", [])[:3],
            "wildlife_latency_sec": round(wildlife_latency, 3)
        },
        "total_latency_sec": round(total_latency, 3)
    }

if __name__ == "__main__":
    test_files = [
        ("Silence / Near-Silence", "dataset/background/silence_digital_zero.wav"),
        ("Non-Target / Speech", "dataset/background/speech_kennysvoice_illusion.wav"),
        ("Non-Target / Traffic Engine", "dataset/background/engine_1-18527-A-44.wav"),
        ("Target Bird / House Crow", "dataset/house_crow/XC977432.mp3"),
        ("Target Bird / Indian Peafowl", "dataset/peacock/XC1004128.mp3"),
    ]

    all_results = []
    for cat, path in test_files:
        print(f"\n=======================================================")
        print(f"Testing: {cat} ({path})")
        res = test_pipeline(path, cat)
        all_results.append(res)
        print(json.dumps(res, indent=2))

    # Save validation results to scratch
    out_path = Path("scratch/presentation_demo_validation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full results to {out_path}")
