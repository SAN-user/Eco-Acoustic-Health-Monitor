"""
Eco-Acoustic Health Monitor - Wildlife Classifier & Ecosystem Assessment Engine
Performs real Librosa acoustic feature extraction, executes wildlife species prediction if a trained model exists,
or returns transparent real acoustic profiles when the model is untrained.
"""

import time
from pathlib import Path
from typing import Dict, Any, Union, Optional
import numpy as np

from ai.preprocessing import preprocess_audio_pipeline
from ai.models.wildlife_model import extract_acoustic_features, load_wildlife_model, MODEL_SAVE_PATH

# Human-readable species display names mapping
SPECIES_DISPLAY_NAMES = {
    "asian_koel": "Asian Koel",
    "bulbul": "Red-vented Bulbul",
    "house_crow": "House Crow",
    "myna": "Hill Myna",
    "peacock": "Indian Peafowl / Peacock",
}


# Result State Constants (Approved EAHM 5-State Distinction)
STATE_NO_AUDIO = "NO_AUDIO"
STATE_SILENCE = "SILENCE"
STATE_NO_ANIMAL = "NO_ANIMAL"
STATE_SPECIES_UNCERTAIN = "SPECIES_UNCERTAIN"
STATE_SPECIES_DETECTED = "SPECIES_DETECTED"

# Operating rejection thresholds (heuristic operating points; uncalibrated model scores)
SPECIES_CONFIDENCE_THRESHOLD = 0.35  # 35% ensemble probability (uniform baseline = 20%)
SPECIES_MARGIN_THRESHOLD = 0.08      # 8% minimum margin between top-1 and top-2 candidates

# AudioSet keywords associated with animal and wildlife vocalizations
ANIMAL_AUDIOSET_KEYWORDS = [
    "bird", "animal", "wildlife", "fowl", "rooster", "crow", "frog",
    "bark", "chirp", "tweet", "squawk", "caw", "hoot", "screech",
    "canidae", "carnivore", "pigeon", "dove", "gull", "owl", "passerine", "songbird"
]


def check_ast_animal_detection(ast_results: Optional[Dict[str, Any]]) -> Tuple[Optional[bool], str]:
    """
    Evaluates whether AST environmental sound classification detected an animal/wildlife sound.
    Returns (is_animal_detected, reason).
    """
    if not ast_results:
        return None, "AST results not provided for gating."

    top_class = str(ast_results.get("predicted_class", "")).lower()
    top_5 = ast_results.get("top_5_predictions", [])

    # Check if primary top prediction is animal/wildlife
    for kw in ANIMAL_AUDIOSET_KEYWORDS:
        if kw in top_class:
            return True, f"Primary soundscape event '{ast_results.get('predicted_class')}' indicates animal vocalization."

    # Check top-5 predictions with score >= 0.08 (8%)
    for pred in top_5:
        p_class = str(pred.get("class", "")).lower()
        p_score = float(pred.get("probability", 0.0))
        for kw in ANIMAL_AUDIOSET_KEYWORDS:
            if kw in p_class and p_score >= 0.08:
                return True, f"AST detected animal acoustic signature '{pred.get('class')}' with score {pred.get('pct', 0.0):.1f}%."

    # No animal keywords detected above threshold
    return False, f"AST soundscape detection '{ast_results.get('predicted_class')}' indicates environmental/ambient sound without animal vocalization."


def run_wildlife_inference(
    file_path_or_preprocessed: Union[str, Path, Dict[str, Any]],
    model_path: Path = MODEL_SAVE_PATH,
    ast_results: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Executes Module 4 Wildlife Feature Extraction & Classification with multi-stage rejection gating.
    
    Args:
        file_path_or_preprocessed: File path or Module 2 preprocessed output dict.
        model_path: Path to serialized wildlife classifier joblib model.
        ast_results: Optional AST inference dictionary from Module 3 for animal detection gating.
        
    Returns:
        Dict containing model status, result state (one of 5 distinct states),
        acoustic feature profile, predicted species / rejection description, and scores.
    """
    start_time = time.time()

    # 1. Retrieve 16kHz Mono Waveform and Preprocessing Metrics
    prep_data = None
    if isinstance(file_path_or_preprocessed, dict) and "waveform" in file_path_or_preprocessed:
        prep_data = file_path_or_preprocessed
        waveform = prep_data["waveform"]
        sample_rate = prep_data["sample_rate"]
        file_path_str = prep_data.get("file_path", "")
        raw_rms = float(prep_data.get("raw_rms", 0.0))
        peak_amp = float(prep_data.get("peak_amplitude", 0.0))
        is_silent = bool(prep_data.get("is_silent", False))
    else:
        file_path = Path(file_path_or_preprocessed)
        file_path_str = str(file_path.resolve())
        try:
            prep_data = preprocess_audio_pipeline(file_path, target_sr=16000)
            waveform = prep_data["waveform"]
            sample_rate = prep_data["sample_rate"]
            raw_rms = float(prep_data.get("raw_rms", 0.0))
            peak_amp = float(prep_data.get("peak_amplitude", 0.0))
            is_silent = bool(prep_data.get("is_silent", False))
        except Exception:
            waveform = np.array([], dtype=np.float32)
            sample_rate = 16000
            raw_rms = 0.0
            peak_amp = 0.0
            is_silent = True

    elapsed_time = round(time.time() - start_time, 3)

    # STATE 1: NO VALID AUDIO
    if waveform is None or waveform.size == 0 or (prep_data and prep_data.get("duration", 0.0) <= 0.0):
        return {
            "file_path": file_path_str,
            "result_state": STATE_NO_AUDIO,
            "state_title": "No Valid Audio Detected",
            "state_description": "The audio file could not be decoded, is empty, or contains 0 audio samples.",
            "model_trained": False,
            "model_status": "Rejection Gate: No Valid Audio",
            "model_name": "RandomForest 5-Class Wildlife Classifier",
            "raw_species_key": "no_audio",
            "predicted_species": "No Valid Audio Detected",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "is_animal_detected": False,
            "is_species_confident": False,
            "candidate_species": [],
            "margin": 0.0,
            "top_predictions": [],
            "known_classes": [],
            "display_classes": [],
            "acoustic_profile": {},
            "inference_latency_sec": elapsed_time,
            "notice": "Inference aborted: Input does not contain valid audio data."
        }

    # Extract Real Librosa Acoustic Features for subsequent profiling
    feat_vector, readable_metrics = extract_acoustic_features(waveform, sr=sample_rate)

    # STATE 2: SILENCE / LOW ENERGY
    # Check pre-normalization RMS energy and peak amplitude gate
    if is_silent or (raw_rms < 0.00015 and peak_amp < 0.0003):
        return {
            "file_path": file_path_str,
            "result_state": STATE_SILENCE,
            "state_title": "Silence / Low Energy",
            "state_description": f"No audio detected above ambient silence threshold (Raw RMS: {raw_rms:.6f}, Peak: {peak_amp:.6f}).",
            "model_trained": True,
            "model_status": "Rejection Gate: Silence Detected",
            "model_name": "RandomForest 5-Class Wildlife Classifier",
            "raw_species_key": "silence",
            "predicted_species": "No Audio Detected (Silence)",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "is_animal_detected": False,
            "is_species_confident": False,
            "candidate_species": [],
            "margin": 0.0,
            "top_predictions": [],
            "known_classes": list(SPECIES_DISPLAY_NAMES.keys()),
            "display_classes": list(SPECIES_DISPLAY_NAMES.values()),
            "acoustic_profile": readable_metrics,
            "inference_latency_sec": elapsed_time,
            "notice": f"Audio signal is silent or near-zero energy (raw RMS: {raw_rms:.6f}). Species classification bypassed to prevent false positive detection."
        }

    # STATE 3: AUDIO PRESENT BUT NO ANIMAL DETECTED (AST Gating)
    is_animal, animal_reason = check_ast_animal_detection(ast_results)
    if is_animal is False:
        return {
            "file_path": file_path_str,
            "result_state": STATE_NO_ANIMAL,
            "state_title": "No Animal Sound Detected",
            "state_description": f"Environmental audio present (Raw RMS: {raw_rms:.4f}), but {animal_reason}",
            "model_trained": True,
            "model_status": "Rejection Gate: Non-Animal Soundscape",
            "model_name": "RandomForest 5-Class Wildlife Classifier",
            "raw_species_key": "no_animal",
            "predicted_species": "No Animal Sound Detected",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "is_animal_detected": False,
            "is_species_confident": False,
            "candidate_species": [],
            "margin": 0.0,
            "top_predictions": [],
            "known_classes": list(SPECIES_DISPLAY_NAMES.keys()),
            "display_classes": list(SPECIES_DISPLAY_NAMES.values()),
            "acoustic_profile": readable_metrics,
            "inference_latency_sec": elapsed_time,
            "notice": f"Soundscape classified as ambient/environmental ({ast_results.get('predicted_class', 'Environmental')}). Species prediction bypassed because no animal vocalization was detected."
        }

    # Check for Trained Local Model
    model_payload = load_wildlife_model(model_path)
    if model_payload is None or "model" not in model_payload:
        return {
            "file_path": file_path_str,
            "result_state": STATE_SPECIES_UNCERTAIN,
            "state_title": "Model File Missing / Untrained",
            "state_description": f"Model file '{model_path.name}' could not be loaded.",
            "model_trained": False,
            "model_status": "Wildlife Model: Not Trained",
            "model_name": "RandomForest Wildlife Classifier (Pending Model)",
            "raw_species_key": "untrained",
            "predicted_species": "Model File Missing / Untrained",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "is_animal_detected": True if is_animal else False,
            "is_species_confident": False,
            "candidate_species": [],
            "margin": 0.0,
            "top_predictions": [],
            "known_classes": [],
            "display_classes": [],
            "acoustic_profile": readable_metrics,
            "inference_latency_sec": elapsed_time,
            "notice": f"Model file '{model_path.name}' could not be loaded. Please ensure the model file is trained and available."
        }

    clf = model_payload["model"]
    classes = model_payload["classes"]

    # Feature Order & Count Verification
    num_expected = model_payload.get("num_features", 46)
    if len(feat_vector) != num_expected:
        raise ValueError(f"Feature count mismatch: Extracted {len(feat_vector)} features, model expected {num_expected}.")

    probs = clf.predict_proba([feat_vector])[0]

    top_predictions = []
    for c_name, p_val in zip(classes, probs):
        disp_name = SPECIES_DISPLAY_NAMES.get(c_name, c_name)
        top_predictions.append({
            "species_key": c_name,
            "species": disp_name,
            "probability": round(float(p_val), 4),
            "pct": round(float(p_val) * 100, 2)
        })

    top_predictions.sort(key=lambda x: x["probability"], reverse=True)

    top_p = top_predictions[0]["probability"]
    second_p = top_predictions[1]["probability"] if len(top_predictions) > 1 else 0.0
    margin = round(top_p - second_p, 4)

    display_classes = [SPECIES_DISPLAY_NAMES.get(c, c) for c in classes]
    candidate_names = [p["species"] for p in top_predictions[:2]]

    # STATE 4 & STATE 5: EVALUATE CONFIDENCE & MARGIN
    # If top probability is below threshold or margin is too narrow -> SPECIES_UNCERTAIN
    if top_p < SPECIES_CONFIDENCE_THRESHOLD or margin < SPECIES_MARGIN_THRESHOLD:
        result_state = STATE_SPECIES_UNCERTAIN
        state_title = "Animal Detected — Species Uncertain"
        predicted_display = "Species Uncertain"
        raw_key = "uncertain"
        state_desc = (
            f"Animal vocalization detected, but model score is ambiguous "
            f"(top score: {top_predictions[0]['pct']:.1f}%, margin: {margin * 100:.1f}%). "
            f"Top candidates: {candidate_names[0]} and {candidate_names[1]}."
        )
        is_confident = False
    else:
        result_state = STATE_SPECIES_DETECTED
        state_title = f"Supported Species Detected: {top_predictions[0]['species']}"
        predicted_display = top_predictions[0]["species"]
        raw_key = top_predictions[0]["species_key"]
        state_desc = (
            f"Acoustic signature matched {top_predictions[0]['species']} "
            f"with ensemble score {top_predictions[0]['pct']:.1f}% (margin: {margin * 100:.1f}%)."
        )
        is_confident = True

    return {
        "file_path": file_path_str,
        "result_state": result_state,
        "state_title": state_title,
        "state_description": state_desc,
        "model_trained": True,
        "model_status": "Wildlife Model: Trained & Active (5 Classes)",
        "model_name": "RandomForest 5-Class Wildlife Classifier",
        "raw_species_key": raw_key,
        "predicted_species": predicted_display,
        "confidence": top_p,
        "confidence_pct": top_predictions[0]["pct"],
        "is_animal_detected": True,
        "is_species_confident": is_confident,
        "candidate_species": candidate_names,
        "margin": margin,
        "top_predictions": top_predictions,
        "known_classes": classes,
        "display_classes": display_classes,
        "acoustic_profile": readable_metrics,
        "inference_latency_sec": elapsed_time,
        "notice": (
            "Model scores represent uncalibrated Random Forest ensemble voting percentages across 5 supported bird species "
            "(Asian Koel, Red-vented Bulbul, House Crow, Hill Myna, Indian Peafowl / Peacock). "
            "Scores below operating thresholds are flagged as uncertain."
        )
    }
