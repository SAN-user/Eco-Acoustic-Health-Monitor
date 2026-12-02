"""Full AST pipeline test - reproducing the Streamlit error."""
import sys
sys.path.insert(0, ".")

print("=== TEST 1: Import AST model loader ===")
try:
    from ai.models.sound_model import get_ast_model_and_extractor
    print("  OK: get_ast_model_and_extractor imported")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

print("\n=== TEST 2: Load AST model ===")
try:
    extractor, model = get_ast_model_and_extractor()
    print(f"  OK: Extractor type = {type(extractor).__name__}")
    print(f"  OK: Model type = {type(model).__name__}")
    print(f"  OK: Model config id2label has {len(model.config.id2label)} classes")
except Exception as e:
    print(f"  FAIL: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== TEST 3: Audio preprocessing ===")
try:
    from ai.preprocessing import preprocess_audio_pipeline
    prep = preprocess_audio_pipeline("uploads/forest_sensor_alpha.wav", target_sr=16000)
    print(f"  OK: Waveform shape = {prep['waveform'].shape}")
    print(f"  OK: Sample rate = {prep['sample_rate']}")
    print(f"  OK: Duration = {prep['duration']}s")
    print(f"  OK: Is mono = {prep['is_mono']}")
except Exception as e:
    print(f"  FAIL: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== TEST 4: AST inference ===")
try:
    from ai.inference.sound_classifier import run_ast_inference
    result = run_ast_inference(prep, top_k=5)
    print(f"  OK: Predicted class = {result['predicted_class']}")
    print(f"  OK: Confidence = {result['confidence_pct']}%")
    print(f"  OK: Inference time = {result['inference_time_sec']}s")
    print(f"  OK: Threat status = {result['threat_status']['status_title']}")
    print("  Top 5 predictions:")
    for p in result["top_5_predictions"]:
        print(f"    {p['class']}: {p['pct']}% [{p['category']}]")
except Exception as e:
    print(f"  FAIL: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== TEST 5: Wildlife inference ===")
try:
    from ai.inference.wildlife_classifier import run_wildlife_inference
    w_result = run_wildlife_inference(prep)
    print(f"  OK: Model trained = {w_result['model_trained']}")
    print(f"  OK: Predicted species = {w_result['predicted_species']}")
    print(f"  OK: Confidence = {w_result['confidence_pct']}%")
    print(f"  OK: Acoustic profile keys = {list(w_result['acoustic_profile'].keys())}")
except Exception as e:
    print(f"  FAIL: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== ALL TESTS PASSED ===")
