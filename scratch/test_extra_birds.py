import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scratch.validate_presentation_demos import test_pipeline

extra_birds = [
    ('Asian Koel', 'dataset/asian_koel/XC1069297.mp3'),
    ('Red-vented Bulbul', 'dataset/bulbul/XC1030847.mp3'),
    ('Common Myna', 'dataset/myna/XC469478.mp3'),
    ('House Crow 2', 'dataset/house_crow/XC1096409.mp3'),
]

for label, p in extra_birds:
    res = test_pipeline(p, label)
    print(f"=== {label} ({res['filename']}) ===")
    print("  AST:", res['ast_inference']['predicted_class'], f"({res['ast_inference']['confidence_pct']}%)")
    print("  Wildlife State:", res['wildlife_inference']['result_state'])
    print("  Predicted Species:", res['wildlife_inference']['predicted_species'])
    print("  Confidence:", res['wildlife_inference']['confidence_pct'], "% | Margin:", res['wildlife_inference']['margin'])
    top_cands = [x['species'] + f" ({x['pct']}%)" for x in res['wildlife_inference']['top_predictions']]
    print("  Top Candidates:", ", ".join(top_cands))
    print("  Total Latency:", res['total_latency_sec'], "s")
