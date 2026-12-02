"""
Generate Publication / PPT-Ready Confusion Matrix Visualization
for the Trained Wildlife Random Forest Classifier.

Evaluates the actual trained model against the held-out test split
from dataset/extracted_features.csv (anti-leakage split).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "ai" / "models" / "wildlife_model.joblib"
FEATURES_CSV = BASE_DIR / "dataset" / "extracted_features.csv"
OUTPUT_DIR = BASE_DIR / "reports"
OUTPUT_PNG = OUTPUT_DIR / "random_forest_confusion_matrix.png"

# Display names matching project convention and user prompt
DISPLAY_NAMES = {
    "asian_koel": "Asian Koel",
    "bulbul": "Red-vented Bulbul",
    "house_crow": "House Crow",
    "myna": "Hill Myna",
    "peacock": "Indian Peafowl"
}

def main():
    print("=" * 70)
    print("REPRODUCING WILDLIFE RANDOM FOREST TEST EVALUATION")
    print("=" * 70)

    # 1. Load trained model payload
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    payload = joblib.load(MODEL_PATH)
    clf = payload["model"]
    classes = payload["classes"]
    feature_names = payload["feature_names"]
    test_recording_ids = payload["test_recording_ids"]

    # 2. Load extracted features CSV
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"Extracted features CSV not found: {FEATURES_CSV}")
    df = pd.read_csv(FEATURES_CSV)

    # 3. Filter strictly for held-out test recordings
    test_df = df[df["recording_id"].astype(str).isin([str(x) for x in test_recording_ids])].copy()

    X_test = test_df[feature_names].values.astype(np.float32)
    y_test = test_df["species"].values

    # 4. Generate predictions from existing trained model
    y_pred = clf.predict(X_test)

    # 5. Compute metrics
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # Expected verified matrix check
    expected_cm = np.array([
        [17,  4,  0,  3,  0],
        [88, 25,  0, 38,  0],
        [ 6, 17, 39, 11,  0],
        [ 0,  0,  0, 47,  0],
        [ 4,  0,  0, 22, 85]
    ])

    matches = np.array_equal(cm, expected_cm)

    # 6. Print requested information in terminal
    num_test_recordings = test_df["recording_id"].nunique()
    num_test_segments = len(test_df)
    species_labels = [DISPLAY_NAMES.get(c, c) for c in classes]

    print(f"\n• Number of test recordings : {num_test_recordings}")
    print(f"• Number of test segments   : {num_test_segments}")
    print(f"• Class order (internal)    : {classes}")
    print(f"• Class order (display)     : {species_labels}")
    print("\n• Confusion Matrix:")
    print(cm)
    print(f"\n• Verified Matrix Match     : {'YES (100% IDENTICAL)' if matches else 'NO'}")
    print(f"• Accuracy                  : {acc * 100:.2f}% ({acc:.6f})")
    print(f"• Precision (Macro)         : {prec_macro * 100:.2f}% ({prec_macro:.6f})")
    print(f"• Recall (Macro)            : {rec_macro * 100:.2f}% ({rec_macro:.6f})")
    print(f"• F1-Score (Macro)          : {f1_macro * 100:.2f}% ({f1_macro:.6f})")

    print("\n• Per-Class Classification Report:")
    print(classification_report(y_test, y_pred, target_names=species_labels, zero_division=0))

    # 7. Create publication / PPT-ready confusion matrix visualization
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=300)
    
    # White background for PPT clarity
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # Color map
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label('Segment Count', rotation=270, labelpad=15, fontsize=11, fontweight='medium')

    # Set tick labels
    ax.set_xticks(np.arange(len(species_labels)))
    ax.set_yticks(np.arange(len(species_labels)))
    ax.set_xticklabels(species_labels, fontsize=10.5, rotation=25, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(species_labels, fontsize=10.5)

    # Set axis titles and main title
    ax.set_xlabel('Predicted Class', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Actual Class', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Random Forest Confusion Matrix', fontsize=14, fontweight='bold', pad=16)

    # Add numeric counts inside cells with contrasting text color
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            text_color = "white" if val > thresh else "black"
            font_weight = "bold" if val > 0 else "normal"
            ax.text(j, i, f"{val}",
                    ha="center", va="center",
                    color=text_color, fontsize=12, fontweight=font_weight)

    # Adjust layout
    plt.tight_layout()

    # Save image
    plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"\n[+] Confusion matrix image successfully saved to: {OUTPUT_PNG}")
    print("=" * 70)

if __name__ == "__main__":
    main()
