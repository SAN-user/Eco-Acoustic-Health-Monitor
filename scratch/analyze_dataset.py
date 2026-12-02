import pandas as pd
import numpy as np
import joblib
from pathlib import Path

df = pd.read_csv(r'c:\Users\HP\Desktop\Eco-Acoustic\dataset\extracted_features.csv')
print(f"Total rows: {len(df)}")
print(f"Total unique recordings: {df['recording_id'].nunique()}")
print()
print("Unique recordings & segments per species:")
for sp in sorted(df['species'].unique()):
    recs = df[df['species']==sp]['recording_id'].nunique()
    segs = len(df[df['species']==sp])
    print(f"  {sp}: {recs} recordings, {segs} segments")

print()
# Check for segment duration distribution
print("Segment duration distribution (seconds):")
df['dur'] = df['end_sec'] - df['start_sec']
print(df['dur'].describe())

print()
# Load model and check accuracy
model_path = Path(r'c:\Users\HP\Desktop\Eco-Acoustic\ai\models\wildlife_model.joblib')
if model_path.exists():
    payload = joblib.load(model_path)
    print("Model payload keys:", list(payload.keys()))
    print("Model classes:", payload.get('classes'))
    print("Num features:", payload.get('num_features'))
    print("Train accuracy:", payload.get('train_accuracy'))
    print("Test accuracy:", payload.get('test_accuracy'))
    print("Macro precision:", payload.get('macro_precision'))
    print("Macro recall:", payload.get('macro_recall'))
    print("Macro F1:", payload.get('macro_f1'))
    
    # Check train/test split sizes
    print()
    print("Train recordings:", payload.get('train_recordings_count'))
    print("Test recordings:", payload.get('test_recordings_count'))
    print("Train segments:", payload.get('train_segments_count'))
    print("Test segments:", payload.get('test_segments_count'))
    
    print()
    print("Train recs per class:", payload.get('train_recs_per_class'))
    print("Test recs per class:", payload.get('test_recs_per_class'))
    print("Train segs per class:", payload.get('train_segs_per_class'))
    print("Test segs per class:", payload.get('test_segs_per_class'))
    
    print()
    print("Confusion matrix:")
    cm = payload.get('confusion_matrix')
    if cm is not None:
        cm_arr = np.array(cm)
        print(cm_arr)
        print()
        # Calculate per-class accuracy
        classes = payload['classes']
        for i, cls in enumerate(classes):
            total = cm_arr[i].sum()
            correct = cm_arr[i][i]
            print(f"  {cls}: {correct}/{total} = {correct/total*100:.1f}% recall")
    
    # feature_names check
    fn = payload.get('feature_names')
    if fn:
        print()
        print(f"Feature names ({len(fn)}):", fn[:5], "...", fn[-5:])
else:
    print("Model file not found!")
