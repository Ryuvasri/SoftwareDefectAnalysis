import joblib
import os

MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "backend", "models")
)

selected_idx = joblib.load(os.path.join(MODEL_DIR, "selected_features.pkl"))
feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))

print("\n================ SELECTED FEATURES ================\n")

print(f"Total original features : {len(feature_names)}")
print(f"Total selected features : {len(selected_idx)}\n")

for i, idx in enumerate(selected_idx, start=1):
    print(f"{i:02d}. {feature_names[idx]}")

print("\n==================================================")
