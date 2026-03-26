"""
Diagnostic script to find which features are missing
"""
import joblib
import os

MODEL_DIR = "models"  # Adjust path if needed

# Load the feature names used during training
feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

print(f"Scaler expects: {scaler.n_features_in_} features")
print(f"Feature names loaded: {len(feature_names)} names\n")

# Current features in extractor.py
CURRENT_FEATURES = [
    "LOC_BLANK","BRANCH_COUNT","CALL_PAIRS","LOC_CODE_AND_COMMENT",
    "LOC_COMMENTS","CONDITION_COUNT","CYCLOMATIC_COMPLEXITY",
    "CYCLOMATIC_DENSITY","DECISION_COUNT","DECISION_DENSITY",
    "DESIGN_COMPLEXITY","DESIGN_DENSITY","EDGE_COUNT",
    "ESSENTIAL_COMPLEXITY","LOC_EXECUTABLE","HALSTEAD_CONTENT",
    "HALSTEAD_DIFFICULTY","HALSTEAD_EFFORT","HALSTEAD_ERROR_EST",
    "HALSTEAD_LENGTH","HALSTEAD_LEVEL","HALSTEAD_PROG_TIME",
    "HALSTEAD_VOLUME","MAINTENANCE_SEVERITY",
    "MODIFIED_CONDITION_COUNT","MULTIPLE_CONDITION_COUNT",
    "NODE_COUNT","NORMALIZED_CYLOMATIC_COMPLEXITY",
    "NUM_OPERANDS","NUM_OPERATORS","NUM_UNIQUE_OPERANDS",
    "NUM_UNIQUE_OPERATORS","NUMBER_OF_LINES","PERCENT_COMMENTS",
    "LOC_TOTAL","GLOBAL_DATA_COMPLEXITY","GLOBAL_DATA_DENSITY"
]

print("="*60)
print("EXPECTED FEATURES (from training):")
print("="*60)
for i, name in enumerate(feature_names, 1):
    status = "✓" if name in CURRENT_FEATURES else "✗ MISSING"
    print(f"{i:2d}. {name:35s} {status}")

print("\n" + "="*60)
print("MISSING FEATURES:")
print("="*60)
missing = set(feature_names) - set(CURRENT_FEATURES)
for feature in sorted(missing):
    print(f"  - {feature}")

print("\n" + "="*60)
print("EXTRA FEATURES (in extractor but not in training):")
print("="*60)
extra = set(CURRENT_FEATURES) - set(feature_names)
for feature in sorted(extra):
    print(f"  - {feature}")

print(f"\nCurrent: {len(CURRENT_FEATURES)} features")
print(f"Expected: {len(feature_names)} features")
print(f"Difference: {len(feature_names) - len(CURRENT_FEATURES)}")