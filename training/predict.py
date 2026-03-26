"""
Production-Grade Prediction Pipeline
- Loads trained RF + NN models
- Applies scaler and GA+BA selected features
- Supports ARFF and CSV input
- Outputs probabilities, ensemble score, final label
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.io import arff

# ===============================
# CONFIGURATION
# ===============================

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "backend", "models"))

RF_MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_model.pkl")
NN_MODEL_PATH = os.path.join(MODEL_DIR, "neural_net_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
SELECTED_FEATURES_PATH = os.path.join(MODEL_DIR, "selected_features.pkl")
FEATURE_NAMES_PATH = os.path.join(MODEL_DIR, "feature_names.pkl")

# ===============================
# LOAD ARTIFACTS
# ===============================

def load_artifacts():
    print("[INFO] Loading trained models and artifacts...")

    rf = joblib.load(RF_MODEL_PATH)
    nn = joblib.load(NN_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    selected_features = joblib.load(SELECTED_FEATURES_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)

    print("[INFO] Models loaded successfully")
    return rf, nn, scaler, selected_features, feature_names


# ===============================
# LOAD INPUT DATA
# ===============================

def load_input_file(file_path: str) -> pd.DataFrame:
    print(f"[INFO] Loading input file: {file_path}")

    if file_path.lower().endswith(".arff"):
        data, meta = arff.loadarff(file_path)
        df = pd.DataFrame(data)
    elif file_path.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        raise ValueError("Only ARFF or CSV files are supported")

    return df


# ===============================
# PREPROCESS DATA (SAME AS TRAINING)
# ===============================

def preprocess_data(df: pd.DataFrame, feature_names: list):
    print("[INFO] Preprocessing input data...")

    df = df.drop(columns=["source_file", "label"], errors="ignore")

    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = df[col].astype(str)
            except:
                pass

    df = df[feature_names]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.fillna(0)

    return df


# ===============================
# 🔥 RISK ADJUSTMENT (FIXED)
# ===============================

def adjust_risk_batch(scores, original_df):
    adjusted = []

    for i, score in enumerate(scores):
        row = original_df.iloc[i]

        cyclomatic = row.get("CYCLOMATIC_COMPLEXITY", 0)
        decisions = row.get("DECISION_COUNT", 0)
        loc = row.get("LOC_TOTAL", 0)

        # 🔥 REAL thresholds (now works because using ORIGINAL values)
        if cyclomatic > 50:
            score += 0.15
        if decisions > 40:
            score += 0.10
        if loc > 300:
            score += 0.10
        if cyclomatic > 80:
            score += 0.20

        adjusted.append(min(score, 0.95))

    return np.array(adjusted)


# ===============================
# PREDICTION PIPELINE
# ===============================

def predict(file_path: str):
    rf, nn, scaler, selected_features, feature_names = load_artifacts()

    df = load_input_file(file_path)

    # Keep original for risk adjustment
    original_df = df.copy()

    X_df = preprocess_data(df, feature_names)

    # Scale features
    X_scaled = scaler.transform(X_df.values)

    # Apply GA + BA selected features
    X_selected = X_scaled[:, selected_features]

    print("[INFO] Running predictions...")

    # Random Forest
    rf_probs = rf.predict_proba(X_selected)[:, 1]

    # Neural Network
    try:
        nn_probs = nn.predict_proba(X_selected)[:, 1]
    except:
        nn_probs = nn.predict(X_selected).astype(float)

    # Ensemble (Average)
    ensemble_probs = (rf_probs + nn_probs) / 2

    # ===============================
    # 🔥 APPLY FIX HERE (USING ORIGINAL DATA)
    # ===============================
    ensemble_probs = adjust_risk_batch(ensemble_probs, original_df)

    # Final predictions AFTER adjustment
    ensemble_preds = (ensemble_probs > 0.5).astype(int)

    # Output
    output = pd.DataFrame({
        "rf_probability": rf_probs,
        "nn_probability": nn_probs,
        "ensemble_score": ensemble_probs,
        "prediction": np.where(ensemble_preds == 1, "Defective", "Clean")
    })

    return output


# ===============================
# SAVE RESULTS
# ===============================

def save_results(output_df: pd.DataFrame, output_path="prediction_report.csv"):
    output_df.to_csv(output_path, index=False)
    print(f"[INFO] Prediction report saved to: {output_path}")


# ===============================
# MAIN
# ===============================

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict.py <path_to_arff_or_csv>")
        sys.exit(1)

    input_file = sys.argv[1]

    predictions = predict(input_file)

    print("\n================ PREDICTION SAMPLE ================\n")
    print(predictions.head(10))

    save_results(predictions)