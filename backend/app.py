from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import joblib
import os
import sys
import traceback

# -------------------- FIX IMPORT --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

try:
    from extractor import extract_metrics
except ImportError:
    from backend.extractor import extract_metrics

# -------------------- APP INIT --------------------
app = FastAPI(title="Software Defect Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- LOAD MODELS & ARTIFACTS --------------------
MODEL_DIR = os.path.join(BASE_DIR, "models")

print(f"[INFO] Looking for models in: {MODEL_DIR}")

try:
    rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest_model.pkl"))
    nn_model = joblib.load(os.path.join(MODEL_DIR, "neural_net_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    
    # CRITICAL: Load the feature names used during training
    feature_names_path = os.path.join(MODEL_DIR, "feature_names.pkl")
    if os.path.exists(feature_names_path):
        feature_names = joblib.load(feature_names_path)
        print(f"[INFO] ✓ Loaded {len(feature_names)} feature names from training")
    else:
        feature_names = None
        print("[WARNING] feature_names.pkl not found - using default features")
    
    # Optional: Load feature selection indices if available
    selected_features_path = os.path.join(MODEL_DIR, "selected_features.pkl")
    if os.path.exists(selected_features_path):
        selected_features = joblib.load(selected_features_path)
        print(f"[INFO] ✓ Loaded {len(selected_features)} selected feature indices")
    else:
        selected_features = None
        print("[INFO] No feature selection file found - using all features")
    
    print(f"[INFO] ✓ Models and scaler loaded successfully")
    print(f"[INFO] Scaler expects {scaler.n_features_in_} features")
    
except Exception as e:
    print(f"[ERROR] Failed to load models: {e}")
    raise
# -------------------- FUZZY LOGIC --------------------
def fuzzy_risk_assessment(score: float):
    # LOW
    if score <= 0.3:
        low = 1.0
    elif score <= 0.4:
        low = (0.4 - score) / 0.1
    else:
        low = 0.0

    # MEDIUM
    if 0.3 <= score <= 0.5:
        medium = (score - 0.3) / 0.2
    elif 0.5 < score <= 0.65:
        medium = (0.65 - score) / 0.15
    else:
        medium = 0.0

    # HIGH
    if score <= 0.55:
        high = 0.0
    elif score <= 0.7:
        high = (score - 0.55) / 0.15
    else:
        high = 1.0

    memberships = {
        "low": round(low, 3),
        "medium": round(medium, 3),
        "high": round(high, 3)
    }

    level = max(memberships, key=memberships.get).upper()
    return level, memberships

# -------------------- ROUTES --------------------

@app.get("/")
def root():
    return {
        "message": "Software Defect Prediction API",
        "status": "running",
        "models_loaded": True,
        "expected_features": scaler.n_features_in_ if hasattr(scaler, 'n_features_in_') else "unknown"
    }

@app.get("/health")
def health():
    """Check if models are loaded"""
    return {
        "status": "healthy",
        "models": {
            "random_forest": rf_model is not None,
            "neural_network": nn_model is not None,
            "scaler": scaler is not None
        },
        "expected_features": scaler.n_features_in_ if hasattr(scaler, 'n_features_in_') else "unknown",
        "feature_selection": selected_features is not None
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts a source code file (.py / .java)
    Extracts NASA-style metrics
    Predicts defect probability
    """
    
    print(f"\n[INFO] Received file: {file.filename}")
    
    try:
        # ---------- READ FILE ----------
        try:
            content = await file.read()
            code = content.decode("utf-8")
            print(f"[INFO] File size: {len(code)} characters")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=400,
                detail="Unable to decode file. Ensure it's a valid UTF-8 text file."
            )

        # ---------- FEATURE EXTRACTION ----------
        try:
            print("[INFO] Extracting metrics...")
            metrics = extract_metrics(code)
            print(f"[INFO] Extracted {len(metrics)} metrics")
            
            # CHECK: Compare with expected count
            expected = scaler.n_features_in_
            if len(metrics) != expected:
                print(f"[ERROR] Feature mismatch!")
                print(f"        Extracted: {len(metrics)} features")
                print(f"        Expected:  {expected} features")
                
                if feature_names:
                    print(f"\n[INFO] Expected feature names from training:")
                    for i, name in enumerate(feature_names):
                        print(f"  {i+1}. {name}")
                
                raise HTTPException(
                    status_code=500,
                    detail=f"Feature count mismatch: extracted {len(metrics)}, expected {expected}. "
                           f"Please update extractor.py to match training features."
                )
                
        except SyntaxError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Syntax error in code: {str(e)}"
            )

        # ---------- PREPARE INPUT ----------
        X = np.array(metrics).reshape(1, -1)
        print(f"[INFO] Input shape: {X.shape}")

        # ---------- SCALING ----------
        X_scaled = scaler.transform(X)
        print(f"[INFO] Scaled shape: {X_scaled.shape}")
        
        # ---------- FEATURE SELECTION (if applicable) ----------
        if selected_features is not None:
            X_final = X_scaled[:, selected_features]
            print(f"[INFO] After feature selection: {X_final.shape}")
        else:
            X_final = X_scaled

        # ---------- PREDICTION ----------
        rf_prob = float(rf_model.predict_proba(X_final)[0][1])
        
        # Handle different neural network output formats
        try:
            nn_prob = float(nn_model.predict_proba(X_final)[0][1])
        except AttributeError:
            nn_prob = float(nn_model.predict(X_final)[0])
        
        ensemble_score = (rf_prob + nn_prob) / 2
        fuzzy_level, fuzzy_membership = fuzzy_risk_assessment(ensemble_score)

        label = "DEFECTIVE" if fuzzy_level == "HIGH" else "CLEAN"

        # ---------- CONSOLE OUTPUT ----------
        print("\n" + "="*55)
        print("          PREDICTION RESULT")
        print("="*55)
        print(f"File                      : {file.filename}")
        print(f"Random Forest Probability : {rf_prob:.6f}")
        print(f"Neural Network Probability: {nn_prob:.6f}")
        print(f"Ensemble Score            : {ensemble_score:.6f}")
        print(f"Final Prediction          : {label}")
        print("="*55 + "\n")
        print(f"Fuzzy Risk Level          : {fuzzy_level}")
        print(f"Fuzzy Membership          : {fuzzy_membership}")

        # ---------- RESPONSE ----------
        return {
            "status": "success",
            "filename": file.filename,
            "prediction": {
                "random_forest": round(rf_prob, 6),
                "neural_network": round(nn_prob, 6),
                "ensemble_score": round(ensemble_score, 6),
                "label": label,
                "fuzzy_risk_level": fuzzy_level,
                "fuzzy_membership": fuzzy_membership,
                "risk_score": round(ensemble_score * 100, 2),
                "confidence": round(max(ensemble_score, 1 - ensemble_score) * 100, 2)
            },
            "metrics_extracted": len(metrics)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        print(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

# -------------------- ERROR HANDLER --------------------
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    print(f"[ERROR] Unhandled exception: {exc}")
    print(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Internal server error",
            "detail": str(exc)
        }
    )