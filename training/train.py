"""
Professional Training Pipeline with GA + BA Feature Selection
- Load NASA ARFF datasets
- Preprocess and scale features
- Feature selection using Genetic Algorithm (pygad) and Bat Algorithm (mealpy)
- Train RandomForest and MLPClassifier
- Optional fuzzy inference system using scikit-fuzzy
- Save trained models and artifacts
"""

import os
import sys
import warnings
from typing import List, Tuple, Dict

import joblib
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.simplefilter(action="ignore", category=FutureWarning)

# Import Genetic Algorithm package (pygad)
try:
    import pygad
except Exception as e:
    print("ERROR: pygad not installed. Install with: pip install pygad")
    raise

# Import Bat Algorithm package (mealpy)
try:
    from mealpy.swarm_based.BA import OriginalBA as BatAlgorithm
    from mealpy import FloatVar
except Exception as e:
    print("ERROR: mealpy not installed. Install with: pip install mealpy")
    raise

# Optional: Fuzzy inference system (only needed for prediction, not training)
ENABLE_FUZZY = False  # Set to True if fuzzy inference is required

if ENABLE_FUZZY:
    try:
        import skfuzzy as fuzz
        from skfuzzy import control as ctrl
    except Exception as e:
        print("WARNING: scikit-fuzzy not installed. Fuzzy inference disabled.")
        ENABLE_FUZZY = False

# Configuration
BASE_PATH = r"D:\phase 1\dataset\MDP"  
SUBFOLDERS = ["D'", "D''"]  

# Model save directory
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "backend", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Optimized parameters for faster execution
GA_POPULATION = 12      # Genetic Algorithm population size
GA_GENERATIONS = 12     # Genetic Algorithm number of generations
GA_PARENT_SELECTION_TYPE = "rank"
GA_CROSSOVER_TYPE = "single_point"
GA_MUTATION_TYPE = "random"

BA_POP_SIZE = 10        # Bat Algorithm population size
BA_EPOCHS = 10          # Bat Algorithm number of epochs

RANDOM_STATE = 42


# Utility Functions

def load_arff_folder(base_path: str, subfolders: List[str]) -> pd.DataFrame:
    """
    Load all ARFF files from specified subfolders and concatenate into a single DataFrame.
    
    Args:
        base_path: Base directory path
        subfolders: List of subfolder names to search
        
    Returns:
        Combined DataFrame with all data
    """
    all_dfs = []
    for sub in subfolders:
        folder = os.path.join(base_path, sub)
        if not os.path.isdir(folder):
            print(f"WARNING: Folder not found: {folder}")
            continue
        for fname in os.listdir(folder):
            if fname.lower().endswith(".arff"):
                path = os.path.join(folder, fname)
                print(f"Loading ARFF: {path}")
                data, meta = arff.loadarff(path)
                df = pd.DataFrame(data)
                df["source_file"] = fname
                all_dfs.append(df)
    if not all_dfs:
        raise FileNotFoundError("ERROR: No ARFF files found in given folders.")
    combined = pd.concat(all_dfs, ignore_index=True)
    return combined


def normalize_target(y_series: pd.Series, target_col: str = "Defective") -> pd.Series:
    """
    Normalize target variable to binary integers (0 or 1).
    
    Args:
        y_series: Target variable series
        target_col: Name of target column
        
    Returns:
        Normalized series with 0 (clean) and 1 (defective)
    """
    y = y_series.astype(str).str.strip().str.lower()
    y = y.replace({
        "yes": 1, "y": 1, "true": 1, "1": 1, "defective": 1,
        "no": 0, "n": 0, "false": 0, "0": 0, "clean": 0
    })
    y = y.replace({"nan": np.nan})
    return y


def prepare_features_and_target(df: pd.DataFrame, target_col: str = "Defective") -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix and target vector from raw DataFrame.
    
    Args:
        df: Input DataFrame
        target_col: Name of target column
        
    Returns:
        Tuple of (features DataFrame, target Series)
    """
    if target_col not in df.columns:
        raise KeyError(f"ERROR: Target column '{target_col}' not found in data.")

    X = df.drop(columns=["source_file", "label"], errors="ignore")
    X = X.drop(columns=[target_col], errors="ignore")
    
    y = normalize_target(df[target_col])
    mask = y.notna()
    X = X[mask]
    y = y[mask].astype(int)
    
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0)
    
    return X, y


# Feature Selection: Genetic Algorithm (pygad)

def run_genetic_algorithm(X: np.ndarray, y: np.ndarray, n_features: int,
                          population_size: int = GA_POPULATION,
                          generations: int = GA_GENERATIONS) -> List[int]:
    """
    Run Genetic Algorithm for feature selection using pygad package.
    
    Args:
        X: Feature matrix
        y: Target vector
        n_features: Number of features
        population_size: GA population size
        generations: Number of GA generations
        
    Returns:
        List of selected feature indices
    """
    print("\n" + "="*70)
    print(f"GENETIC ALGORITHM FEATURE SELECTION (Package: pygad)")
    print(f"Population Size: {population_size}, Generations: {generations}")
    print("="*70)
    
    # Create train/validation split for fitness evaluation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    def fitness_func(ga_instance, solution, solution_idx):
        """Fitness function: accuracy of RandomForest on selected features"""
        mask = np.array(solution) > 0.5
        if mask.sum() == 0:
            return 1e-6
        
        sel_idx = np.where(mask == 1)[0]
        Xtr = X_train[:, sel_idx]
        Xv = X_val[:, sel_idx]
        
        # Train small RandomForest for evaluation
        clf = RandomForestClassifier(n_estimators=30, max_depth=10, 
                                     random_state=RANDOM_STATE, n_jobs=-1)
        try:
            clf.fit(Xtr, y_train)
            acc = clf.score(Xv, y_val)
            return float(acc)
        except:
            return 1e-6

    # Initialize Genetic Algorithm
    ga_instance = pygad.GA(
        num_generations=generations,
        num_parents_mating=max(2, population_size // 2),
        fitness_func=fitness_func,
        sol_per_pop=population_size,
        num_genes=n_features,
        gene_type=int,
        gene_space=[0, 1],
        parent_selection_type=GA_PARENT_SELECTION_TYPE,
        crossover_type=GA_CROSSOVER_TYPE,
        mutation_type=GA_MUTATION_TYPE,
        mutation_percent_genes=5,
        keep_parents=2,
        random_seed=RANDOM_STATE,
        suppress_warnings=True
    )

    # Run GA optimization
    ga_instance.run()
    solution, solution_fitness, solution_idx = ga_instance.best_solution()
    best_mask = (np.array(solution) > 0.5).astype(int)
    selected_indices = list(np.where(best_mask == 1)[0])
    
    # Fallback: select high-variance features if no features selected
    if len(selected_indices) == 0:
        var_scores = np.var(X, axis=0)
        selected_indices = list(np.argsort(var_scores)[-10:])
    
    print(f"GA Result: {len(selected_indices)} features selected")
    print(f"Best fitness score: {solution_fitness:.4f}")
    print("="*70)
    return selected_indices


# Feature Selection: Bat Algorithm (mealpy)

def run_bat_algorithm(X_train, y_train, n_features, epochs=BA_EPOCHS, pop_size=BA_POP_SIZE):
    """
    Run Bat Algorithm for feature selection using mealpy package.
    
    Args:
        X_train: Training feature matrix
        y_train: Training target vector
        n_features: Number of features
        epochs: Number of BA epochs
        pop_size: BA population size
        
    Returns:
        List of selected feature indices
    """
    print("\n" + "="*70)
    print(f"BAT ALGORITHM FEATURE SELECTION (Package: mealpy)")
    print(f"Population Size: {pop_size}, Epochs: {epochs}")
    print("="*70)
    
    # Create train/validation split for fitness evaluation
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )

    def fitness_func(solution):
        """Fitness function: accuracy of RandomForest on selected features"""
        # Convert continuous solution to binary mask
        selected_idx = [i for i, val in enumerate(solution) if val > 0.5]
        if len(selected_idx) == 0:
            return 0
        
        # Select features
        X_sel_tr = X_tr[:, selected_idx]
        X_sel_val = X_val[:, selected_idx]
        
        # Train small RandomForest for evaluation
        clf = RandomForestClassifier(n_estimators=30, max_depth=10, 
                                     random_state=RANDOM_STATE, n_jobs=-1)
        try:
            clf.fit(X_sel_tr, y_tr)
            score = clf.score(X_sel_val, y_val)
            return score
        except:
            return 0

    # Define optimization problem
    problem = {
        "obj_func": fitness_func,
        "bounds": FloatVar(lb=[0] * n_features, ub=[1] * n_features),
        "minmax": "max",
        "log_to": None,
    }

    # Initialize and run Bat Algorithm
    model = BatAlgorithm(epoch=epochs, pop_size=pop_size)
    g_best = model.solve(problem)

    # Extract selected features from best solution
    selected_features = [i for i, val in enumerate(g_best.solution) if val > 0.5]

    # Fallback: select high-variance features if no features selected
    if len(selected_features) == 0:
        var_scores = np.var(X_train, axis=0)
        selected_features = list(np.argsort(var_scores)[-10:])

    print(f"BA Result: {len(selected_features)} features selected")
    print(f"Best fitness score: {g_best.target.fitness:.4f}")
    print("="*70)
    return selected_features


# Optional: Fuzzy Inference System

if ENABLE_FUZZY:
    class FuzzyEnsemble:
        """
        Fuzzy inference system for ensemble predictions.
        Combines RandomForest and Neural Network probabilities to produce risk scores.
        """
        
        def __init__(self):
            # Define fuzzy variables
            self.rf_prob = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'rf_prob')
            self.nn_prob = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'nn_prob')
            self.risk = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'risk')

            # Define membership functions
            self.rf_prob['low'] = fuzz.trimf(self.rf_prob.universe, [0.0, 0.0, 0.5])
            self.rf_prob['medium'] = fuzz.trimf(self.rf_prob.universe, [0.25, 0.5, 0.75])
            self.rf_prob['high'] = fuzz.trimf(self.rf_prob.universe, [0.5, 1.0, 1.0])

            self.nn_prob['low'] = fuzz.trimf(self.nn_prob.universe, [0.0, 0.0, 0.5])
            self.nn_prob['medium'] = fuzz.trimf(self.nn_prob.universe, [0.25, 0.5, 0.75])
            self.nn_prob['high'] = fuzz.trimf(self.nn_prob.universe, [0.5, 1.0, 1.0])

            self.risk['low'] = fuzz.trimf(self.risk.universe, [0.0, 0.0, 0.5])
            self.risk['medium'] = fuzz.trimf(self.risk.universe, [0.25, 0.5, 0.75])
            self.risk['high'] = fuzz.trimf(self.risk.universe, [0.5, 1.0, 1.0])

            # Define fuzzy rules
            rules = [
                ctrl.Rule(self.rf_prob['high'] & self.nn_prob['high'], self.risk['high']),
                ctrl.Rule(self.rf_prob['high'] & self.nn_prob['medium'], self.risk['high']),
                ctrl.Rule(self.rf_prob['medium'] & self.nn_prob['high'], self.risk['high']),
                ctrl.Rule(self.rf_prob['medium'] & self.nn_prob['medium'], self.risk['medium']),
                ctrl.Rule(self.rf_prob['low'] & self.nn_prob['low'], self.risk['low']),
                ctrl.Rule(self.rf_prob['low'] & self.nn_prob['medium'], self.risk['low']),
                ctrl.Rule(self.rf_prob['medium'] & self.nn_prob['low'], self.risk['low']),
            ]

            # Create control system
            fuzzy_sys = ctrl.ControlSystem(rules)
            self.simulator = ctrl.ControlSystemSimulation(fuzzy_sys)

        def infer(self, rf_probs: np.ndarray, nn_probs: np.ndarray) -> np.ndarray:
            """
            Perform fuzzy inference on RF and NN probabilities.
            
            Args:
                rf_probs: RandomForest probability predictions
                nn_probs: Neural Network probability predictions
                
            Returns:
                Array of risk scores
            """
            result = []
            for r, n in zip(rf_probs, nn_probs):
                self.simulator.input['rf_prob'] = float(r)
                self.simulator.input['nn_prob'] = float(n)
                try:
                    self.simulator.compute()
                    risk_score = float(self.simulator.output['risk'])
                except:
                    risk_score = float(0.5 * r + 0.5 * n)
                result.append(risk_score)
            return np.array(result)


# Main Training Pipeline

def main():
    """Main training pipeline execution."""
    
    
    # Step 1: Load ARFF datasets
    print("\n[Step 1/11] Loading ARFF datasets...")
    df = load_arff_folder(BASE_PATH, SUBFOLDERS)
    print(f"Combined dataset shape: {df.shape}")

    # Step 2: Prepare features and target
    print("\n[Step 2/11] Preparing features and target variable...")
    Xdf, y = prepare_features_and_target(df, target_col="Defective")
    feature_names = Xdf.columns.tolist()
    print(f"Number of features: {len(feature_names)}")
    print(f"Number of samples: {len(y)}")
    print(f"Class distribution: {dict(pd.Series(y).value_counts())}")

    X = Xdf.values.astype(float)
    n_features = X.shape[1]

    # Step 3: Feature scaling
    print("\n[Step 3/11] Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Feature scaling completed")

    # Step 4: Train/test split
    print("\n[Step 4/11] Creating train/test split (80/20)...")
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
        X_scaled, y.values, test_size=0.2, stratify=y.values, random_state=RANDOM_STATE
    )
    print(f"Training samples: {X_train_full.shape[0]}")
    print(f"Testing samples: {X_test_full.shape[0]}")

    # Step 5: Feature selection using Genetic Algorithm
    print("\n[Step 5/11] Running Genetic Algorithm for feature selection...")
    ga_selected = run_genetic_algorithm(
        X_train_full, y_train_full, n_features,
        population_size=GA_POPULATION, 
        generations=GA_GENERATIONS
    )

    # Step 6: Feature selection using Bat Algorithm
    print("\n[Step 6/11] Running Bat Algorithm for feature selection...")
    ba_selected = run_bat_algorithm(
        X_train_full, y_train_full, n_features,
        pop_size=BA_POP_SIZE, 
        epochs=BA_EPOCHS
    )

    # Step 7: Combine selected features
    print("\n[Step 7/11] Combining features from GA and BA...")
    final_selected = sorted(set(ga_selected) | set(ba_selected))
    if len(final_selected) == 0:
        var_scores = np.var(X_train_full, axis=0)
        final_selected = list(np.argsort(var_scores)[-20:])
    print(f"GA selected features: {len(ga_selected)}")
    print(f"BA selected features: {len(ba_selected)}")
    print(f"Combined features (union): {len(final_selected)}")

    # Subset data with selected features
    X_train_sel = X_train_full[:, final_selected]
    X_test_sel = X_test_full[:, final_selected]

    # Step 8: Train Random Forest classifier
    print("\n[Step 8/11] Training Random Forest classifier...")
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train_sel, y_train_full)
    print("Random Forest training completed")

    # Step 9: Train Neural Network classifier
    print("\n[Step 9/11] Training Neural Network classifier...")
    nn = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                       max_iter=700, random_state=RANDOM_STATE)
    nn.fit(X_train_sel, y_train_full)
    print("Neural Network training completed")

    # Step 10: Model evaluation
    print("\n[Step 10/11] Evaluating trained models...")
    rf_preds = rf.predict(X_test_sel)
    rf_probs = rf.predict_proba(X_test_sel)[:, 1]

    nn_preds = nn.predict(X_test_sel)
    try:
        nn_probs = nn.predict_proba(X_test_sel)[:, 1]
    except:
        nn_probs = nn.predict(X_test_sel).astype(float)

    print("\n" + "="*70)
    print("MODEL EVALUATION RESULTS")
    print("="*70)
    rf_acc = accuracy_score(y_test_full, rf_preds)
    nn_acc = accuracy_score(y_test_full, nn_preds)
    print(f"Random Forest Test Accuracy: {rf_acc:.4f}")
    print(f"Neural Network Test Accuracy: {nn_acc:.4f}")

    # Ensemble evaluation
    if ENABLE_FUZZY:
        print("\nRunning Fuzzy Inference System...")
        fuzzy = FuzzyEnsemble()
        risk_scores = fuzzy.infer(rf_probs, nn_probs)
        
        risk_labels = np.zeros_like(risk_scores, dtype=int)
        risk_labels[risk_scores > 0.66] = 2
        risk_labels[(risk_scores > 0.33) & (risk_scores <= 0.66)] = 1
        risk_labels[risk_scores <= 0.33] = 0
        
        pred_defective = (risk_labels >= 1).astype(int)
        fuzzy_acc = accuracy_score(y_test_full, pred_defective)
        print(f"Fuzzy Ensemble Test Accuracy: {fuzzy_acc:.4f}")
        print("\nFuzzy Ensemble Classification Report:")
        print(classification_report(y_test_full, pred_defective, 
                                   target_names=["clean", "defective"], zero_division=0))
    else:
        print("\nEvaluating Simple Ensemble (Average)...")
        avg_probs = (rf_probs + nn_probs) / 2
        avg_preds = (avg_probs > 0.5).astype(int)
        ensemble_acc = accuracy_score(y_test_full, avg_preds)
        print(f"Simple Ensemble Test Accuracy: {ensemble_acc:.4f}")
        print("\nSimple Ensemble Classification Report:")
        print(classification_report(y_test_full, avg_preds, 
                                   target_names=["clean", "defective"], zero_division=0))

    # Step 11: Save models and artifacts
    print("\n[Step 11/11] Saving trained models and artifacts...")
    joblib.dump(rf, os.path.join(MODEL_DIR, "random_forest_model.pkl"))
    joblib.dump(nn, os.path.join(MODEL_DIR, "neural_net_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(final_selected, os.path.join(MODEL_DIR, "selected_features.pkl"))
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))

    print("\n" + "="*70)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("="*70)
    print(f"Models saved to: {MODEL_DIR}")
    print(f"Total features selected: {len(final_selected)} (from {n_features} original)")
    print(f"Best model accuracy: {max(rf_acc, nn_acc, ensemble_acc if not ENABLE_FUZZY else fuzzy_acc):.4f}")
    print("="*70)


if __name__ == "__main__":
    import time
    start_time = time.time()
    main()
    elapsed = time.time() - start_time
    print(f"\nTotal execution time: {elapsed/60:.2f} minutes ({elapsed:.1f} seconds)")
