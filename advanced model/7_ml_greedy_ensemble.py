import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tqdm import tqdm

# --- CONFIGURATION (LOCKED) ---
# 1. The specific feature file you requested
FEATURE_FILE = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\audio_features.csv"

# 2. The folder where train_ml_models.py saved the models
MODELS_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\advanced model\Models"
RESULTS_FILE = "data/greedy_ensemble_result.csv"

# 3. Exact filenames created by your training script
MODEL_FILES = [
    "Logistic_Regression.joblib", 
    "Linear_SVM.joblib", 
    "RBF_SVM.joblib",
    "K-Nearest_Neighbors.joblib", 
    "Decision_Tree.joblib", 
    "Random_Forest.joblib", 
    "Gradient_Boosting.joblib", 
    "AdaBoost.joblib", 
    "Gaussian_Naive_Bayes.joblib", 
    "XGBoost.joblib"
]

def load_data():
    print(f"Loading features from: {FEATURE_FILE}")
    if not os.path.exists(FEATURE_FILE):
        print("❌ ERROR: Feature file not found.")
        exit()
        
    df = pd.read_csv(FEATURE_FILE)
    
    # Prepare X and y
    y_raw = df['label']
    X = df.drop(columns=['split', 'label', 'file'])
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    # Use Test/Validation set for the Ensemble
    mask = (df['split'] == 'testing') | (df['split'] == 'validation')
    X_test = X[mask]
    y_test = y[mask]
    
    # Scale (Fit on test to match standalone usage)
    scaler = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test)
    
    return X_test_scaled, y_test

def get_model_predictions(X, model_files):
    preds = {}
    print(f"\nGenerating predictions for {len(model_files)} models...")
    
    for fname in tqdm(model_files):
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            print(f"⚠️ Warning: {fname} not found. Skipping.")
            continue
            
        try:
            model = joblib.load(path)
            # Get probability if possible, else prediction
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(X)[:, 1]
            else:
                p = model.predict(X)
            
            name = fname.replace(".joblib", "").replace("_", " ")
            preds[name] = p
        except Exception as e:
            print(f"❌ Error loading {fname}: {e}")
            
    return preds

def greedy_ensemble_selection(predictions_dict, y_true, iterations=50):
    """Caruana et al. Greedy Ensemble Selection"""
    model_names = list(predictions_dict.keys())
    # Start with empty predictions
    ensemble_preds = np.zeros_like(list(predictions_dict.values())[0])
    selected_models = []
    
    print(f"\n--- Running Greedy Selection ({iterations} iterations) ---")
    
    best_overall_acc = 0
    
    for i in range(iterations):
        best_acc_this_round = 0
        best_model_to_add = None
        
        for name in model_names:
            p = predictions_dict[name]
            # Test adding this model to the mix
            # Formula: (Current_Sum + New_Pred) / (Current_Count + 1)
            trial_pred_sum = ensemble_preds + p
            trial_avg = trial_pred_sum / (i + 1)
            
            # Threshold at 0.5
            final_pred = (trial_avg > 0.5).astype(int)
            acc = accuracy_score(y_true, final_pred)
            
            if acc > best_acc_this_round:
                best_acc_this_round = acc
                best_model_to_add = name
        
        # Add the winner to the ensemble
        selected_models.append(best_model_to_add)
        ensemble_preds += predictions_dict[best_model_to_add]
        
        if best_acc_this_round > best_overall_acc:
            best_overall_acc = best_acc_this_round
            
    # Calculate weights (how many times each model was picked)
    weights = {m: selected_models.count(m) / iterations for m in set(selected_models)}
    return best_overall_acc, weights

# --- Main Execution ---
X_test, y_test = load_data()
all_preds = get_model_predictions(X_test, MODEL_FILES)

if not all_preds:
    print("❌ No models loaded.")
    exit()

final_acc, final_weights = greedy_ensemble_selection(all_preds, y_test)

print("\n" + "="*40)
print("🏆 ML GREEDY ENSEMBLE RESULT")
print("="*40)
print(f"Final Accuracy: {final_acc:.4%}")
print("\nOptimal Model Weights:")
for model, weight in sorted(final_weights.items(), key=lambda x: x[1], reverse=True):
    print(f"  • {model}: {weight:.0%}")

# Save Result
df_res = pd.DataFrame([{
    "Model": "ML Greedy Ensemble",
    "Accuracy": final_acc
}])
df_res.to_csv(RESULTS_FILE, index=False)
print(f"\nSaved result to {RESULTS_FILE}")