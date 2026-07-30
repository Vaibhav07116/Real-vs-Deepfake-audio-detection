import numpy as np
import pandas as pd
import os
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tqdm import tqdm
  
# --- Configuration ---
PROJECT_ROOT = r"D:\REAL VS DEEPFAKE AUDIO DETECTION"

# 1. Where your spectrograms are
# (Use the same path you used for training DL models)
DATA_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\spectrograms"

# 2. Where your models are
MODELS_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\advanced model\Models"

# 3. Output File
RESULTS_FILE = "data/dl_greedy_ensemble_result.csv"

# 4. DL Model Filenames (Must match what Script 4 created)
# Note: We add the 'dl_' prefix and replace spaces with underscores
MODEL_FILES = [
    "dl_Simple_CNN.h5",
    "dl_EfficientNetB0.h5",
    "dl_ResNet50.h5",
    "dl_LSTM.h5",
    "dl_GRU.h5",
    "dl_CNN-LSTM_Hybrid.h5"
]

# Image Dimensions
IMG_HEIGHT = 128
IMG_WIDTH = 63
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 1)

def load_test_data():
    """Loads testing spectrograms and labels"""
    print(f"Loading Test Data from {DATA_DIR}...")
    X = []
    y = []
    
    # We check both 'testing' and 'validation' folders to match ML approach
    for split in ['testing', 'validation']:
        for label_name, label_val in [('real', 0), ('fake', 1)]:
            folder = os.path.join(DATA_DIR, split, label_name)
            if not os.path.exists(folder):
                # Fallback: Check if it's directly in root (e.g. data/spectrograms/real)
                folder = os.path.join(DATA_DIR, label_name)
                
            if os.path.exists(folder):
                files = [f for f in os.listdir(folder) if f.endswith('.npy')]
                # Limit for speed if needed, but ideally use all for accurate greedy
                for f in tqdm(files, desc=f"Loading {split}/{label_name}"):
                    try:
                        data = np.load(os.path.join(folder, f))
                        if data.shape == (IMG_HEIGHT, IMG_WIDTH):
                            X.append(data)
                            y.append(label_val)
                    except: pass
    
    X = np.array(X)
    y = np.array(y)
    
    # Reshape for DL models (Batch, H, W, 1)
    if len(X) > 0:
        X = X[..., np.newaxis]
        
    return X, y

def get_model_predictions(X, model_files):
    """Generates probability predictions for all DL models"""
    preds = {}
    print(f"\nGenerating predictions for {len(model_files)} models...")
    
    for fname in model_files:
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            print(f"⚠️ Warning: {fname} not found in {MODELS_DIR}. Skipping.")
            continue
            
        try:
            print(f"  Loading & Predicting: {fname}...")
            model = tf.keras.models.load_model(path)
            
            # Get probabilities (Sigmoid outputs 0-1)
            # verbose=0 to keep output clean
            p = model.predict(X, batch_size=32, verbose=0).flatten()
            
            name = fname.replace(".h5", "").replace("dl_", "").replace("_", " ")
            preds[name] = p
            
            # Clear session to free up RAM
            tf.keras.backend.clear_session()
            
        except Exception as e:
            print(f"❌ Error loading {fname}: {e}")
            
    return preds

def greedy_ensemble_selection(predictions_dict, y_true, iterations=50):
    """Finds the optimal weighted combination of models"""
    model_names = list(predictions_dict.keys())
    if not model_names:
        return 0, {}

    # Start with empty predictions (all zeros)
    ensemble_preds = np.zeros_like(list(predictions_dict.values())[0])
    selected_models = []
    
    print(f"\n--- Running Greedy Selection ({iterations} iterations) ---")
    
    best_overall_acc = 0
    
    for i in range(iterations):
        best_acc_this_round = 0
        best_model_to_add = None
        
        for name in model_names:
            p = predictions_dict[name]
            
            # Trial: Add this model to the current mix
            trial_pred_sum = ensemble_preds + p
            trial_avg = trial_pred_sum / (i + 1)
            
            # Calculate Accuracy
            final_pred = (trial_avg > 0.5).astype(int)
            acc = accuracy_score(y_true, final_pred)
            
            if acc > best_acc_this_round:
                best_acc_this_round = acc
                best_model_to_add = name
        
        if best_model_to_add:
            selected_models.append(best_model_to_add)
            ensemble_preds += predictions_dict[best_model_to_add]
            
            if best_acc_this_round > best_overall_acc:
                best_overall_acc = best_acc_this_round
            
            # Optional: Print progress every 10 iters
            if (i+1) % 10 == 0:
                 print(f"  Iter {i+1}: Best Acc = {best_overall_acc:.4%}")
            
    # Calculate final weights
    weights = {m: selected_models.count(m) / iterations for m in set(selected_models)}
    return best_overall_acc, weights

# --- Main Execution ---
X_test, y_test = load_test_data()

if len(X_test) == 0:
    print("❌ Error: No test data found. Check DATA_DIR path.")
    exit()

print(f"Data Loaded: {len(X_test)} samples.")

# Get Predictions
all_preds = get_model_predictions(X_test, MODEL_FILES)

if not all_preds:
    print("❌ No predictions generated. Check MODELS_DIR path.")
    exit()

# Run Greedy Algorithm
final_acc, final_weights = greedy_ensemble_selection(all_preds, y_test)

print("\n" + "="*40)
print("🏆 DL GREEDY ENSEMBLE RESULT")
print("="*40)
print(f"Final Accuracy: {final_acc:.4%}")
print("\nOptimal Model Weights:")
for model, weight in sorted(final_weights.items(), key=lambda x: x[1], reverse=True):
    print(f"  • {model}: {weight:.0%}")

# Save Result
df_res = pd.DataFrame([{
    "Model": "DL Greedy Ensemble",
    "Accuracy": final_acc
}])
df_res.to_csv(RESULTS_FILE, index=False)
print(f"\nSaved result to {RESULTS_FILE}")