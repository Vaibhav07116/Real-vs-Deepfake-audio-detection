import pandas as pd
import numpy as np
import os
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# --- Configuration (LOCKED PATHS) ---
PROJECT_ROOT = r"D:\REAL VS DEEPFAKE AUDIO DETECTION"

# 1. Paths
FEATURE_FILE = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\audio_features.csv"
MODELS_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\advanced model\Models"
SPECTROGRAM_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\spectrograms"

# 2. Specific Models to Combine
MODEL_A_NAME = "Gradient_Boosting"
MODEL_B_NAME = "Random_Forest"

# Image Settings
IMG_HEIGHT = 128
IMG_WIDTH = 63  

def get_model_loader(model_name):
    print(f"  Looking for {model_name}...")
    
    # Try ML path (checking various naming conventions)
    candidates = [
        os.path.join(MODELS_DIR, f"{model_name}.joblib"),
        os.path.join(MODELS_DIR, f"{model_name.replace('_', ' ')}.joblib"), # "Random Forest" vs "Random_Forest"
        os.path.join(MODELS_DIR, f"{model_name.replace(' ', '_')}.joblib")
    ]
    
    for path in candidates:
        if os.path.exists(path):
            return joblib.load(path), "ML"
    
    # Try DL path
    dl_path = os.path.join(MODELS_DIR, f"dl_{model_name.replace(' ', '_')}.h5")
    if os.path.exists(dl_path):
        return tf.keras.models.load_model(dl_path), "DL"
        
    return None, None

# --- Main Execution ---
print(f"--- Hybrid Model: {MODEL_A_NAME} + {MODEL_B_NAME} ---")

model_a, type_a = get_model_loader(MODEL_A_NAME)
model_b, type_b = get_model_loader(MODEL_B_NAME)

if not model_a:
    print(f"❌ Error: Could not find model file for '{MODEL_A_NAME}'. Check {MODELS_DIR}")
    exit()
if not model_b:
    print(f"❌ Error: Could not find model file for '{MODEL_B_NAME}'. Check {MODELS_DIR}")
    exit()

# Load Scaler (Tree models strictly don't need it, but we trained on scaled data, so we must use it)
scaler_path = os.path.join(PROJECT_ROOT, "scaler_xgboost.joblib")
scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
if scaler is None:
    print("⚠️ Warning: Scaler not found. Using unscaled data (might affect accuracy).")

# --- LOAD DATA ---
print(f"Loading Test Data from {FEATURE_FILE}...")
df_all = pd.read_csv(FEATURE_FILE)
df_test = df_all[(df_all['split'] == 'testing') | (df_all['split'] == 'validation')]

# Drop duplicates
df_test = df_test.drop_duplicates(subset='file', keep='first')
ml_data_map = df_test.set_index('file').to_dict('index')

probs_combined = []
y_true_aligned = []
count = 0

print(f"Evaluating files...")

for filename, row in tqdm(ml_data_map.items()):
    # Get Label
    label_str = str(row['label']).lower()
    label = 1 if label_str in ['real', 'bonafide'] else 0
    
    # --- Prediction A ---
    prob_a = None
    if type_a == "ML":
        feats = [v for k,v in row.items() if k.startswith('feat_') or k.startswith('mfcc_')]
        feats = np.array(feats).reshape(1, -1)
        if scaler: feats = scaler.transform(feats)
        try: prob_a = model_a.predict_proba(feats)[:, 1][0]
        except: prob_a = float(model_a.predict(feats)[0])
    else: # DL
        # (DL Logic preserved just in case you swap models later)
        paths = [
            os.path.join(SPECTROGRAM_DIR, "testing", label_str, filename + ".npy"),
            os.path.join(SPECTROGRAM_DIR, "training", label_str, filename + ".npy"),
            os.path.join(SPECTROGRAM_DIR, filename + ".npy")
        ]
        for p in paths:
            if os.path.exists(p):
                try:
                    spec = np.load(p)
                    if spec.shape == (IMG_HEIGHT, IMG_WIDTH):
                        spec = spec[np.newaxis, ..., np.newaxis]
                        prob_a = float(model_a.predict(spec, verbose=0)[0][0])
                        break
                except: pass

    # --- Prediction B ---
    prob_b = None
    if type_b == "ML":
        feats = [v for k,v in row.items() if k.startswith('feat_') or k.startswith('mfcc_')]
        feats = np.array(feats).reshape(1, -1)
        if scaler: feats = scaler.transform(feats)
        try: prob_b = model_b.predict_proba(feats)[:, 1][0]
        except: prob_b = float(model_b.predict(feats)[0])
    else: # DL
        paths = [
            os.path.join(SPECTROGRAM_DIR, "testing", label_str, filename + ".npy"),
            os.path.join(SPECTROGRAM_DIR, "training", label_str, filename + ".npy"),
            os.path.join(SPECTROGRAM_DIR, filename + ".npy")
        ]
        for p in paths:
            if os.path.exists(p):
                try:
                    spec = np.load(p)
                    if spec.shape == (IMG_HEIGHT, IMG_WIDTH):
                        spec = spec[np.newaxis, ..., np.newaxis]
                        prob_b = float(model_b.predict(spec, verbose=0)[0][0])
                        break
                except: pass

    # --- Combine ---
    if prob_a is not None and prob_b is not None:
        avg_prob = (prob_a + prob_b) / 2
        probs_combined.append(avg_prob)
        y_true_aligned.append(label)
        count += 1

if count == 0:
    print("❌ Error: No predictions made.")
    exit()

preds = (np.array(probs_combined) > 0.5).astype(int)
acc = accuracy_score(y_true_aligned, preds)

print("\n" + "="*40)
print(f"🏆 Hybrid Result ({MODEL_A_NAME} + {MODEL_B_NAME})")
print(f"✅ Accuracy: {acc:.4%}")
print("="*40)