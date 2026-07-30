import pandas as pd
import numpy as np
import os
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import warnings

# Silence the annoying feature name warnings
warnings.filterwarnings('ignore')

# --- Configuration ---
PROJECT_ROOT = r"D:\REAL VS DEEPFAKE AUDIO DETECTION"

# 1. USE THE CSV (The "Master List")
FEATURE_FILE = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\audio_features.csv"

# 2. Models Folder
MODELS_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\advanced model\Models"

# 3. Spectrograms Folder
SPECTROGRAM_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\spectrograms"

# 4. Leaderboard File
TOP_6_FILE = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\FINAL_TOP_6_MODELS.csv"

# Image Settings
IMG_HEIGHT = 128
IMG_WIDTH = 63  

def get_target_models():
    if not os.path.exists(TOP_6_FILE):
        print(f"❌ Error: Leaderboard file not found at {TOP_6_FILE}")
        exit()
    df = pd.read_csv(TOP_6_FILE)
    df = df[df['Model'] != "ML Greedy Ensemble"]
    return df.iloc[0]['Model'], df.iloc[1]['Model'] # Rank 1 & 2

def get_model_loader(model_name):
    print(f"  Looking for {model_name}...")
    
    ml_path = os.path.join(MODELS_DIR, f"{model_name}.joblib")
    if not os.path.exists(ml_path):
        ml_path = os.path.join(MODELS_DIR, f"{model_name.replace(' ', '_')}.joblib")
    if os.path.exists(ml_path):
        return joblib.load(ml_path), "ML"
    
    dl_path = os.path.join(MODELS_DIR, f"dl_{model_name.replace(' ', '_')}.h5")
    if os.path.exists(dl_path):
        return tf.keras.models.load_model(dl_path), "DL"
        
    return None, None

# --- Main Execution ---
print("--- Hybrid Model 1 (Rank 1 + Rank 2) ---")

name_a, name_b = get_target_models()
print(f"🔥 Combining: {name_a} AND {name_b}")

model_a, type_a = get_model_loader(name_a)
model_b, type_b = get_model_loader(name_b)

if not model_a or not model_b:
    print(f"❌ Error: Could not load models. Check {MODELS_DIR}")
    exit()

scaler_path = os.path.join(PROJECT_ROOT, "scaler_xgboost.joblib")
scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

# --- LOAD DATA ---
print(f"Loading Test Data from {FEATURE_FILE}...")
df_all = pd.read_csv(FEATURE_FILE)
df_test = df_all[(df_all['split'] == 'testing') | (df_all['split'] == 'validation')]

# Drop duplicates to avoid mapping errors
df_test = df_test.drop_duplicates(subset='file', keep='first')
ml_data_map = df_test.set_index('file').to_dict('index')

probs_combined = []
y_true_aligned = []
count = 0

print(f"Evaluating files...")

for filename, row in tqdm(ml_data_map.items()):
    
    # --- FIX IS HERE: MATCH TRAINING LABELS ---
    # Training likely used LabelEncoder: Fake (f) = 0, Real (r) = 1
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
print(f"🏆 Hybrid 1 Result ({name_a} + {name_b})")
print(f"✅ Accuracy: {acc:.4%}")
print("="*40)