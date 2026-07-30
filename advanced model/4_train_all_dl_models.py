import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, applications, Input
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

import shutil

# Clear the Keras cache folder
cache_dir = os.path.join(os.path.expanduser('~'), '.keras')
if os.path.exists(cache_dir):
    print(f"Clearing Keras cache at {cache_dir}...")
    shutil.rmtree(cache_dir)
    print("Cache cleared. Weights will be re-downloaded.")

# --- Configuration ---

# ⬇️ PASTE THE PATH TO YOUR .NPY FOLDER HERE ⬇️
# This folder should contain 'train', 'validation', and 'testing' subfolders
DATA_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\spectrograms"

RESULTS_FILE = "data/dl_model_comparison_results.csv"

# Image dimensions (Must match what you generated)
IMG_HEIGHT = 128
IMG_WIDTH = 63 # Default for 4 seconds of audio
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 1) # 1 channel (grayscale)

# Training settings
BATCH_SIZE = 32
EPOCHS = 10 
MAX_FILES_PER_CLASS = 3000 # Limit to avoid running out of RAM. Set to None for full dataset.

# --- Helper: Load Data ---
def load_dataset(split_name):
    """Loads .npy files from a split folder into RAM"""
    print(f"Loading {split_name} data from {DATA_DIR}...")
    X = []
    y = []
    
    # Define paths
    real_path = os.path.join(DATA_DIR, split_name, 'real')
    fake_path = os.path.join(DATA_DIR, split_name, 'fake')
    
    # Check if folders exist
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        print(f"ERROR: Could not find folders: {real_path} or {fake_path}")
        return np.array([]), np.array([])

    # Load Real (Label 0)
    print(f"  Loading Real files...")
    files = [f for f in os.listdir(real_path) if f.endswith('.npy')]
    if MAX_FILES_PER_CLASS: files = files[:MAX_FILES_PER_CLASS]
    
    for f in tqdm(files):
        X.append(np.load(os.path.join(real_path, f)))
        y.append(0)
            
    # Load Fake (Label 1)
    print(f"  Loading Fake files...")
    files = [f for f in os.listdir(fake_path) if f.endswith('.npy')]
    if MAX_FILES_PER_CLASS: files = files[:MAX_FILES_PER_CLASS]

    for f in tqdm(files):
        X.append(np.load(os.path.join(fake_path, f)))
        y.append(1)
            
    X = np.array(X)
    y = np.array(y)
    
    # Reshape for CNN (add channel dim): (N, 128, 125, 1)
    if len(X) > 0:
        X = X[..., np.newaxis]
        
    return X, y

# --- 1. Define the 6 Models ---

def build_simple_cnn():
    model = models.Sequential([
        Input(shape=INPUT_SHAPE),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

def build_efficientnet():
    # EfficientNet expects 3 channels, we have 1.
    inputs = Input(shape=INPUT_SHAPE)
    x = layers.Conv2D(3, (3,3), padding='same')(inputs) # Convert 1ch -> 3ch
    base_model = applications.EfficientNetB0(include_top=False, weights='imagenet', input_tensor=x)
    base_model.trainable = False # Freeze base for speed
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inputs, outputs)

def build_resnet():
    inputs = Input(shape=INPUT_SHAPE)
    x = layers.Conv2D(3, (3,3), padding='same')(inputs)
    base_model = applications.ResNet50(include_top=False, weights='imagenet', input_tensor=x)
    base_model.trainable = False
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inputs, outputs)

def build_lstm():
    # Treat image as sequence: (Time, Freq) -> (125, 128)
    inputs = Input(shape=INPUT_SHAPE)
    # Remove channel dim and reshape
    x = layers.Reshape((IMG_WIDTH, IMG_HEIGHT))(inputs) 
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inputs, outputs)

def build_gru():
    inputs = Input(shape=INPUT_SHAPE)
    x = layers.Reshape((IMG_WIDTH, IMG_HEIGHT))(inputs)
    x = layers.GRU(64)(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inputs, outputs)

def build_cnn_lstm():
    inputs = Input(shape=INPUT_SHAPE)
    # CNN layers to extract features
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2,2))(x) # Shape becomes (64, 62, 32)
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x) # Shape becomes (32, 31, 64)
    
    # Reshape for LSTM: (Batch, Time, Features)
    # We want to keep the Time dimension (width)
    # Current shape is roughly (Height=32, Width=31, Filters=64)
    # We need (Time=31, Features=32*64)
    # Note: Dimensions might vary slightly based on padding, so we use -1
    target_shape = (x.shape[2], -1) 
    x = layers.Reshape(target_shape)(x) 
    
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inputs, outputs)

# --- Main Execution ---

# 1. Load Data
# Note: We use 'train' for training and 'testing' for validation/evaluation
X_train, y_train = load_dataset('training')
X_test, y_test = load_dataset('testing') 

if len(X_train) == 0 or len(X_test) == 0:
    print("❌ Error: No data loaded. Please check your DATA_DIR path.")
    exit()

print(f"\nFinal Training Shape: {X_train.shape}")
print(f"Final Test Shape: {X_test.shape}")

model_builders = {
    "Simple CNN": build_simple_cnn,
    "EfficientNetB0": build_efficientnet,
    "ResNet50": build_resnet,
    "LSTM": build_lstm,
    "GRU": build_gru,
    "CNN-LSTM Hybrid": build_cnn_lstm
}

results = []

print("\n--- Starting Deep Learning Benchmark ---")
os.makedirs("models", exist_ok=True)

for name, builder in model_builders.items():
    print(f"\nTraining {name}...")
    
    try:
        # Build & Compile
        model = builder()
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        # Train
        history = model.fit(X_train, y_train, 
                            epochs=EPOCHS, 
                            batch_size=BATCH_SIZE, 
                            validation_data=(X_test, y_test),
                            verbose=1)
        
        # Evaluate
        y_pred_prob = model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=['Real', 'Fake'], output_dict=True)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "F1-Score (Fake)": report['Fake']['f1-score'],
            "Precision (Fake)": report['Fake']['precision'],
            "Recall (Fake)": report['Fake']['recall']
        })
        
        # Save model
        model.save(f"models/dl_{name.replace(' ','_')}.h5")
        print(f"✅ {name} finished. Accuracy: {acc:.2%}")
        
    except Exception as e:
        print(f"⚠️ Error training {name}: {e}")

# --- Save Results ---
results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
results_df.to_csv(RESULTS_FILE, index=False)

print("\n=== FINAL DL LEADERBOARD ===")
print(results_df.to_string(formatters={'Accuracy': '{:.2%}'.format}))
print(f"\nResults saved to {RESULTS_FILE}")