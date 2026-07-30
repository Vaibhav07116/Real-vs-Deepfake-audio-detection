import librosa
import numpy as np
import os
import sys
import joblib  # For loading .joblib models
import pandas as pd

# --- Configuration ---
# These are the files created by 2_train_xgboost.py
MODEL_FILE = "audio_detector_xgboost.joblib" 
SCALER_FILE = "scaler_xgboost.joblib"
ENCODER_FILE = "label_encoder_xgboost.joblib"

# --- Feature Parameters (MUST MATCH THE 80-FEATURE SCRIPT) ---
SAMPLE_RATE = 16000
FIXED_DURATION_SEC = 2  # This was from your original dataset
N_MFCC = 40             # <-- This was 40 in the 80-feature script

# ==========================================================
# ⬇️ ⬇️ ⬇️   SET YOUR FILE PATH HERE   ⬇️ ⬇️ ⬇️
# ==========================================================
# Use a file from your ORIGINAL dataset's testing folder
# e.g., "dataset/testing/fake/your-test-file.wav"
AUDIO_FILE_TO_TEST = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\dataset\dataset3\Fake\Fake\Recording (2).wav" # Added 'r' for Windows paths
# ==========================================================


def extract_features(file_path):
    """
    Loads a single audio file and extracts the 80 MFCC features
    (40 mean + 40 std) to match the training data.
    """
    try:
        # 1. Load the audio file
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        
        # 2. Pad or truncate
        total_samples = FIXED_DURATION_SEC * sr
        if len(y) < total_samples:
            y = np.pad(y, (0, total_samples - len(y)), 'constant')
        else:
            y = y[:total_samples]

        # 3. Extract MFCCs (This is the 80-feature logic)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        
        # 4. Aggregate features (40 mean + 40 std = 80 features)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        
        # Concatenate all features
        all_features = np.concatenate((mfccs_mean, mfccs_std))
        
        return all_features
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def predict(audio_file_path, model, scaler, label_encoder):
    """
    Main prediction function.
    """
    features = extract_features(audio_file_path)
    
    if features is None:
        return "Error in preprocessing", 0
    
    # Reshape features to be a 2D array (1 sample, 80 features)
    features_reshaped = features.reshape(1, -1)
    
    # Scale the features using the *loaded* scaler
    features_scaled = scaler.transform(features_reshaped)
    
    # Get prediction (will be 0 or 1)
    predicted_encoded = model.predict(features_scaled)
    
    # Get probability
    prediction_probs = model.predict_proba(features_scaled)
    
    # Decode 0/1 back to "fake"/"real"
    predicted_label = label_encoder.inverse_transform(predicted_encoded)[0]
    
    # Get the confidence of the predicted class
    confidence = prediction_probs[0][predicted_encoded[0]]
    
    return predicted_label, confidence, prediction_probs[0]


# --- Main execution ---
if __name__ == "__main__":
    
    # --- 1. Check if files exist ---
    if not os.path.exists(MODEL_FILE):
        print(f"Error: Model file not found at {MODEL_FILE}")
        sys.exit(1)
    if not os.path.exists(SCALER_FILE):
        print(f"Error: Scaler file not found at {SCALER_FILE}")
        sys.exit(1)
    if not os.path.exists(ENCODER_FILE):
        print(f"Error: Encoder file not found at {ENCODER_FILE}")
        sys.exit(1)
    if not os.path.exists(AUDIO_FILE_TO_TEST):
        print(f"Error: Audio file not found at {AUDIO_FILE_TO_TEST}")
        sys.exit(1)
        
    # --- 2. Load the trained model, scaler, and encoder ---
    print(f"Loading model from {MODEL_FILE}...")
    try:
        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
        label_encoder = joblib.load(ENCODER_FILE)
    except Exception as e:
        print(f"Error loading model files: {e}")
        sys.exit(1)
        
    print("Model, scaler, and encoder loaded successfully.")
    
    # Get the label names from the encoder
    LABELS = label_encoder.classes_ # e.g., ['fake', 'real']

    # --- 3. Make prediction ---
    print(f"Analyzing {AUDIO_FILE_TO_TEST}...")
    label, conf, probs = predict(AUDIO_FILE_TO_TEST, model, scaler, label_encoder)
    
    # --- 4. Print the result ---
    print("\n--- PREDICTION RESULTS ---")
    print(f"File:         {AUDIO_FILE_TO_TEST}")
    print(f"Prediction:   {label.upper()}")
    print(f"Confidence:   {conf * 100:.2f}%")
    print("----------------------------")
    print(f"Raw probabilities:")
    print(f"  {LABELS[0]}: {probs[0] * 100:.2f}%")
    print(f"  {LABELS[1]}: {probs[1] * 100:.2f}%")
    print("----------------------------")