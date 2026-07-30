import tensorflow as tf
import librosa
import librosa.display
import numpy as np
import os
import sys

# --- Configuration (MUST MATCH TRAINING) ---
MODEL_PATH = "audio_deepfake_detector_efficientnet.h5"
LABELS = ["real", "fake"]

# --- Spectrogram Parameters (MUST MATCH TRAINING) ---
SAMPLE_RATE = 16000    
N_FFT = 2048           
HOP_LENGTH = 512       
N_MELS = 128           
FIXED_DURATION_SEC = 2

# --- Model Input Shape (MUST MATCH TRAINING) ---
# This is (height, width)
IMG_HEIGHT = 128 
IMG_WIDTH = 63  # <-- UPDATE THIS to match the number from your training scripts
# ------------------------------------------------

# ==========================================================
# ⬇️ ⬇️ ⬇️   SET YOUR FILE PATH HERE   ⬇️ ⬇️ ⬇️
# ==========================================================
AUDIO_FILE_TO_TEST = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\dataset\dataset3\Real\Real\Recording (5).wav"
# ==========================================================


EXPECTED_SHAPE = (IMG_HEIGHT, IMG_WIDTH)


def create_spectrogram(file_path):
    """
    Loads a single audio file and converts it to a log-mel spectrogram,
    using the *exact* same settings as the training process.
    """
    try:
        # 1. Load the audio file
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        
        # 2. Pad or truncate to exactly FIXED_DURATION_SEC
        total_samples = FIXED_DURATION_SEC * sr
        if len(y) < total_samples:
            y = np.pad(y, (0, total_samples - len(y)), 'constant')
        else:
            y = y[:total_samples]

        # 3. Create the mel spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr,
                                           n_fft=N_FFT,
                                           hop_length=HOP_LENGTH,
                                           n_mels=N_MELS)

        # 4. Convert to decibels (log scale)
        S_db = librosa.power_to_db(S, ref=np.max)

        # 5. Normalize (scale between 0 and 1 for the CNN)
        S_db_normalized = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-6)
        
        # 6. Check shape and fix if necessary
        if S_db_normalized.shape != EXPECTED_SHAPE:
            S_db_normalized = librosa.util.fix_length(S_db_normalized, size=EXPECTED_SHAPE[1], axis=1)

        return S_db_normalized
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def predict(audio_file_path, model):
    """
    Main prediction function.
    1. Creates spectrogram
    2. Reshapes it
    3. Feeds it to the model
    4. Returns the prediction
    """
    spectrogram = create_spectrogram(audio_file_path)
    
    if spectrogram is None:
        return "Error in preprocessing", 0
    
    # Reshape for the model: (1, height, width, channels)
    spectrogram_reshaped = spectrogram.reshape(1, IMG_HEIGHT, IMG_WIDTH, 1)
    
    # Get prediction (will be an array of probabilities)
    prediction_probs = model.predict(spectrogram_reshaped)
    
    # Get the index of the highest probability
    predicted_index = np.argmax(prediction_probs[0])
    
    # Get the label and confidence
    predicted_label = LABELS[predicted_index]
    confidence = prediction_probs[0][predicted_index]
    
    return predicted_label, confidence, prediction_probs[0]


# --- Main execution ---
if __name__ == "__main__":
    
    # --- 1. Check if files exist ---
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        sys.exit(1)
        
    if not os.path.exists(AUDIO_FILE_TO_TEST):
        print(f"Error: Audio file not found at {AUDIO_FILE_TO_TEST}")
        sys.exit(1)
        
    # --- 2. Load the trained model ---
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
        
    print("Model loaded successfully.")

    # --- 3. Make prediction ---
    print(f"Analyzing {AUDIO_FILE_TO_TEST}...")
    label, conf, probs = predict(AUDIO_FILE_TO_TEST, model)
    
    # --- 4. Print the result ---
    print("\n--- PREDICTION RESULTS ---")
    print(f"File:         {AUDIO_FILE_TO_TEST}")
    print(f"Prediction:   {label.upper()}")
    print(f"Confidence:   {conf * 100:.2f}%")
    print("----------------------------")
    print(f"Raw probabilities:")
    print(f"  Real: {probs[0] * 100:.2f}%")
    print(f"  Fake: {probs[1] * 100:.2f}%")
    print("----------------------------")