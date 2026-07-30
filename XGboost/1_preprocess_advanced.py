import librosa
import numpy as np
import os
from tqdm import tqdm
import pandas as pd

# --- Configuration ---
BASE_DATA_DIR ="D:\REAL VS DEEPFAKE AUDIO DETECTION\dataset\dataset3"
OUTPUT_FILE = "data/audio_features_advanced.csv" # New output file
SPLITS = ["training", "testing", "validation"]
LABELS = ["real", "fake"]

# --- Feature Parameters ---
SAMPLE_RATE = 16000
FIXED_DURATION_SEC = 2
N_MFCC = 20 # We'll use 20 MFCCs
N_CHROMA = 12 # 12 pitch classes
N_CONTRAST = 7 # 7 spectral contrast bands

def extract_features(file_path):
    """Loads an audio file and extracts a rich set of features."""
    try:
        # 1. Load the audio file
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        
        # 2. Pad or truncate
        total_samples = FIXED_DURATION_SEC * sr
        if len(y) < total_samples:
            y = np.pad(y, (0, total_samples - len(y)), 'constant')
        else:
            y = y[:total_samples]

        # 3. Extract features
        # MFCCs (captures timbre) 
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        # Chroma (captures pitch/harmony) 
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=N_CHROMA)
        # Spectral Contrast (captures spectral peaks and valleys)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=N_CONTRAST - 1)
        # Zero-Crossing Rate (captures "noisiness") 
        zcr = librosa.feature.zero_crossing_rate(y)
        # Spectral Rolloff (captures "brightness")
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        
        # 4. Aggregate features over time (mean and std)
        # We take the mean and std of the main feature groups
        features = np.array([
            np.mean(mfccs), np.std(mfccs),
            np.mean(chroma), np.std(chroma),
            np.mean(contrast), np.std(contrast),
            np.mean(zcr), np.std(zcr),
            np.mean(rolloff), np.std(rolloff)
        ])
        
        # Also add the per-coefficient means for MFCCs (a very powerful feature)
        mfccs_mean = np.mean(mfccs, axis=1)
        
        # Concatenate all features into one vector
        all_features = np.concatenate((features, mfccs_mean))
        
        return all_features
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# --- Main processing loop ---
print("Starting ADVANCED feature extraction (for XGBoost)...")
os.makedirs("data", exist_ok=True)

all_data = [] # This list will hold all our data

for split in SPLITS:
    for label_name in LABELS:
        source_dir = os.path.join(BASE_DATA_DIR, split, label_name)
        
        if not os.path.isdir(source_dir):
            print(f"Warning: Directory not found, skipping: {source_dir}")
            continue

        print(f"\nProcessing: {split}/{label_name}...")
        for filename in tqdm(os.listdir(source_dir)):
            if filename.endswith(".wav"):
                file_path = os.path.join(source_dir, filename)
                features = extract_features(file_path)
                
                if features is not None:
                    # Create a dictionary for this row
                    row_data = {
                        'split': split,
                        'label': label_name,
                        'file': filename,
                    }
                    # Add all features with unique names
                    for i in range(len(features)):
                        row_data[f'feat_{i}'] = features[i]
                    
                    all_data.append(row_data)

# Convert the list of dictionaries to a pandas DataFrame
print("\nSaving advanced features to CSV...")
df = pd.DataFrame(all_data)
df.to_csv(OUTPUT_FILE, index=False)

print(f"--- Feature Extraction Complete ---")
print(f"All features saved to {OUTPUT_FILE}")