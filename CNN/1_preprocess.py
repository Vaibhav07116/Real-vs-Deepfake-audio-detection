import librosa
import numpy as np
import os
from tqdm import tqdm
import pandas as pd

# --- Configuration ---

# ====================================================================
# ⬇️ ⬇️ ⬇️   UPDATE THIS ONE LINE   ⬇️ ⬇️ ⬇️
# ====================================================================
# Put the FULL path to your unzipped ASVspoof folder here.
# Use an 'r' before the quotes to handle Windows backslashes.
# This should be the folder that *contains* ASVspoof2019_LA_cm_protocols, etc.
ABSOLUTE_PATH_TO_ASVSPOOF_FOLDER = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\dataset\dataset2"
# ====================================================================


# This dictionary now builds the full paths based on the line above
DATA_CONFIG = {
    'train': {
        'protocol_file': os.path.join(ABSOLUTE_PATH_TO_ASVSPOOF_FOLDER, 'ASVspoof2019_LA_cm_protocols', 'ASVspoof2019.LA.cm.train.trn.txt'),
        'audio_folder': os.path.join(ABSOLUTE_PATH_TO_ASVSPOOF_FOLDER, 'ASVspoof2019_LA_train', 'flac')
    },
    'validation': {
        'protocol_file': os.path.join(ABSOLUTE_PATH_TO_ASVSPOOF_FOLDER, 'ASVspoof2019_LA_cm_protocols', 'ASVspoof2019.LA.cm.dev.trl.txt'),
        'audio_folder': os.path.join(ABSOLUTE_PATH_TO_ASVSPOOF_FOLDER, 'ASVspoof2019_LA_dev', 'flac')
    },
    'testing': {
        'protocol_file': os.path.join(ABSOLUTE_PATH_TO_ASVSPOOF_FOLDER, 'ASVspoof2019_LA_cm_protocols', 'ASVspoof2019.LA.cm.eval.trl.txt'),
        'audio_folder': os.path.join(ABSOLUTE_PATH_TO_ASVSPOOF_FOLDER, 'ASVspoof2019_LA_eval', 'flac')
    }
}

OUTPUT_FILE = "data/asvspoof_features.csv" # This will still save to data/

# --- Feature Parameters (from our advanced script) ---
SAMPLE_RATE = 16000
FIXED_DURATION_SEC = 5 # ASVspoof files are longer, let's use 5 seconds
N_MFCC = 20
N_CHROMA = 12
N_CONTRAST = 7

def extract_features(file_path):
    """Loads an audio file and extracts a rich set of features."""
    try:
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        total_samples = FIXED_DURATION_SEC * sr
        if len(y) < total_samples:
            y = np.pad(y, (0, total_samples - len(y)), 'constant')
        else:
            y = y[:total_samples]

        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=N_CHROMA)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=N_CONTRAST - 1)
        zcr = librosa.feature.zero_crossing_rate(y)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        
        features = np.array([
            np.mean(mfccs), np.std(mfccs),
            np.mean(chroma), np.std(chroma),
            np.mean(contrast), np.std(contrast),
            np.mean(zcr), np.std(zcr),
            np.mean(rolloff), np.std(rolloff)
        ])
        mfccs_mean = np.mean(mfccs, axis=1)
        all_features = np.concatenate((features, mfccs_mean))
        return all_features
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# --- Main processing loop ---
print("Starting ADVANCED feature extraction on ASVspoof 2019...")
os.makedirs("data", exist_ok=True)
all_data = []

for split_name, config in DATA_CONFIG.items():
    print(f"\nProcessing: {split_name} data...")
    protocol_file = config['protocol_file']
    audio_folder = config['audio_folder']
    
    # Read the protocol file
    try:
        df_protocol = pd.read_csv(protocol_file, sep=' ', header=None,
                                  names=['speaker_id', 'filename', 'system_id', 'attack_type', 'label'])
    except Exception as e:
        print(f"Error reading {protocol_file}: {e}")
        print("Please make sure the file is in the correct location (inside data/dataset3/...).")
        continue

    # Loop through the protocol file rows
    for index, row in tqdm(df_protocol.iterrows(), total=df_protocol.shape[0]):
        filename = row['filename']
        label = row['label']
        
        # Map "bonafide" -> "real", "spoof" -> "fake"
        label_name = "real" if label == "bonafide" else "fake"
        
        file_path = os.path.join(audio_folder, f"{filename}.flac")
        
        if not os.path.exists(file_path):
            print(f"Warning: File not found {file_path}")
            continue
            
        features = extract_features(file_path)
        
        if features is not None:
            row_data = {
                'split': split_name,
                'label': label_name,
                'file': filename,
            }
            for i in range(len(features)):
                row_data[f'feat_{i}'] = features[i]
            
            all_data.append(row_data)

# Convert the list of dictionaries to a pandas DataFrame
print("\nSaving new features to CSV...")
df = pd.DataFrame(all_data)
df.to_csv(OUTPUT_FILE, index=False)

print(f"--- Feature Extraction Complete ---")
print(f"All features saved to {OUTPUT_FILE}")