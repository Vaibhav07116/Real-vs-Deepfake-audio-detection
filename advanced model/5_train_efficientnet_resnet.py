import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, applications, Input
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

# --- Configuration ---
# ⬇️ Check this path is correct for your folder ⬇️
DATA_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\spectrograms" 

RESULTS_FILE = "data/dl_models_part2_results.csv"

# Image dimensions (Matching your old dataset)
IMG_HEIGHT = 128
IMG_WIDTH = 63  
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 1)

# Training settings
BATCH_SIZE = 32
EPOCHS = 10 

# --- Helper: Load Data ---
def load_dataset(split_name):
    print(f"Loading {split_name} data...")
    X = []
    y = []
    
    # Path logic
    if split_name == 'train':
        real_path = os.path.join(DATA_DIR, 'training', 'real')
        fake_path = os.path.join(DATA_DIR, 'training', 'fake')
    else:
        real_path = os.path.join(DATA_DIR, split_name, 'real')
        fake_path = os.path.join(DATA_DIR, split_name, 'fake')
    
    # Load Real (0)
    for f in tqdm(os.listdir(real_path)[:2000]): 
        if f.endswith('.npy'):
            try:
                data = np.load(os.path.join(real_path, f))
                if data.shape == (IMG_HEIGHT, IMG_WIDTH):
                    X.append(data)
                    y.append(0)
            except: pass
            
    # Load Fake (1)
    for f in tqdm(os.listdir(fake_path)[:2000]): 
        if f.endswith('.npy'):
            try:
                data = np.load(os.path.join(fake_path, f))
                if data.shape == (IMG_HEIGHT, IMG_WIDTH):
                    X.append(data)
                    y.append(1)
            except: pass
            
    X = np.array(X)
    y = np.array(y)
    
    if len(X) > 0:
        X = X[..., np.newaxis]
        
    return X, y

# --- ROBUST MODEL BUILDERS (The Fix) ---

def build_efficientnet():
    # 1. Define Input (1 Channel)
    inputs = Input(shape=INPUT_SHAPE)
    
    # 2. Adapter Layer: Learns to convert 1-channel to 3-channels
    x = layers.Conv2D(3, (3,3), padding='same')(inputs)
    
    # 3. Load Base Model SEPARATELY
    # We tell it to expect standard 3-channel input. This prevents the weight error.
    base_model = applications.EfficientNetB0(
        include_top=False, 
        weights='imagenet', 
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    base_model.trainable = False 
    
    # 4. Connect them
    # We pass our 'x' through the base model
    x = base_model(x, training=False)
    
    # 5. Classifier Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    return models.Model(inputs, outputs)

def build_resnet():
    # 1. Define Input (1 Channel)
    inputs = Input(shape=INPUT_SHAPE)
    
    # 2. Adapter Layer
    x = layers.Conv2D(3, (3,3), padding='same')(inputs)
    
    # 3. Load Base Model SEPARATELY
    base_model = applications.ResNet50(
        include_top=False, 
        weights='imagenet', 
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    base_model.trainable = False
    
    # 4. Connect them
    x = base_model(x, training=False)
    
    # 5. Classifier Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    return models.Model(inputs, outputs)

# --- Main Execution ---

# 1. Load Data
X_train, y_train = load_dataset('train')
X_test, y_test = load_dataset('testing') 

if len(X_train) == 0:
    print("❌ Error: No data loaded. Check DATA_DIR path.")
    exit()

# 2. Define models to train
model_builders = {
    "EfficientNetB0": build_efficientnet,
    "ResNet50": build_resnet
}

results = []

print("\n--- Starting Training for Missing Models ---")
os.makedirs("models", exist_ok=True)

for name, builder in model_builders.items():
    print(f"\nTraining {name}...")
    
    try:
        model = builder()
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        history = model.fit(X_train, y_train, 
                            epochs=10, 
                            batch_size=32, 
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
            "F1-Score": report['Fake']['f1-score'],
            "Precision": report['Fake']['precision'],
            "Recall": report['Fake']['recall']
        })
        
        model.save(f"models/dl_{name}.h5")
        print(f"✅ {name} Saved.")
        
    except Exception as e:
        print(f"❌ Error training {name}: {e}")

# Save results
if results:
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_FILE, index=False)
    print("\n=== Partial Results ===")
    print(results_df)
    