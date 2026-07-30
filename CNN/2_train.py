import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import EfficientNetB0
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --- Configuration ---
SPECTROGRAM_DIR = "D:\REAL VS DEEPFAKE AUDIO DETECTION\data\spectrograms"
LABELS = ["real", "fake"]

# --- CRITICAL: UPDATE THIS ---
# Check the output of 1_preprocess.py for 'Expected spectrogram shape: (128, XX)'
IMG_HEIGHT = 128 
IMG_WIDTH = 63  # <-- UPDATE THIS to match the number from script 1
# -----------------------------

def load_data_from_split(split_name):
    """Loads all spectrograms and labels for a given split (training, validation, etc.)"""
    X = [] # To store spectrograms
    y = [] # To store labels (0 for real, 1 for fake)
    
    print(f"Loading {split_name} data...")
    for label_index, label in enumerate(LABELS):
        label_dir = os.path.join(SPECTROGRAM_DIR, split_name, label)
        
        if not os.path.isdir(label_dir):
            print(f"Warning: Directory not found, skipping: {label_dir}")
            continue
            
        for filename in tqdm(os.listdir(label_dir)):
            if filename.endswith(".npy"):
                file_path = os.path.join(label_dir, filename)
                spectrogram = np.load(file_path)
                
                # Ensure correct shape
                if spectrogram.shape == (IMG_HEIGHT, IMG_WIDTH):
                    X.append(spectrogram)
                    y.append(label_index)
                else:
                    print(f"Skipping {filename}, unexpected shape: {spectrogram.shape}")
                    
    return np.array(X), np.array(y)

# --- 1. Load Data ---
X_train, y_train = load_data_from_split("training")
X_val, y_val = load_data_from_split("validation")
X_test, y_test = load_data_from_split("testing")

print(f"\nData loaded:")
print(f"Training samples:   {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Testing samples:    {len(X_test)}")

# --- 2. Preprocess Data for EfficientNet ---
# EfficientNet expects 3 channels (RGB). Our images are 1 channel (grayscale).
# We'll "stack" our 1-channel image 3 times to create a 3-channel image.
X_train = np.repeat(X_train[..., np.newaxis], 3, -1)
X_val = np.repeat(X_val[..., np.newaxis], 3, -1)
X_test = np.repeat(X_test[..., np.newaxis], 3, -1)

# Store the original labels for the classification report
y_test_labels = y_test 

# One-hot encode the labels (e.g., 0 -> [1, 0], 1 -> [0, 1])
y_train = to_categorical(y_train, num_classes=len(LABELS))
y_val = to_categorical(y_val, num_classes=len(LABELS))
y_test_categorical = to_categorical(y_test, num_classes=len(LABELS))

print(f"Data shape prepared for model: {X_train.shape}")

# --- 3. Build the Transfer Learning Model ---
print("\nBuilding the Transfer Learning model (EfficientNetB0)...")

# Define the input shapes
ORIGINAL_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3) # Our data's shape
TARGET_SHAPE = (224, 224, 3) # The shape EfficientNetB0 expects

# Load the pre-trained EfficientNetB0 model
# Tell it to expect the *target* (resized) shape
base_model = EfficientNetB0(
    include_top=False,
    weights='imagenet', 
    input_shape=TARGET_SHAPE  # <--- THIS IS THE FIX
)

# Freeze the base model layers
base_model.trainable = False

# Create our new model on top
# The Input layer accepts our *original* data
inputs = Input(shape=ORIGINAL_SHAPE) 

# Add a layer to resize our images to the target shape
x = tf.keras.layers.Resizing(TARGET_SHAPE[0], TARGET_SHAPE[1])(inputs)

# Run the (frozen) base model
# Now, base_model expects (224, 224, 3) and *gets* (224, 224, 3)
x = base_model(x, training=False) 

# Pool the output of the base model
x = GlobalAveragePooling2D()(x)

# Add a dropout layer for regularization
x = Dropout(0.5)(x) 

# Add our final prediction layer
outputs = Dense(len(LABELS), activation='softmax')(x)

# Create the new model
model = Model(inputs, outputs)

model.summary()

# --- 4. Compile and Train ---
print("Compiling model...")
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("Starting training...")
EPOCHS = 20 
BATCH_SIZE = 32

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val), # Use the validation set
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# --- 5. Evaluate on Test Set ---
print("\nTraining complete. Evaluating on the *test* set...")
loss, accuracy = model.evaluate(X_test, y_test_categorical)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")

# --- 6. Detailed Report (Classification Report & Confusion Matrix) ---
print("\nGenerating detailed report...")
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Classification Report:")
print(classification_report(y_test_labels, y_pred, target_names=LABELS))

print("Confusion Matrix:")
cm = confusion_matrix(y_test_labels, y_pred)
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=LABELS, yticklabels=LABELS)
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix_efficientnet.png')
print("Confusion matrix saved as 'confusion_matrix_efficientnet.png'")

# --- 7. Save the Model ---
print("Saving model...")
model.save("audio_deepfake_detector_efficientnet.h5")
print("Model saved as audio_deepfake_detector_efficientnet.h5")