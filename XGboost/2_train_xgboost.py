import pandas as pd
import numpy as np
import xgboost as xgb  # <-- The paper's winning model
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# --- Configuration ---
# We're using the same feature file from our "advanced" pre-processing
FEATURE_FILE = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\audio_features.csv"
MODEL_FILE = "audio_detector_xgboost.joblib"
LABELS = ["real", "fake"]

# --- 1. Load Data ---
print(f"Loading features from {FEATURE_FILE}...")
df = pd.read_csv(FEATURE_FILE)

# Separate features (X) from labels (y)
y_raw = df['label']
X = df.drop(columns=['split', 'label', 'file'])

print(f"Loaded {len(X)} samples with {len(X.columns)} features each.")

# --- 2. Encode Labels (XGBoost needs 0 or 1) ---
# We'll use LabelEncoder to turn "real" -> 1, "fake" -> 0
le = LabelEncoder()
y = le.fit_transform(y_raw)
# LABELS = le.classes_  <- This will store ['fake', 'real']

# --- 3. Create Train/Test Splits ---
print("Creating training, validation, and testing sets...")
X_train = X[df['split'] == 'training']
y_train = y[df['split'] == 'training']

X_val = X[df['split'] == 'validation']
y_val = y[df['split'] == 'validation']

X_test = X[df['split'] == 'testing']
y_test = y[df['split'] == 'testing']

print(f"Training samples:   {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Testing samples:    {len(X_test)}")

# --- 4. Feature Scaling ---
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# --- 5. Train the XGBoost Model ---
print("Training the XGBoost model (as seen in the paper)...")

# This is the model from the paper
model = xgb.XGBClassifier(
    objective='binary:logistic', # For binary (real/fake) classification
    use_label_encoder=False,
    eval_metric='logloss',
    n_estimators=100,  # Based on paper's hyperparameters
    max_depth=4        # Based on paper's hyperparameters
)

# --- AFTER ---
model.fit(X_train_scaled, y_train,
          verbose=True)

# --- 6. Evaluate on Test Set ---
print("\nTraining complete. Evaluating on the *test* set...")
# We use the raw y_test labels for the report
y_test_labels = le.inverse_transform(y_test) 
# Get predictions
y_pred_encoded = model.predict(X_test_scaled)
y_pred_labels = le.inverse_transform(y_pred_encoded)

# --- 7. Detailed Report ---
print("Classification Report:")
print(classification_report(y_test_labels, y_pred_labels, target_names=LABELS))

print("Confusion Matrix:")
cm = confusion_matrix(y_test_labels, y_pred_labels, labels=LABELS)
print(cm)

# Plot Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=LABELS, yticklabels=LABELS)
plt.title('XGBoost Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix_xgboost.png')
print("Confusion matrix saved as 'confusion_matrix_xgboost.png'")

# --- 8. Save the Model and Scaler ---
print("Saving model and scaler...")
joblib.dump(model, MODEL_FILE)
joblib.dump(scaler, "scaler_xgboost.joblib") # Save the scaler
joblib.dump(le, "label_encoder_xgboost.joblib") # Save the label encoder
print(f"Model saved as {MODEL_FILE}")
print("--- All Done ---")