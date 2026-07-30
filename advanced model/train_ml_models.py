import pandas as pd
import numpy as np
import time
import joblib
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- Import all 10 models ---
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb

# --- Configuration ---
# POINT THIS TO YOUR CSV FILE
FEATURE_FILE = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\data\audio_features.csv" 
# RESULTS_FILE = "data/ml_model_comparison_results.csv"
MODELS_DIR = r"D:\REAL VS DEEPFAKE AUDIO DETECTION\models"

os.makedirs(MODELS_DIR, exist_ok=True)

# --- 1. Load Data ---
print(f"Loading features from {FEATURE_FILE}...")
if not os.path.exists(FEATURE_FILE):
    print(f"ERROR: {FEATURE_FILE} not found.")
    exit()

df = pd.read_csv(FEATURE_FILE)

y_raw = df['label']
X = df.drop(columns=['split', 'label', 'file'])
le = LabelEncoder()
y = le.fit_transform(y_raw)

# --- 3. Splits ---
X_train = X[df['split'] == 'training']
y_train = y[df['split'] == 'training']
X_test = X[(df['split'] == 'testing') | (df['split'] == 'validation')]
y_test = y[(df['split'] == 'testing') | (df['split'] == 'validation')]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 5. Define Models ---
print("Initializing models...")
models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Linear_SVM": SVC(kernel='linear', C=1.0, probability=True),
    "RBF_SVM": SVC(kernel='rbf', C=1.0, probability=True),
    "K-Nearest_Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision_Tree": DecisionTreeClassifier(max_depth=10),
    "Random_Forest": RandomForestClassifier(n_estimators=100, max_depth=10),
    "Gradient_Boosting": GradientBoostingClassifier(n_estimators=100),
    "AdaBoost": AdaBoostClassifier(n_estimators=100),
    "Gaussian_Naive_Bayes": GaussianNB(),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# --- 6. Train & Save ---
results = []
for name, model in models.items():
    print(f"Training {name}...")
    start = time.time()
    model.fit(X_train_scaled, y_train)
    
    # SAVE THE .JOBLIB FILE
    save_path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(model, save_path)
    print(f"  Saved to: {save_path}")
    
    # Metrics
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Accuracy": acc})

pd.DataFrame(results).to_csv(RESULTS_FILE, index=False)
print("Done! Now you have the .joblib files.")