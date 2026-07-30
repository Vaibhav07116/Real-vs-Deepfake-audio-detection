# 🎙️ Real vs Deepfake Audio Detection using Machine Learning & Deep Learning
![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![Librosa](https://img.shields.io/badge/Librosa-Audio-green)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-red)
![License](https://img.shields.io/badge/License-MIT-green)
## 📌 Overview

This project presents a comprehensive framework for detecting AI-generated (deepfake) speech using Machine Learning, Deep Learning, and Hybrid Ensemble models. It leverages the **ASVspoof 2019 Logical Access (LA)** benchmark dataset and compares the performance of multiple classification techniques for distinguishing genuine (bonafide) speech from spoofed audio.

The project includes audio preprocessing, feature extraction using Librosa, model training, evaluation, and ensemble learning to improve classification performance.

---

## ✨ Features

- Audio preprocessing pipeline
- Feature extraction using Librosa
- Classical Machine Learning models
- Deep Learning models
- Hybrid ensemble models
- Model comparison and evaluation
- Confusion matrix visualization
- Pre-trained models included

---

## 📂 Dataset

This project uses the **ASVspoof 2019 Logical Access (LA)** dataset.

Official dataset splits used:

- Training Set
- Development (Validation) Set
- Evaluation (Testing) Set

Labels:

- **Bonafide → Real**
- **Spoof → Deepfake**

> The dataset is not included in this repository because of its size and licensing.

---

## 🎵 Audio Preprocessing

- Sample Rate: **16 kHz**
- Fixed Duration: **5 seconds**
- Zero Padding for shorter audio
- Truncation for longer audio

---

## 🔍 Extracted Features

Using **Librosa**, the following handcrafted features are extracted:

- MFCCs
- Chroma STFT
- Spectral Contrast
- Zero Crossing Rate
- Spectral Rolloff
- Mean & Standard Deviation statistics
- Mean MFCC coefficients

---

## 🤖 Models Implemented

### Classical Machine Learning

- Logistic Regression
- Decision Tree
- Random Forest
- Gaussian Naive Bayes
- K-Nearest Neighbors
- Linear SVM
- RBF SVM
- AdaBoost
- Gradient Boosting
- XGBoost

### Deep Learning

- CNN
- EfficientNet
- ResNet
- Other experimental deep learning architectures

### Hybrid Models

- Greedy Ensemble
- Best Pair Hybrid
- Mid Pair Hybrid
- Low Pair Hybrid

---

## 📁 Project Structure

```
Real-vs-Deepfake-Audio-Detection/
│
├── CNN/
├── XGboost/
├── hybrid models/
├── advanced model/
├── models/
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/real-vs-deepfake-audio-detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Results

The project evaluates multiple Machine Learning, Deep Learning, and Hybrid Ensemble models using the ASVspoof 2019 benchmark.

Evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

## 🚀 Future Improvements

- Real-time audio deepfake detection
- Transformer-based architectures
- Web application deployment
- Explainable AI (XAI)
- Live microphone inference

---

## 📊 Results

### CNN

![CNN Confusion Matrix](CNN/confusion_matrix.png)

### EfficientNet

![EfficientNet Confusion Matrix](CNN/confusion_matrix_efficientnet.png)

## 🤖 Model Comparison

| Model | Category |
|--------|-----------|
| Logistic Regression | Machine Learning |
| Decision Tree | Machine Learning |
| Random Forest | Machine Learning |
| KNN | Machine Learning |
| AdaBoost | Machine Learning |
| Gradient Boosting | Machine Learning |
| Gaussian Naive Bayes | Machine Learning |
| Linear SVM | Machine Learning |
| RBF SVM | Machine Learning |
| XGBoost | Machine Learning |
| CNN | Deep Learning |
| EfficientNet | Deep Learning |
| ResNet | Deep Learning |
| CNN-LSTM | Hybrid Deep Learning |
| Hybrid Ensemble | Ensemble |

## 👨‍💻 Author

**Vaibhav Babbar**

B.Tech Computer Science Engineering  
VIT Bhopal University

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.
