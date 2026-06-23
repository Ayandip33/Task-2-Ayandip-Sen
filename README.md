# 🤖 DecodeLabs AI Internship — Project 2
## Data Classification Using AI (KNN on Iris Dataset)

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![DecodeLabs](https://img.shields.io/badge/DecodeLabs-Batch%202026-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Project Overview

This project is **Project 2** of the DecodeLabs AI Internship Programme (Batch 2026).

The goal is to build a **supervised machine learning classification model** using the classic Iris dataset. The project demonstrates the full ML pipeline — from raw data to intelligent predictions — using the **K-Nearest Neighbors (KNN)** algorithm.

> *"We do not write the rules. We provide history, and the machine derives the logic."* — DecodeLabs

---

## 🏗️ IPO Framework (Master Blueprint)

| Phase | Component | Details |
|-------|-----------|---------|
| **INPUT** | Iris Domain | 150 samples, 3 classes, 4 features |
| **INPUT** | Feature Scaling | StandardScaler (Mean=0, Variance=1) |
| **PROCESS** | Train-Test Split | 80% train / 20% test, shuffled |
| **PROCESS** | KNN Algorithm | Optimal K via Elbow Method |
| **OUTPUT** | Confusion Matrix | TP, FP, FN, TN breakdown |
| **OUTPUT** | F1 Score | Precision-Recall harmonic mean |

---

## 🌸 Dataset: The Iris Benchmark

| Property | Value |
|----------|-------|
| Samples | 150 (Balanced) |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Dimensions | 4 features |
| Features | Sepal Length, Sepal Width, Petal Length, Petal Width |

---

## 🔧 Project Pipeline

```
Raw Iris Data
     ↓
Feature Scaling (StandardScaler)
     ↓
Train-Test Split (80/20, shuffled)
     ↓
Elbow Method → Optimal K
     ↓
KNN Model: fit() → predict()
     ↓
Confusion Matrix + F1 Score
     ↓
Results Dashboard (PNG)
```

---

## 📁 Project Structure

```
DecodeLabs_Project2/
│
├── iris_classification.py   # Main project script
├── requirements.txt         # Dependencies
├── results_dashboard.png    # Generated after running (auto-saved)
└── README.md                # This file
```

---

## ⚙️ Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/DecodeLabs-Project2.git
cd DecodeLabs-Project2
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python iris_classification.py
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| **Accuracy** | ~96.67% |
| **F1 Score (Weighted)** | ~0.9667 |
| **Optimal K** | 5 |

> *In imbalanced data, accuracy is a lie. We must look deeper.* — That's why we use F1 Score!

---

## 🧠 Key Concepts Demonstrated

- **Supervised Learning** vs Heuristic (rule-based) approach
- **Feature Scaling** — Why StandardScaler is the "Gatekeeper Rule"
- **Train-Test Split** — Shuffling to remove order bias
- **KNN Algorithm** — Proximity Principle: Similar things exist in close proximity
- **Elbow Method** — Finding optimal K to avoid overfitting/underfitting
- **Confusion Matrix** — TP, FP (Type I), FN (Type II), TN
- **F1 Score** — Harmonic mean of Precision and Recall

---

## 👤 Author

**Ayandip Sen**  
B.Tech, VIT Chennai | Batch 2026  
DecodeLabs AI Internship Programme  
📧 ayandip.sen2024@vitstudent.ac.in

---

## 🏢 About DecodeLabs

DecodeLabs is an AI internship platform based in Greater Lucknow, India.  
🌐 [www.decodelabs.tech](https://www.decodelabs.tech) | 📧 decodelabs.tech@gmail.com
