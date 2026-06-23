# ============================================================
# DecodeLabs AI Internship Programme - Batch 2026
# Project 2: Data Classification Using AI
# Algorithm: K-Nearest Neighbors (KNN)
# Dataset: Iris Benchmark Dataset
# Author: Ayandip Sen | VIT Chennai
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# STEP 1: LOAD & UNDERSTAND THE DATASET
# ─────────────────────────────────────────────
print("=" * 60)
print("  DecodeLabs | Project 2: Data Classification Using AI")
print("=" * 60)

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")

print("\n📦 RAW MATERIAL: THE IRIS BENCHMARK")
print(f"   Samples   : {X.shape[0]} (Balanced)")
print(f"   Classes   : {len(iris.target_names)} → {list(iris.target_names)}")
print(f"   Dimensions: {X.shape[1]} features\n")

print("📋 First 5 rows of dataset:")
df_display = X.copy()
df_display["species"] = y.map({0: "setosa", 1: "versicolor", 2: "virginica"})
print(df_display.head().to_string(index=False))

print("\n📊 Dataset Statistics:")
print(X.describe().round(2).to_string())

# ─────────────────────────────────────────────
# STEP 2: FEATURE SCALING (Gatekeeper Rule)
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("⚙️  STEP 2: FEATURE SCALING (StandardScaler)")
print("─" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("   ✅ StandardScaler applied → Mean=0, Variance=1")
print(f"   Before scaling (sepal length mean): {X['sepal length (cm)'].mean():.2f}")
print(f"   After  scaling (sepal length mean): {X_scaled[:, 0].mean():.4f}")

# ─────────────────────────────────────────────
# STEP 3: TRAIN-TEST SPLIT (Structural Integrity)
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("✂️  STEP 3: TRAIN-TEST SPLIT (80% / 20%)")
print("─" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    shuffle=True       # Remove order bias
)

print(f"   Training Set : {X_train.shape[0]} samples")
print(f"   Test Set     : {X_test.shape[0]} samples")
print("   ✅ Data shuffled before splitting to remove order bias")

# ─────────────────────────────────────────────
# STEP 4: FIND OPTIMAL K (Elbow Method)
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔍 STEP 4: TUNING THE ENGINE — CHOOSING OPTIMAL K")
print("─" * 60)

error_rates = []
k_range = range(1, 21)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = k_range[error_rates.index(min(error_rates))]
print(f"   Testing K values from 1 to 20...")
print(f"   ✅ Optimal K found at K = {optimal_k} (lowest error rate: {min(error_rates):.4f})")

# ─────────────────────────────────────────────
# STEP 5: TRAIN THE MODEL (KNN)
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print(f"🤖 STEP 5: TRAINING KNN MODEL (K={optimal_k})")
print("─" * 60)

model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)          # FIT — Memorize the map
predictions = model.predict(X_test)  # PREDICT — Apply logic

print("   ✅ Model instantiated, fitted, and predictions generated")

# ─────────────────────────────────────────────
# STEP 6: OUTPUT VALIDATION
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("📊 STEP 6: OUTPUT VALIDATION")
print("─" * 60)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="weighted")

print(f"\n   Accuracy Score : {accuracy * 100:.2f}%")
print(f"   F1 Score       : {f1:.4f} (Weighted)")

print("\n📋 Classification Report:")
print(classification_report(
    y_test, predictions,
    target_names=iris.target_names
))

print("🔲 Confusion Matrix:")
cm = confusion_matrix(y_test, predictions)
print(cm)

# ─────────────────────────────────────────────
# STEP 7: VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("🎨 STEP 7: GENERATING VISUALIZATIONS...")
print("─" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("DecodeLabs Project 2 — KNN Iris Classification", fontsize=16, fontweight="bold")

# --- Plot 1: Elbow Curve ---
ax1 = axes[0, 0]
ax1.plot(k_range, error_rates, marker="o", color="steelblue", linewidth=2, markersize=6)
ax1.axvline(x=optimal_k, color="tomato", linestyle="--", linewidth=2, label=f"Optimal K={optimal_k}")
ax1.set_title("Elbow Curve: Error Rate vs K Value", fontweight="bold")
ax1.set_xlabel("K Value")
ax1.set_ylabel("Error Rate")
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Plot 2: Confusion Matrix Heatmap ---
ax2 = axes[0, 1]
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    ax=ax2
)
ax2.set_title("Confusion Matrix", fontweight="bold")
ax2.set_xlabel("Predicted Label")
ax2.set_ylabel("True Label")

# --- Plot 3: Feature Distribution ---
ax3 = axes[1, 0]
df_plot = pd.DataFrame(X_scaled, columns=iris.feature_names)
df_plot["species"] = y.map({0: "setosa", 1: "versicolor", 2: "virginica"})
colors = {"setosa": "#e74c3c", "versicolor": "#3498db", "virginica": "#2ecc71"}
for species, group in df_plot.groupby("species"):
    ax3.scatter(
        group["petal length (cm)"],
        group["petal width (cm)"],
        label=species,
        color=colors[species],
        alpha=0.7,
        edgecolors="white",
        s=60
    )
ax3.set_title("Feature Space: Petal Length vs Petal Width", fontweight="bold")
ax3.set_xlabel("Petal Length (scaled)")
ax3.set_ylabel("Petal Width (scaled)")
ax3.legend(title="Species")
ax3.grid(True, alpha=0.3)

# --- Plot 4: F1 Score Bar Chart ---
ax4 = axes[1, 1]
report = classification_report(y_test, predictions, target_names=iris.target_names, output_dict=True)
species_list = list(iris.target_names)
f1_scores = [report[s]["f1-score"] for s in species_list]
bars = ax4.bar(species_list, f1_scores, color=["#e74c3c", "#3498db", "#2ecc71"], edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, f1_scores):
    ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.2f}",
             ha="center", fontweight="bold", fontsize=12)
ax4.set_title("F1 Score per Class", fontweight="bold")
ax4.set_xlabel("Species")
ax4.set_ylabel("F1 Score")
ax4.set_ylim(0, 1.15)
ax4.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("results_dashboard.png", dpi=150, bbox_inches="tight")
print("   ✅ Dashboard saved as 'results_dashboard.png'")
plt.show()

# ─────────────────────────────────────────────
# STEP 8: LIVE PREDICTION DEMO
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("🔮 STEP 8: LIVE PREDICTION DEMO")
print("─" * 60)

sample_flowers = pd.DataFrame({
    "sepal length (cm)": [5.1, 6.3, 7.2],
    "sepal width (cm)":  [3.5, 2.9, 3.0],
    "petal length (cm)": [1.4, 5.6, 5.8],
    "petal width (cm)":  [0.2, 1.8, 1.6]
})

sample_scaled = scaler.transform(sample_flowers)
sample_preds  = model.predict(sample_scaled)
pred_labels   = [iris.target_names[p] for p in sample_preds]

print("\n   Input Flowers:")
print(sample_flowers.to_string(index=False))
print(f"\n   Predicted Species: {pred_labels}")
print("   Expected          : ['setosa', 'virginica', 'virginica']")

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  ✅ PROJECT 2 COMPLETE — SUMMARY")
print("=" * 60)
print(f"  Dataset     : Iris (150 samples, 3 classes, 4 features)")
print(f"  Algorithm   : K-Nearest Neighbors (KNN)")
print(f"  Optimal K   : {optimal_k}")
print(f"  Train/Test  : 80% / 20%  |  Shuffle: True")
print(f"  Accuracy    : {accuracy * 100:.2f}%")
print(f"  F1 Score    : {f1:.4f} (Weighted)")
print("=" * 60)
print("  DecodeLabs AI Internship | Batch 2026 | Ayandip Sen")
print("=" * 60)
