# Task 1: Iris Flower Classification
# Using Scikit-learn for model training and evaluation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# ── 1. Load Dataset ──────────────────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=== Dataset Overview ===")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nClass Distribution:\n{df['species'].value_counts()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")

# ── 2. Exploratory Data Analysis ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Iris Dataset - Feature Distributions by Species', fontsize=14)

for ax, feature in zip(axes.flatten(), iris.feature_names):
    for species in iris.target_names:
        ax.hist(df[df['species'] == species][feature],
                alpha=0.6, label=species, bins=15)
    ax.set_title(feature)
    ax.legend()

plt.tight_layout()
plt.savefig('iris_eda.png', dpi=150)
plt.show()
print("EDA plot saved as iris_eda.png")

# ── 3. Pairplot ───────────────────────────────────────────────────────────────
sns.pairplot(df, hue='species', palette='Set2')
plt.suptitle('Iris - Pairplot', y=1.02)
plt.savefig('iris_pairplot.png', dpi=150)
plt.show()
print("Pairplot saved as iris_pairplot.png")

# ── 4. Prepare Data ───────────────────────────────────────────────────────────
X = df.drop('species', axis=1)
y = iris.target   # numeric labels for sklearn

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 5. Train Model ────────────────────────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_sc, y_train)

# ── 6. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_sc)
acc = accuracy_score(y_test, y_pred)

print(f"\n=== Model Evaluation ===")
print(f"Accuracy: {acc * 100:.2f}%")
print(f"\nClassification Report:\n"
      f"{classification_report(y_test, y_pred, target_names=iris.target_names)}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title(f'Confusion Matrix  (Accuracy: {acc*100:.1f}%)')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('iris_confusion_matrix.png', dpi=150)
plt.show()
print("Confusion matrix saved as iris_confusion_matrix.png")

# ── 7. Feature Importance ─────────────────────────────────────────────────────
feat_imp = pd.Series(model.feature_importances_, index=iris.feature_names)
feat_imp.sort_values().plot(kind='barh', color='steelblue', figsize=(8, 4))
plt.title('Feature Importances - Random Forest')
plt.tight_layout()
plt.savefig('iris_feature_importance.png', dpi=150)
plt.show()
print("Feature importance plot saved as iris_feature_importance.png")