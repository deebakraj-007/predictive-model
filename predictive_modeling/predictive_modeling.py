"""
Predictive Modeling Using Machine Learning
-------------------------------------------
Goal: predict whether a tumor is malignant or benign from cell measurements
(supervised learning, binary classification).

Algorithms: Logistic Regression (the classification counterpart of Linear
Regression), Decision Tree, Random Forest.
Evaluation: accuracy, precision, recall, F1, confusion matrices, ROC curves,
5-fold cross-validation, feature importance.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, classification_report)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# 1. Load data -----------------------------------------------------------
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target          # target: 0 = malignant, 1 = benign
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print("Class balance:\n", y.value_counts().rename({0: "malignant", 1: "benign"}), "\n")

# 2. Train / test split ---------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Models ---------------------------------------------------------------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

# 4. Train & evaluate -----------------------------------------------------
rows, fitted = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    cv = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, proba),
        "CV Acc (mean)": cv.mean(),
        "CV Acc (std)": cv.std(),
    })
    fitted[name] = (model, pred, proba)
    print(f"=== {name} ===")
    print(classification_report(y_test, pred, target_names=data.target_names), "\n")

results = pd.DataFrame(rows).set_index("Model").round(4)
results.to_csv(f"{OUT}/model_comparison.csv")
print("Model comparison:\n", results, "\n")

# 5. Confusion matrices ---------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, (_, pred, _)) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=data.target_names, cmap="Blues", ax=ax,
        colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrices.png", dpi=150)
plt.close()

# 6. ROC curves -----------------------------------------------------------
plt.figure(figsize=(6.5, 5.5))
for name, (_, _, proba) in fitted.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, lw=2,
             label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=150)
plt.close()

# 7. Model comparison bar chart ------------------------------------------
results[["Accuracy", "Precision", "Recall", "F1"]].plot(
    kind="bar", figsize=(8, 5), rot=0, ylim=(0.85, 1.0))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/model_comparison.png", dpi=150)
plt.close()

# 8. Feature importance (Random Forest) ----------------------------------
rf = fitted["Random Forest"][0]
imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)[::-1]
plt.figure(figsize=(8, 5))
imp.plot(kind="barh", color="teal")
plt.title("Top 10 Features (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
plt.close()

best = results["ROC AUC"].idxmax()
print(f"Best model by ROC AUC: {best}")
print(f"Plots and results saved in ./{OUT}/")
