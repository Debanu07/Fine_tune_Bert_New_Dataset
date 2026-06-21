import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    LabelEncoder,
    label_binarize
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

# ==========================================
# Create Results Folder
# ==========================================

os.makedirs(
    "results",
    exist_ok=True
)

# ==========================================
# Load Embeddings
# ==========================================

train_df = pd.read_csv(
    "embeddings/train_embeddings.csv"
)

test_df = pd.read_csv(
    "embeddings/test_embeddings.csv"
)

# ==========================================
# Features
# ==========================================

X_train = train_df.iloc[:,1:-1].values
X_test = test_df.iloc[:,1:-1].values

# ==========================================
# Labels
# ==========================================

y_train = train_df["status"].values
y_test = test_df["status"].values

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(
    y_train
)

y_test = label_encoder.transform(
    y_test
)

class_names = label_encoder.classes_

# ==========================================
# Train Random Forest
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest...")

model.fit(
    X_train,
    y_train
)

# ==========================================
# Predictions
# ==========================================

print("Testing...")

y_pred = model.predict(
    X_test
)

# ==========================================
# Accuracy
# ==========================================

acc = accuracy_score(
    y_test,
    y_pred
)

print(
    "\nAccuracy:",
    acc
)

# ==========================================
# Classification Report
# ==========================================

print(
    "\nClassification Report:\n"
)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names
    )
)

# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print(
    "\nConfusion Matrix:\n"
)

print(cm)

# ==========================================
# Normal Confusion Matrix
# ==========================================

fig, ax = plt.subplots(
    figsize=(10,8)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title(
    "Random Forest Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "results/rf_confusion_matrix.png",
    dpi=300
)

plt.show()

# ==========================================
# Normalized Confusion Matrix (%)
# ==========================================

cm_percent = (
    cm.astype(float)
    / cm.sum(axis=1)[:, np.newaxis]
) * 100

fig, ax = plt.subplots(
    figsize=(10,8)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_percent,
    display_labels=class_names
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format=".1f",
    xticks_rotation=45
)

plt.title(
    "Random Forest Normalized Confusion Matrix (%)"
)

plt.tight_layout()

plt.savefig(
    "results/rf_normalized_confusion_matrix.png",
    dpi=300
)

plt.show()

# ==========================================
# Multi-Class ROC Curve
# ==========================================

n_classes = len(
    class_names
)

y_test_bin = label_binarize(
    y_test,
    classes=range(n_classes)
)

y_score = model.predict_proba(
    X_test
)

plt.figure(
    figsize=(10,8)
)

for i in range(n_classes):

    fpr, tpr, _ = roc_curve(
        y_test_bin[:, i],
        y_score[:, i]
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{class_names[i]} (AUC={roc_auc:.3f})"
    )

plt.plot(
    [0,1],
    [0,1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "Random Forest Multi-Class ROC Curve"
)

plt.legend(
    loc="lower right"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/rf_roc_curve.png",
    dpi=300
)

plt.show()

print(
    "\nSaved:"
)

print(
    "results/rf_confusion_matrix.png"
)

print(
    "results/rf_normalized_confusion_matrix.png"
)

print(
    "results/rf_roc_curve.png"
)