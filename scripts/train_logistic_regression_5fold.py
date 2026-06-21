import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv(
    "embeddings/train_embeddings.csv"
)

X = df.iloc[:, 1:-1].values
y = df["status"].values

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)

class_names = label_encoder.classes_

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

accuracies = []

fold = 1

for train_idx, test_idx in skf.split(X, y):

    print("\n" + "=" * 60)
    print(f"FOLD {fold}")
    print("=" * 60)

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    model = LogisticRegression(
        max_iter=5000,
        n_jobs=-1
    )

    print("Training Logistic Regression...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(
        y_test,
        y_pred
    )

    accuracies.append(acc)

    print(f"\nFold {fold} Accuracy: {acc:.4f}")

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_names
        )
    )

    print("\nConfusion Matrix:\n")

    print(
        confusion_matrix(
            y_test,
            y_pred
        )
    )

    fold += 1

print("\n" + "=" * 60)
print("FINAL 5-FOLD RESULTS")
print("=" * 60)

print("\nFold Accuracies:")

for i, acc in enumerate(accuracies, start=1):
    print(f"Fold {i}: {acc:.4f}")

print(
    f"\nMean Accuracy: {np.mean(accuracies):.4f}"
)

print(
    f"Std Deviation: {np.std(accuracies):.4f}"
)