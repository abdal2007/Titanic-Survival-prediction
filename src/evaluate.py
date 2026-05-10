"""
evaluate.py
-----------
Evaluate the trained model and save a detailed report.
"""

import os
import sys
import pickle
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess_pipeline

DATA_PATH   = os.path.join(os.path.dirname(__file__), '..', 'data', 'titanic.csv')
MODEL_PATH  = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'best_model.pkl')
REPORT_PATH = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'model_report.txt')
RANDOM_SEED = 42
TEST_SIZE   = 0.2


def load_model(path: str):
    with open(path, 'rb') as f:
        model = pickle.load(f)
    print(f"[INFO] Model loaded from: {path}")
    return model


def evaluate(model, X_test, y_test, report_path: str):
    y_pred   = model.predict(X_test)
    acc      = accuracy_score(y_test, y_pred)
    report   = classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"])
    cm       = confusion_matrix(y_test, y_pred)

    output = f"""
====================================================
  Titanic Survival Prediction — Evaluation Report
====================================================

  Model      : {type(model).__name__}
  Test Size  : {len(y_test)} samples
  Accuracy   : {acc * 100:.2f}%

----------------------------------------------------
  Classification Report
----------------------------------------------------
{report}

----------------------------------------------------
  Confusion Matrix
----------------------------------------------------
  (Rows = Actual, Cols = Predicted)

  {cm}

  True Negatives  (correctly predicted NOT survived) : {cm[0][0]}
  False Positives (predicted survived, actually not) : {cm[0][1]}
  False Negatives (predicted not survived, actually did): {cm[1][0]}
  True Positives  (correctly predicted survived)     : {cm[1][1]}

====================================================
"""

    print(output)

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w') as f:
        f.write(output)
    print(f"[INFO] Report saved to: {report_path}")


def main():
    # Preprocess & split (same seed as training for consistency)
    X, y     = preprocess_pipeline(DATA_PATH)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    _, X_test, _, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    model = load_model(MODEL_PATH)
    evaluate(model, X_test, y_test, REPORT_PATH)


if __name__ == "__main__":
    main()
