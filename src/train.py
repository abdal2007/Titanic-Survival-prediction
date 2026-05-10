"""
train.py
--------
Train multiple ML models on Titanic dataset and select the best one.
"""

import os
import sys
import pickle
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess_pipeline

# ─── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), '..', 'data', 'titanic.csv')
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'outputs')
MODEL_PATH  = os.path.join(OUTPUT_DIR, 'best_model.pkl')
RANDOM_SEED = 42
TEST_SIZE   = 0.2
# ───────────────────────────────────────────────────────────────────────────────


def train_models(X_train, y_train):
    """Train multiple classifiers and return their cross-val scores."""

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=RANDOM_SEED),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED),
    }

    results = {}
    print("\n[INFO] Cross-Validation Results (5-Fold):")
    print("-" * 40)

    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        results[name] = {
            "model":    model,
            "cv_mean":  scores.mean(),
            "cv_std":   scores.std(),
        }
        print(f"  {name:<25} Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

    return results


def select_best_model(results: dict):
    """Pick the model with the highest CV accuracy."""
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best      = results[best_name]
    print(f"\n[INFO] Best model selected: {best_name} (CV Accuracy: {best['cv_mean']:.4f})")
    return best_name, best["model"]


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"[INFO] Model saved to: {path}")


def main():
    print("=" * 50)
    print("  Titanic Survival Prediction — Training")
    print("=" * 50)

    # 1. Preprocess
    X, y = preprocess_pipeline(DATA_PATH)

    # 2. Scale features
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\n[INFO] Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # 4. Train
    results       = train_models(X_train, y_train)
    best_name, best_model = select_best_model(results)

    # 5. Fit best model on full train set
    best_model.fit(X_train, y_train)

    # 6. Save
    save_model(best_model, MODEL_PATH)

    print("\n[DONE] Training complete! Run evaluate.py for full metrics.")
    return X_test, y_test, best_model, best_name


if __name__ == "__main__":
    main()
