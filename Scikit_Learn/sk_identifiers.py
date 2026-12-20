"""
Iris Classification Pipeline
============================

A scikit-learn pipeline demonstrating proper preprocessing and model training
on the Iris dataset, using StandardScaler for feature transformation and
Logistic Regression as the classifier.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
MAX_ITER: int = 1000


def load_data():
    """Load the Iris dataset and return features and target arrays."""
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def split_data(X: np.ndarray, y: np.ndarray):
    """Split data into training and testing sets."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


def scale_features(X_train: np.ndarray, X_test: np.ndarray):
    """Fit a StandardScaler on the training data and transform both sets.

    The scaler is fit on the training data only to prevent data leakage
    from the test set into the transformation parameters.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), scaler


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train a Logistic Regression classifier on scaled training data."""
    model = LogisticRegression(max_iter=MAX_ITER)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: LogisticRegression, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Evaluate the model and return test accuracy."""
    y_pred = model.predict(X_test)
    return accuracy_score(y_test, y_pred)


def main():
    """Run the end-to-end classification pipeline."""
    # 1. Load data
    X, y, feature_names, target_names = load_data()

    # 2. Split into train/test
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Scale features (fit on training data only)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # 4. Train classifier
    model = train_model(X_train_scaled, y_train)

    # 5. Evaluate
    accuracy = evaluate_model(model, X_test_scaled, y_test)
    print(f"Test Accuracy: {accuracy:.4f}")

    # 6. Inspect learned parameters
    print(f"Coefficients shape: {model.coef_.shape}")
    print(f"Intercept: {model.intercept_}")


if __name__ == "__main__":
    main()