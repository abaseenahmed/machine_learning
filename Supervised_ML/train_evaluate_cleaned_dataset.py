"""Compare supervised classifiers and regressors on cleaned_dataset.csv."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    make_scorer,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "cleaned_dataset.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
POSITIVE_LABEL = "Yes"


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Impute, scale numeric columns, and one-hot encode categorical columns."""
    numeric_columns = features.select_dtypes(include="number").columns
    categorical_columns = features.select_dtypes(exclude="number").columns

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ],
        sparse_threshold=0,
    )


def build_classifiers() -> dict[str, object]:
    """Return candidate binary classification estimators."""
    return {
        "Most Frequent Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Support Vector Machine": SVC(random_state=RANDOM_STATE),
    }


def build_regressors() -> dict[str, object]:
    """Return candidate regression estimators."""
    return {
        "Median Baseline": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def evaluate_classifiers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Cross-validate classifiers, fit them, then score the held-out split."""
    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score, pos_label=POSITIVE_LABEL, zero_division=0
        ),
        "recall": make_scorer(recall_score, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=POSITIVE_LABEL, zero_division=0),
    }
    rows = []
    fitted_models = {}

    for name, estimator in build_classifiers().items():
        model = Pipeline(
            [
                ("preprocessing", build_preprocessor(X_train)),
                ("estimator", estimator),
            ]
        )
        cv_results = cross_validate(
            model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
        )
        model.fit(X_train, y_train)
        fitted_models[name] = model

        predictions = model.predict(X_test)
        positive_index = list(model.classes_).index(POSITIVE_LABEL)
        if hasattr(model, "decision_function"):
            positive_scores = model.decision_function(X_test)
            if positive_index != 1:
                positive_scores = -positive_scores
        else:
            positive_scores = model.predict_proba(X_test)[:, positive_index]
        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": float(cv_results["test_roc_auc"].mean()),
                "cv_roc_auc_std": float(cv_results["test_roc_auc"].std()),
                "cv_accuracy_mean": float(cv_results["test_accuracy"].mean()),
                "cv_precision_mean": float(cv_results["test_precision"].mean()),
                "cv_recall_mean": float(cv_results["test_recall"].mean()),
                "cv_f1_mean": float(cv_results["test_f1"].mean()),
                "test_accuracy": float(accuracy_score(y_test, predictions)),
                "test_precision": float(
                    precision_score(
                        y_test, predictions, pos_label=POSITIVE_LABEL, zero_division=0
                    )
                ),
                "test_recall": float(
                    recall_score(
                        y_test, predictions, pos_label=POSITIVE_LABEL, zero_division=0
                    )
                ),
                "test_f1": float(
                    f1_score(
                        y_test, predictions, pos_label=POSITIVE_LABEL, zero_division=0
                    )
                ),
                "test_roc_auc": float(
                    roc_auc_score(y_test == POSITIVE_LABEL, positive_scores)
                ),
            }
        )

    comparison = pd.DataFrame(rows).sort_values(
        ["cv_roc_auc_mean", "cv_f1_mean"],
        ascending=False,
        kind="mergesort",
    )
    return comparison, fitted_models


def evaluate_regressors(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Cross-validate regressors, fit them, then score the held-out split."""
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    rows = []
    fitted_models = {}

    for name, estimator in build_regressors().items():
        model = Pipeline(
            [
                ("preprocessing", build_preprocessor(X_train)),
                ("estimator", estimator),
            ]
        )
        cv_results = cross_validate(
            model, X_train, y_train, cv=CV_FOLDS, scoring=scoring, n_jobs=1
        )
        model.fit(X_train, y_train)
        fitted_models[name] = model

        predictions = model.predict(X_test)
        rows.append(
            {
                "model": name,
                "cv_mae_mean": float(-cv_results["test_mae"].mean()),
                "cv_mae_std": float(cv_results["test_mae"].std()),
                "cv_rmse_mean": float(-cv_results["test_rmse"].mean()),
                "cv_r2_mean": float(cv_results["test_r2"].mean()),
                "test_mae": float(mean_absolute_error(y_test, predictions)),
                "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "test_r2": float(r2_score(y_test, predictions)),
            }
        )

    comparison = pd.DataFrame(rows).sort_values(
        ["cv_mae_mean", "cv_rmse_mean"],
        ascending=True,
        kind="mergesort",
    )
    return comparison, fitted_models


def main() -> None:
    """Evaluate both targets and save comparison reports and best pipelines."""
    data = pd.read_csv(DATA_PATH)
    required_columns = {"salary", "high_earner"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}"
        )
    if data.empty or data[["salary", "high_earner"]].isna().any().any():
        raise ValueError("Dataset must contain rows with non-missing target values.")
    if set(data["high_earner"].unique()) != {"No", "Yes"}:
        raise ValueError("The 'high_earner' target must contain exactly 'No' and 'Yes'.")

    output_dir = PROJECT_DIR / "reports"
    models_dir = PROJECT_DIR / "models"
    output_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    classification_features = data.drop(columns=["salary", "high_earner"])
    classification_target = data["high_earner"]
    X_train, X_test, y_train, y_test = train_test_split(
        classification_features,
        classification_target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=classification_target,
    )
    classification_comparison, classification_models = evaluate_classifiers(
        X_train, X_test, y_train, y_test
    )

    regression_features = data.drop(columns=["salary", "high_earner"])
    regression_target = data["salary"]
    X_train, X_test, y_train, y_test = train_test_split(
        regression_features,
        regression_target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    regression_comparison, regression_models = evaluate_regressors(
        X_train, X_test, y_train, y_test
    )

    classification_name = str(classification_comparison.iloc[0]["model"])
    regression_name = str(regression_comparison.iloc[0]["model"])
    classification_comparison.to_csv(
        output_dir / "cleaned_dataset_classification.csv", index=False
    )
    regression_comparison.to_csv(
        output_dir / "cleaned_dataset_regression.csv", index=False
    )
    joblib.dump(
        classification_models[classification_name],
        models_dir / "cleaned_dataset_classifier.joblib",
    )
    joblib.dump(
        regression_models[regression_name],
        models_dir / "cleaned_dataset_regressor.joblib",
    )

    summary = {
        "dataset": DATA_PATH.name,
        "samples": int(len(data)),
        "classification": {
            "target": "high_earner",
            "features_excluded": ["salary", "high_earner"],
            "positive_label": POSITIVE_LABEL,
            "selection_metric": "mean five-fold training ROC-AUC",
            "selected_model": classification_name,
            "selected_model_cv_roc_auc_mean": float(
                classification_comparison.iloc[0]["cv_roc_auc_mean"]
            ),
            "holdout_metrics": {
                key.removeprefix("test_"): float(
                    classification_comparison.iloc[0][key]
                )
                for key in (
                    "test_accuracy",
                    "test_precision",
                    "test_recall",
                    "test_f1",
                    "test_roc_auc",
                )
            },
        },
        "regression": {
            "target": "salary",
            "features_excluded": ["salary", "high_earner"],
            "selection_metric": "lowest mean five-fold training MAE",
            "selected_model": regression_name,
            "selected_model_cv_mae_mean": float(
                regression_comparison.iloc[0]["cv_mae_mean"]
            ),
            "holdout_metrics": {
                key.removeprefix("test_"): float(regression_comparison.iloc[0][key])
                for key in ("test_mae", "test_rmse", "test_r2")
            },
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "classification_stratified": True,
            "cross_validation_folds": CV_FOLDS,
        },
        "note": (
            "The high_earner target is derived from salary. Both target columns "
            "are excluded from model features to prevent target leakage."
        ),
    }
    with (output_dir / "cleaned_dataset_evaluation.json").open(
        "w", encoding="utf-8"
    ) as report_file:
        json.dump(summary, report_file, indent=2)

    print(f"Dataset: {DATA_PATH.name} ({len(data)} rows)")
    print("\nClassification results (ranked by training CV ROC-AUC):")
    print(
        classification_comparison[
            [
                "model",
                "cv_roc_auc_mean",
                "test_accuracy",
                "test_recall",
                "test_f1",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    print("\nRegression results (ranked by training CV MAE):")
    print(
        regression_comparison[
            ["model", "cv_mae_mean", "test_mae", "test_rmse", "test_r2"]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    print(f"\nSelected classifier: {classification_name}")
    print(f"Selected regressor: {regression_name}")
    print(f"Saved reports to: {output_dir}")
    print(f"Saved models to: {models_dir}")


if __name__ == "__main__":
    main()
