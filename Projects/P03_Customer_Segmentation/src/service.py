from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.clustering import ALGORITHMS, fit_cluster_labels
from src.evaluation import evaluate_clustering
from src.preprocessing import FEATURE_COLUMNS, prepare_features, validate_dataset
from src.visualization import scatter_chart_data


def _records(dataset: pd.DataFrame) -> list[dict[str, Any]]:
    records = dataset.to_dict(orient="records")
    return [
        {
            str(column): _json_value(value)
            for column, value in record.items()
        }
        for record in records
    ]


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dataset_overview(dataset: pd.DataFrame, source_name: str) -> dict[str, Any]:
    checked = validate_dataset(dataset)
    columns = [
        {
            "name": str(column),
            "type": str(checked[column].dtype),
            "missing": int(checked[column].isna().sum()),
            "unique": int(checked[column].nunique(dropna=True)),
        }
        for column in checked.columns
    ]
    statistics: list[dict[str, Any]] = []
    for column in checked.columns:
        values = checked[column]
        if pd.api.types.is_numeric_dtype(values):
            summary = values.describe().to_dict()
            statistics.append(
                {
                    "column": str(column),
                    **{
                        key: None
                        if pd.isna(value) or not np.isfinite(value)
                        else float(value)
                        for key, value in summary.items()
                    },
                }
            )
        else:
            statistics.append(
                {
                    "column": str(column),
                    "count": int(values.count()),
                    "unique": int(values.nunique(dropna=True)),
                    "top": None
                    if values.mode().empty
                    else str(values.mode().iloc[0]),
                    "frequency": int(values.value_counts().iloc[0])
                    if not values.value_counts().empty
                    else 0,
                }
            )

    return {
        "source_name": source_name,
        "row_count": int(len(checked)),
        "column_count": int(len(checked.columns)),
        "columns": columns,
        "statistics": statistics,
        "preview": _records(checked.head(8)),
    }


def _segment_name(
    cluster_features: pd.DataFrame,
    cluster_mean: pd.Series,
    overall_mean: pd.Series,
) -> str:
    descriptors: list[str] = []
    income = "Annual Income (k$)"
    spending = "Spending Score (1-100)"
    if income in cluster_features.columns:
        descriptors.append(
            "higher income"
            if cluster_mean[income] >= overall_mean[income]
            else "lower income"
        )
    if spending in cluster_features.columns:
        descriptors.append(
            "higher spend"
            if cluster_mean[spending] >= overall_mean[spending]
            else "lower spend"
        )
    return " / ".join(descriptors) if descriptors else "Customer segment"


def _mean_if_numeric(dataset: pd.DataFrame, feature: str) -> float | None:
    if feature not in dataset.columns:
        return None
    values = pd.to_numeric(dataset[feature], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    mean = values.mean()
    return None if pd.isna(mean) or not np.isfinite(mean) else float(mean)


def analyze_dataset(
    dataset: pd.DataFrame,
    features: list[str],
    algorithm: str,
    parameters: Mapping[str, Any],
    source_name: str,
) -> dict[str, Any]:
    checked = validate_dataset(dataset)
    cluster_features = prepare_features(checked, features)
    if algorithm not in ALGORITHMS:
        choices = ", ".join(ALGORITHMS.values())
        raise ValueError(f"Choose one of the supported algorithms: {choices}.")

    scaled_features = StandardScaler().fit_transform(cluster_features)
    labels = fit_cluster_labels(scaled_features, algorithm, dict(parameters))
    evaluation = evaluate_clustering(scaled_features, labels)

    cluster_sizes: list[dict[str, Any]] = []
    segment_names: dict[int, str] = {}
    overall_mean = cluster_features.mean()
    for label in sorted(int(value) for value in np.unique(labels)):
        mask = labels == label
        if label == -1:
            segment_name = "Noise / unassigned"
            segment_names[label] = segment_name
        else:
            segment_name = _segment_name(
                cluster_features.loc[mask],
                cluster_features.loc[mask].mean(),
                overall_mean,
            )
            segment_names[label] = segment_name
        cluster_sizes.append(
            {
                "cluster": label,
                "segment": segment_name,
                "customer_count": int(mask.sum()),
            }
        )

    segmented = checked.copy()
    segmented["Cluster"] = labels.astype(int)
    segmented["Segment"] = [
        "Noise / unassigned" if int(label) == -1 else segment_names[int(label)]
        for label in labels
    ]

    profile_features = [
        feature for feature in FEATURE_COLUMNS if feature in checked.columns
    ]
    profiles = []
    for item in cluster_sizes:
        cluster_label = item["cluster"]
        mask = labels == cluster_label
        profile = {
            "cluster": cluster_label,
            "segment": item["segment"],
            "customer_count": item["customer_count"],
        }
        for feature in profile_features:
            values = pd.to_numeric(
                checked.loc[mask, feature], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)
            mean = values.mean()
            profile[feature] = None if pd.isna(mean) else round(float(mean), 2)
        profiles.append(profile)

    return {
        "source_name": source_name,
        "algorithm": algorithm,
        "algorithm_name": ALGORITHMS[algorithm],
        "features": list(cluster_features.columns),
        "row_count": int(len(checked)),
        "cluster_count": int(len(set(labels) - {-1})),
        "average_income": _mean_if_numeric(checked, "Annual Income (k$)"),
        "average_spending": _mean_if_numeric(
            checked, "Spending Score (1-100)"
        ),
        "evaluation": evaluation,
        "cluster_sizes": cluster_sizes,
        "profiles": profiles,
        "dataset": dataset_overview(checked, source_name),
        "scatter": scatter_chart_data(
            cluster_features, list(cluster_features.columns), labels, segment_names
        ),
        "rows": _records(segmented),
    }
