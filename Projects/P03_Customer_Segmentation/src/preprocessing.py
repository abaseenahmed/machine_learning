from __future__ import annotations

from typing import BinaryIO

import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
)
DEFAULT_FEATURES = ("Annual Income (k$)", "Spending Score (1-100)")
OUTPUT_COLUMNS = ("Cluster", "Segment")
MAX_ROWS = 5_000


def load_customer_csv(file: BinaryIO) -> pd.DataFrame:
    try:
        dataset = pd.read_csv(file, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(
            "The uploaded file could not be read as a UTF-8 CSV. "
            "Check its encoding, delimiter, and column headers."
        ) from error
    return validate_dataset(dataset)


def validate_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    if dataset.empty:
        raise ValueError("The dataset has no customer rows.")
    if len(dataset) < 3:
        raise ValueError("At least 3 customer rows are required for clustering.")
    if len(dataset) > MAX_ROWS:
        raise ValueError(f"Upload no more than {MAX_ROWS:,} customer rows.")
    if dataset.columns.duplicated().any():
        raise ValueError("The dataset contains duplicate column names.")
    if any(column in dataset.columns for column in OUTPUT_COLUMNS):
        raise ValueError(
            "The input already contains a reserved output column named "
            "'Cluster' or 'Segment'. Rename that column and upload the CSV again."
        )
    return dataset.copy()


def prepare_features(
    dataset: pd.DataFrame, selected_features: list[str] | tuple[str, ...]
) -> pd.DataFrame:
    features = list(dict.fromkeys(selected_features))
    if len(features) < 2:
        raise ValueError("Select at least two clustering features.")
    if len(features) > len(FEATURE_COLUMNS):
        raise ValueError("Select no more than three clustering features.")

    unsupported = [feature for feature in features if feature not in FEATURE_COLUMNS]
    if unsupported:
        raise ValueError(f"Unsupported clustering feature(s): {', '.join(unsupported)}.")

    missing_columns = [feature for feature in features if feature not in dataset.columns]
    if missing_columns:
        raise ValueError(
            "The dataset is missing selected feature column(s): "
            f"{', '.join(missing_columns)}."
        )

    prepared = pd.DataFrame(index=dataset.index)
    for feature in features:
        values = pd.to_numeric(dataset[feature], errors="coerce")
        missing_count = int(values.isna().sum())
        if missing_count:
            raise ValueError(
                f"'{feature}' has {missing_count} missing or non-numeric value(s). "
                "Correct or remove those rows before clustering."
            )
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"'{feature}' contains an infinite value.")
        prepared[feature] = values.astype(float)

    return prepared
