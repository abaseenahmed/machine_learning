from __future__ import annotations

import numpy as np
import pandas as pd


def scatter_chart_data(
    dataset: pd.DataFrame,
    features: list[str],
    labels: np.ndarray,
    segment_names: dict[int, str],
) -> dict[str, object]:
    x_feature, y_feature = features[:2]
    customer_ids = (
        dataset["CustomerID"].tolist()
        if "CustomerID" in dataset.columns
        else list(range(1, len(dataset) + 1))
    )
    points = [
        {
            "customer_id": str(customer_id),
            "cluster": int(label),
            "segment": segment_names[int(label)],
            "x": float(x_value),
            "y": float(y_value),
        }
        for customer_id, label, x_value, y_value in zip(
            customer_ids,
            labels,
            dataset[x_feature],
            dataset[y_feature],
            strict=True,
        )
    ]
    return {"x_feature": x_feature, "y_feature": y_feature, "points": points}
