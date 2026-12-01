from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_clustering(
    scaled_features: np.ndarray, labels: np.ndarray
) -> dict[str, float | int | None]:
    if len(scaled_features) != len(labels):
        raise ValueError("Each customer must have exactly one cluster label.")

    noise_mask = labels == -1
    valid_features = scaled_features[~noise_mask]
    valid_labels = labels[~noise_mask]
    cluster_count = len(np.unique(valid_labels))

    scores: dict[str, float | int | None] = {
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
        "noise_count": int(noise_mask.sum()),
        "evaluated_count": int(len(valid_labels)),
    }
    if cluster_count < 2 or cluster_count >= len(valid_labels):
        return scores

    scores.update(
        {
            "silhouette": float(silhouette_score(valid_features, valid_labels)),
            "davies_bouldin": float(
                davies_bouldin_score(valid_features, valid_labels)
            ),
            "calinski_harabasz": float(
                calinski_harabasz_score(valid_features, valid_labels)
            ),
        }
    )
    return scores
