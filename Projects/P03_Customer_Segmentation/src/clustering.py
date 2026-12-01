from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.mixture import GaussianMixture

ALGORITHMS = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical Clustering",
    "dbscan": "DBSCAN",
    "gmm": "Gaussian Mixture Model",
}


def _integer_parameter(
    parameters: dict[str, Any], name: str, default: int
) -> int:
    try:
        value = int(parameters.get(name, default))
    except (TypeError, ValueError) as error:
        raise ValueError(f"'{name}' must be a whole number.") from error
    return value


def _cluster_count(parameters: dict[str, Any], sample_count: int) -> int:
    cluster_count = _integer_parameter(parameters, "n_clusters", 5)
    if not 2 <= cluster_count < sample_count:
        raise ValueError(
            f"The number of clusters must be between 2 and {sample_count - 1}."
        )
    return cluster_count


def fit_cluster_labels(
    scaled_features: np.ndarray,
    algorithm: str,
    parameters: dict[str, Any],
) -> np.ndarray:
    sample_count = len(scaled_features)
    if algorithm == "kmeans":
        model = KMeans(
            n_clusters=_cluster_count(parameters, sample_count),
            random_state=42,
            n_init=10,
        )
    elif algorithm == "hierarchical":
        linkage = str(parameters.get("linkage", "ward"))
        if linkage not in {"ward", "complete", "average", "single"}:
            raise ValueError(
                "Linkage must be ward, complete, average, or single."
            )
        model = AgglomerativeClustering(
            n_clusters=_cluster_count(parameters, sample_count),
            linkage=linkage,
        )
    elif algorithm == "dbscan":
        try:
            epsilon = float(parameters.get("eps", 0.5))
        except (TypeError, ValueError) as error:
            raise ValueError("'eps' must be a positive number.") from error
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("'eps' must be a finite positive number.")
        min_samples = _integer_parameter(parameters, "min_samples", 5)
        if not 1 <= min_samples <= sample_count:
            raise ValueError(
                f"'min_samples' must be between 1 and {sample_count}."
            )
        model = DBSCAN(eps=epsilon, min_samples=min_samples)
    elif algorithm == "gmm":
        component_count = _cluster_count(parameters, sample_count)
        covariance_type = str(parameters.get("covariance_type", "full"))
        if covariance_type not in {"full", "tied", "diag", "spherical"}:
            raise ValueError(
                "Covariance type must be full, tied, diag, or spherical."
            )
        model = GaussianMixture(
            n_components=component_count,
            covariance_type=covariance_type,
            random_state=42,
        )
    else:
        choices = ", ".join(ALGORITHMS.values())
        raise ValueError(f"Choose one of the supported algorithms: {choices}.")

    return model.fit_predict(scaled_features)
