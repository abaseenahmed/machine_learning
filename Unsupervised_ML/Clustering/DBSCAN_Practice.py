"""
Customer Segmentation using DBSCAN.

This script applies the DBSCAN clustering algorithm to a synthetic customer
dataset to identify natural groupings of customers based on income, spending
behaviour, and purchase recency. Noise points (outliers) are identified using
the DBSCAN label convention of -1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.cluster import DBSCAN
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_FILE = Path(__file__).with_name("customer_segmentation_dataset.csv")

FEATURE_COLUMNS: list[str] = [
    "AnnualIncome_k",
    "SpendingScore",
    "DaysSinceLastPurchase",
]

EPS: float = 0.6
MIN_SAMPLES: int = 10

NOISE_LABEL: int = -1


@dataclass(frozen=True)
class DbscanConfig:
    """Immutable configuration container for the DBSCAN run."""

    eps: float = EPS
    min_samples: int = MIN_SAMPLES


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_customer_data(path: Path = DATA_FILE) -> pd.DataFrame:
    """Load the customer dataset and validate required feature columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    missing_columns = set(FEATURE_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required feature columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    return data


# ---------------------------------------------------------------------------
# Preprocessing & clustering
# ---------------------------------------------------------------------------


def build_preprocessing_pipeline() -> Pipeline:
    """Return a pipeline that imputes missing values and standardises features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def cluster_customers(
    features: pd.DataFrame,
    config: DbscanConfig,
) -> tuple[BaseEstimator, np.ndarray, np.ndarray]:
    """
    Scale the features and run DBSCAN.

    Returns
    -------
    pipeline : fitted preprocessing pipeline
    scaled_features : standardised feature matrix
    labels : cluster labels produced by DBSCAN (-1 denotes noise)
    """
    pipeline = build_preprocessing_pipeline()
    scaled_features = pipeline.fit_transform(features)

    model = DBSCAN(eps=config.eps, min_samples=config.min_samples)
    labels = model.fit_predict(scaled_features)

    return pipeline, scaled_features, labels


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarise_clusters(
    data: pd.DataFrame,
    labels: np.ndarray,
    config: DbscanConfig,
) -> None:
    """Print a textual summary of the clustering results."""
    unique_labels = set(labels)
    cluster_count = len(unique_labels - {NOISE_LABEL})
    noise_count = int(np.count_nonzero(labels == NOISE_LABEL))

    print(f"Dataset          : {DATA_FILE.name}")
    print(f"Customers        : {len(data)}")
    print(f"Features used    : {', '.join(FEATURE_COLUMNS)}")
    print(f"DBSCAN parameters: eps={config.eps}, min_samples={config.min_samples}")
    print(f"Clusters found   : {cluster_count}")
    print(f"Noise points     : {noise_count}")

    print("\nCustomer count by cluster (-1 = noise):")
    print(data["Cluster"].value_counts().sort_index().to_string())

    clustered = data.loc[data["Cluster"] != NOISE_LABEL]
    if clustered.empty:
        print("\nDBSCAN did not form any clusters; all customers were labelled as noise.")
        return

    # Aggregate mean feature values and customer counts per cluster
    profile = clustered.groupby("Cluster")[FEATURE_COLUMNS].mean()
    profile.insert(0, "CustomerCount", clustered.groupby("Cluster").size())

    print("\nAverage feature values per cluster:")
    print(profile.round(2).to_string())


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def plot_clusters(
    original_features: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Plot income vs. spending score coloured by DBSCAN cluster label."""
    fig, ax = plt.subplots(figsize=(9, 6))

    scatter = ax.scatter(
        original_features[:, 0],
        original_features[:, 1],
        c=labels,
        cmap="tab10",
        s=35,
        alpha=0.75,
    )

    ax.set_title("DBSCAN Customer Clusters")
    ax.set_xlabel("Annual Income (thousands)")
    ax.set_ylabel("Spending Score")
    ax.grid(alpha=0.2)

    fig.colorbar(scatter, ax=ax, label="Cluster label (-1 = noise)")
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Load data, run DBSCAN, and report / visualise the results."""
    data = load_customer_data()
    features = data.loc[:, FEATURE_COLUMNS]

    _, scaled_features, labels = cluster_customers(features, DbscanConfig())
    data["Cluster"] = labels

    summarise_clusters(data, labels, DbscanConfig())

    # Plot using the unscaled (but imputed) feature values for interpretability
    imputed_features = build_preprocessing_pipeline().named_steps["imputer"].fit_transform(
        features
    )
    plot_clusters(imputed_features, labels)


if __name__ == "__main__":
    main()