from __future__ import annotations

from io import BytesIO
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from app import app
from src.evaluation import evaluate_clustering
from src.preprocessing import DEFAULT_FEATURES, prepare_features
from src.service import analyze_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Mall_Customers.csv"


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = pd.read_csv(SAMPLE_DATA_PATH)

    def test_selected_features_are_numeric_and_exclude_identifier(self) -> None:
        prepared = prepare_features(self.dataset, list(DEFAULT_FEATURES))
        self.assertEqual(list(prepared.columns), list(DEFAULT_FEATURES))
        self.assertNotIn("CustomerID", prepared.columns)
        self.assertTrue(np.isfinite(prepared.to_numpy()).all())

    def test_missing_selected_feature_values_are_rejected(self) -> None:
        dataset = self.dataset.copy()
        dataset.loc[0, "Age"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or non-numeric"):
            prepare_features(dataset, ["Age", "Annual Income (k$)"])


class ClusteringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = pd.read_csv(SAMPLE_DATA_PATH)

    def test_each_supported_algorithm_returns_complete_assignments(self) -> None:
        options = {
            "kmeans": {"n_clusters": "5"},
            "hierarchical": {"n_clusters": "5", "linkage": "ward"},
            "dbscan": {"eps": "0.5", "min_samples": "5"},
            "gmm": {"n_clusters": "5", "covariance_type": "full"},
        }
        for algorithm, parameters in options.items():
            with self.subTest(algorithm=algorithm):
                result = analyze_dataset(
                    self.dataset,
                    list(DEFAULT_FEATURES),
                    algorithm,
                    parameters,
                    "Mall_Customers.csv",
                )
                self.assertEqual(result["row_count"], len(self.dataset))
                self.assertEqual(len(result["rows"]), len(self.dataset))
                self.assertEqual(len(result["scatter"]["points"]), len(self.dataset))
                self.assertIn("Cluster", result["rows"][0])
                self.assertIn("Segment", result["rows"][0])
                self.assertEqual(
                    result["evaluation"]["noise_count"],
                    sum(row["Cluster"] == -1 for row in result["rows"]),
                )

    def test_evaluation_excludes_dbscan_noise_and_reports_its_count(self) -> None:
        values = np.array([[0.0], [0.1], [4.0], [4.1], [20.0]])
        labels = np.array([0, 0, 1, 1, -1])
        evaluation = evaluate_clustering(values, labels)
        self.assertEqual(evaluation["noise_count"], 1)
        self.assertEqual(evaluation["evaluated_count"], 4)
        self.assertIsNotNone(evaluation["silhouette"])

    def test_all_noise_dbscan_results_remain_renderable(self) -> None:
        result = analyze_dataset(
            self.dataset,
            list(DEFAULT_FEATURES),
            "dbscan",
            {"eps": "0.001", "min_samples": "5"},
            "Mall_Customers.csv",
        )
        self.assertEqual(result["cluster_count"], 0)
        self.assertEqual(result["evaluation"]["noise_count"], len(self.dataset))
        self.assertIsNone(result["evaluation"]["silhouette"])
        self.assertTrue(
            all(point["segment"] == "Noise / unassigned" for point in result["scatter"]["points"])
        )

    def test_age_can_be_added_as_a_third_clustering_feature(self) -> None:
        result = analyze_dataset(
            self.dataset,
            ["Age", *DEFAULT_FEATURES],
            "kmeans",
            {"n_clusters": "5"},
            "Mall_Customers.csv",
        )
        self.assertIn("Age", result["features"])
        self.assertEqual(result["row_count"], len(self.dataset))


class ApplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_sample_overview_and_dashboard_are_available(self) -> None:
        page = self.client.get("/")
        overview = self.client.get("/api/sample")
        self.assertEqual(page.status_code, 200)
        self.assertEqual(overview.status_code, 200)
        self.assertEqual(overview.get_json()["row_count"], 200)

    def test_upload_with_missing_feature_returns_actionable_error(self) -> None:
        csv_text = (
            "Age,Annual Income (k$),CustomerID\n"
            "18,20,1\n"
            "30,40,2\n"
            "45,60,3\n"
        )
        response = self.client.post(
            "/api/analyze",
            data={
                "file": (BytesIO(csv_text.encode("utf-8")), "customers.csv"),
                "algorithm": "kmeans",
                "features": ["Annual Income (k$)", "Spending Score (1-100)"],
                "n_clusters": "2",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("missing selected feature", response.get_json()["error"])

    def test_valid_customer_csv_upload_returns_segmented_rows(self) -> None:
        csv_text = (
            "CustomerID,Age,Annual Income (k$),Spending Score (1-100)\n"
            "1,18,20,20\n"
            "2,30,40,40\n"
            "3,45,60,70\n"
        )
        response = self.client.post(
            "/api/analyze",
            data={
                "file": (BytesIO(csv_text.encode("utf-8")), "customers.csv"),
                "algorithm": "kmeans",
                "features": ["Annual Income (k$)", "Spending Score (1-100)"],
                "n_clusters": "2",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["row_count"], 3)
        self.assertTrue(all("Cluster" in row and "Segment" in row for row in result["rows"]))
        self.assertEqual(
            list(result["rows"][0]),
            [
                "CustomerID",
                "Age",
                "Annual Income (k$)",
                "Spending Score (1-100)",
                "Cluster",
                "Segment",
            ],
        )


if __name__ == "__main__":
    unittest.main()
