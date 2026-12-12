import unittest

import numpy as np
from sklearn.datasets import load_digits

from visualize import compute_embeddings


class ComputeEmbeddingsTests(unittest.TestCase):
    def test_embeddings_have_two_coordinates_and_finite_metrics(self) -> None:
        digits = load_digits()
        pca, tsne, explained_variance, kl_divergence = compute_embeddings(
            digits.data[:64]
        )

        self.assertEqual(pca.shape, (64, 2))
        self.assertEqual(tsne.shape, (64, 2))
        self.assertTrue(np.isfinite(pca).all())
        self.assertTrue(np.isfinite(tsne).all())
        self.assertGreater(explained_variance, 0)
        self.assertLessEqual(explained_variance, 1)
        self.assertTrue(np.isfinite(kl_divergence))

    def test_rejects_too_few_samples(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than 30 samples"):
            compute_embeddings(np.zeros((30, 64)))

    def test_rejects_empty_feature_array(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one feature"):
            compute_embeddings(np.zeros((31, 0)))


if __name__ == "__main__":
    unittest.main()
