"""Compare PCA and t-SNE embeddings of scikit-learn's handwritten digits."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

PROJECT_ROOT = Path(__file__).resolve().parent


def compute_embeddings(
    features: np.ndarray,
    random_state: int = 42,
    perplexity: float = 30,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return 2D PCA and t-SNE coordinates plus their summary metrics."""
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError(
            "Expected a 2D feature array with at least one feature."
        )
    if not np.isfinite(perplexity) or perplexity <= 0:
        raise ValueError("t-SNE perplexity must be a finite number greater than 0.")
    if perplexity >= features.shape[0]:
        raise ValueError(
            "Expected more samples than the t-SNE perplexity "
            f"({perplexity:g})."
        )

    pca = PCA(n_components=min(50, *features.shape), random_state=random_state)
    reduced_features = pca.fit_transform(features)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=1_000,
        random_state=random_state,
    )
    tsne_coordinates = tsne.fit_transform(reduced_features)
    return (
        reduced_features[:, :2],
        tsne_coordinates,
        float(pca.explained_variance_ratio_[:2].sum()),
        float(tsne.kl_divergence_),
    )


def save_plot(
    pca_coordinates: np.ndarray,
    tsne_coordinates: np.ndarray,
    labels: np.ndarray,
    explained_variance: float,
    output_path: Path,
    show: bool = False,
) -> None:
    """Save a side-by-side, digit-colored comparison of both embeddings."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    colors = {"c": labels, "cmap": "tab10", "vmin": -0.5, "vmax": 9.5}

    pca_scatter = axes[0].scatter(
        pca_coordinates[:, 0], pca_coordinates[:, 1], s=13, alpha=0.75, **colors
    )
    axes[0].set_title(f"PCA\nFirst two components: {explained_variance:.1%} variance")
    axes[0].set_xlabel("Principal component 1")
    axes[0].set_ylabel("Principal component 2")

    axes[1].scatter(
        tsne_coordinates[:, 0], tsne_coordinates[:, 1], s=13, alpha=0.75, **colors
    )
    axes[1].set_title("t-SNE\nFit after PCA reduction to at most 50 dimensions")
    axes[1].set_xlabel("t-SNE component 1")
    axes[1].set_ylabel("t-SNE component 2")

    figure.suptitle("Handwritten digit embeddings", fontsize=17, fontweight="bold")
    figure.colorbar(
        pca_scatter,
        ax=axes,
        ticks=range(10),
        label="Digit label",
        shrink=0.85,
    )
    for axis in axes:
        axis.grid(alpha=0.15)
        axis.set_axisbelow(True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize scikit-learn handwritten digits with PCA and t-SNE."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "digit_embeddings.png",
        help="Path for the comparison image (default: reports/digit_embeddings.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the plot after saving it.",
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30,
        help="t-SNE perplexity; must be positive and less than the sample count (default: 30).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Seed for reproducible PCA and t-SNE results (default: 42).",
    )
    args = parser.parse_args()

    digits = load_digits()
    pca_coordinates, tsne_coordinates, explained_variance, kl_divergence = (
        compute_embeddings(
            digits.data,
            random_state=args.random_state,
            perplexity=args.perplexity,
        )
    )
    output_path = args.output.resolve()
    save_plot(
        pca_coordinates,
        tsne_coordinates,
        digits.target,
        explained_variance,
        output_path,
        show=args.show,
    )

    print(
        f"Dataset: {len(digits.data):,} images, each "
        f"{digits.images.shape[1]}x{digits.images.shape[2]} pixels"
    )
    print(f"PCA variance in first two components: {explained_variance:.1%}")
    print(f"t-SNE final KL divergence: {kl_divergence:.4f}")
    print(f"Plot saved to: {output_path}")


if __name__ == "__main__":
    main()
