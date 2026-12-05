"""
curse_of_dimensionality.py
Demonstrates the curse of dimensionality and its implications.

Requirements: numpy, matplotlib, scikit-learn
Install:  pip install numpy matplotlib scikit-learn
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.special import gammaln

# ----------------------------------------------------------------------
# 1. Distance concentration: max/min distance ratio for random points
# ----------------------------------------------------------------------
def distance_concentration(dims, n_points=500, n_trials=10, seed=0):
    """
    For each dimension d, sample n_points uniform points in [0,1]^d,
    compute pairwise Euclidean distances, and report:
        - mean(min distance) / mean(max distance)
        - ratio of (max - min) / min  -> approaches 0 as d grows
    """
    rng = np.random.default_rng(seed)
    ratios = []
    for d in dims:
        trial_ratios = []
        for _ in range(n_trials):
            X = rng.random((n_points, d))
            # pairwise distances (vectorized)
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
            sq = np.sum(X**2, axis=1)
            d2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
            np.fill_diagonal(d2, np.inf)  # ignore self-distance
            d2 = np.clip(d2, 0, None)
            dist = np.sqrt(d2)
            dmin = dist.min()
            dmax = dist.max()
            trial_ratios.append((dmax - dmin) / dmin)
        ratios.append(np.mean(trial_ratios))
    return np.array(ratios)


# ----------------------------------------------------------------------
# 2. Volume of unit hypersphere vs hypercube
# ----------------------------------------------------------------------
def hypersphere_volume(d):
    """Volume of unit ball in d dimensions: V_d = pi^(d/2) / Gamma(d/2 + 1)."""
    return np.exp(0.5 * d * np.log(np.pi) - gammaln(d / 2 + 1))


def volume_ratio(dims):
    """Fraction of the cube [-1,1]^d occupied by the unit ball."""
    return np.array([hypersphere_volume(d) / (2.0 ** d) for d in dims])


# ----------------------------------------------------------------------
# 3. Sparsity: fraction of cube covered by a small ball
# ----------------------------------------------------------------------
def ball_covering_fraction(dims, radius=0.5):
    """
    Fraction of the unit cube [0,1]^d covered by a ball of given radius
    centered at the cube center. Even a large radius covers almost nothing
    in high dimensions.
    """
    return np.array([hypersphere_volume(d) * (radius ** d) for d in dims])


# ----------------------------------------------------------------------
# 4. kNN degradation with dimensionality
# ----------------------------------------------------------------------
def knn_accuracy_vs_dim(dims, n_samples=2000, n_informative=2, k=5, seed=0):
    """
    Keep the number of *informative* features fixed (2), pad with pure noise.
    Accuracy should degrade as noise dimensions grow -> illustration of the
    curse: irrelevant dimensions dominate distance metrics.
    """
    accs = []
    for d in dims:
        X, y = make_classification(
            n_samples=n_samples,
            n_features=d,
            n_informative=min(n_informative, d),
            n_redundant=0,
            n_repeated=0,
            n_classes=2,
            n_clusters_per_class=1,
            class_sep=1.0,
            flip_y=0.01,
            random_state=seed,
        )
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=seed
        )
        clf = KNeighborsClassifier(n_neighbors=k)
        clf.fit(X_tr, y_tr)
        accs.append(accuracy_score(y_te, clf.predict(X_te)))
    return np.array(accs)


# ----------------------------------------------------------------------
# 5. Fraction of points within 10% of the minimum distance (hubness-like)
# ----------------------------------------------------------------------
def fraction_near_min(dims, n_points=300, n_trials=10, seed=0):
    """
    For random uniform points, compute for each point the fraction of other
    points whose distance is within 10% of that point's nearest-neighbor
    distance. Low values => distances concentrated / indistinguishable.
    """
    rng = np.random.default_rng(seed)
    fracs = []
    for d in dims:
        trial = []
        for _ in range(n_trials):
            X = rng.random((n_points, d))
            sq = np.sum(X**2, axis=1)
            d2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
            np.fill_diagonal(d2, np.inf)
            dist = np.sqrt(np.clip(d2, 0, None))
            nn = dist.min(axis=1, keepdims=True)
            within = (dist <= 1.1 * nn).sum(axis=1) - 1  # exclude self-ish
            trial.append(within.mean() / (n_points - 1))
        fracs.append(np.mean(trial))
    return np.array(fracs)


# ----------------------------------------------------------------------
# Main: run all experiments and plot
# ----------------------------------------------------------------------
def main():
    dims = np.arange(1, 51)

    # 1. Distance concentration ratio
    conc_ratio = distance_concentration(dims)

    # 2. Volume ratio ball/cube
    vol_ratio = volume_ratio(dims)

    # 3. Ball covering fraction (radius 0.5 in unit cube)
    cover = ball_covering_fraction(dims, radius=0.5)

    # 4. kNN accuracy
    knn_dims = np.arange(2, 41, 2)
    knn_acc = knn_accuracy_vs_dim(knn_dims, n_informative=2, k=5)

    # 5. Fraction near min distance
    near_min = fraction_near_min(dims[:40])

    # ---------------- Plot ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.plot(dims, conc_ratio, marker="o", ms=3)
    ax.set_title("1. Distance concentration: (max−min)/min\n→ distances collapse")
    ax.set_xlabel("dimension d"); ax.set_ylabel("ratio")
    ax.grid(True)

    ax = axes[0, 1]
    ax.semilogy(dims, vol_ratio, marker="o", ms=3)
    ax.set_title("2. Volume(unit ball) / Volume(cube [-1,1]^d)")
    ax.set_xlabel("dimension d"); ax.set_ylabel("fraction (log)")
    ax.grid(True)

    ax = axes[1, 0]
    ax.semilogy(dims, cover, marker="o", ms=3)
    ax.set_title("3. Fraction of unit cube covered by ball r=0.5\n→ sparsity")
    ax.set_xlabel("dimension d"); ax.set_ylabel("fraction (log)")
    ax.grid(True)

    ax = axes[1, 1]
    ax.plot(knn_dims, knn_acc, marker="s", label="kNN (5), 2 informative")
    ax2 = ax.twinx()
    ax2.plot(dims[:40], near_min, color="tab:red", alpha=0.6,
             label="fraction near min dist")
    ax.set_title("4. kNN accuracy vs dim (fixed signal) + near-min fraction")
    ax.set_xlabel("dimension d")
    ax.set_ylabel("accuracy (kNN)")
    ax2.set_ylabel("fraction near min dist (red)")
    ax.grid(True)

    fig.suptitle("Curse of Dimensionality — Implications", fontsize=14, y=1.02)
    fig.tight_layout()
    plt.savefig("curse_of_dimensionality.png", dpi=140, bbox_inches="tight")
    print("Saved: curse_of_dimensionality.png")

    # ---------------- Console summary ----------------
    print("\n=== Summary Table ===")
    header = f"{'d':>4} | {'(max-min)/min':>15} | {'ball/cube':>12} | " \
             f"{'ball(0.5) cover':>15}"
    print(header)
    print("-" * len(header))
    for d in [1, 2, 5, 10, 20, 30, 40, 50]:
        i = d - 1
        print(f"{d:>4} | {conc_ratio[i]:>15.4f} | {vol_ratio[i]:>12.3e} | "
              f"{cover[i]:>15.3e}")

    print("\n=== kNN accuracy (2 informative features) ===")
    for d, a in zip(knn_dims, knn_acc):
        print(f"d={d:>2}  accuracy={a:.4f}")


if __name__ == "__main__":
    main()