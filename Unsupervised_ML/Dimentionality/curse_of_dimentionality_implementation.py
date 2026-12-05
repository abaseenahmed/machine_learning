"""
curse_of_dimensionality_demo.py
A simple, runnable demo of the curse of dimensionality.

Install: pip install numpy matplotlib scikit-learn
Run:     python curse_of_dimensionality_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# =====================================================================
# PROBLEM 1: Distances become meaningless
# =====================================================================
def show_distance_collapse():
    print("\n" + "=" * 65)
    print("PROBLEM 1: Distances become meaningless")
    print("=" * 65)
    print(f"{'dims':>5} | {'closest':>10} | {'farthest':>10} | {'ratio':>8}")
    print("-" * 45)

    rng = np.random.default_rng(42)
    for d in [2, 5, 10, 50, 100, 500]:
        # Put 100 random points in a d-dimensional cube
        X = rng.random((100, d))

        # Compute distances from the FIRST point to all others
        dists = np.linalg.norm(X - X[0], axis=1)
        dists = dists[dists > 0]  # remove self (distance 0)

        closest  = dists.min()
        farthest = dists.max()
        ratio    = farthest / closest

        print(f"{d:>5} | {closest:>10.4f} | {farthest:>10.4f} | {ratio:>8.3f}")

    print("\n>> Notice: ratio → 1. 'Closest' and 'farthest' look the same.")
    print(">> In 500D, everyone is equally close/far. Distance is useless.")


# =====================================================================
# PROBLEM 2: Most volume is in the corners
# =====================================================================
def show_volume_in_corners():
    print("\n" + "=" * 65)
    print("PROBLEM 2: The ball occupies ~0% of the cube in high dims")
    print("=" * 65)

    from scipy.special import gammaln

    def ball_volume(d):
        # Volume of unit-radius ball in d dims
        return np.exp(0.5 * d * np.log(np.pi) - gammaln(d / 2 + 1))

    print(f"{'dims':>5} | {'ball volume':>15} | {'cube volume':>12} | {'% ball fills':>13}")
    print("-" * 55)
    for d in [1, 2, 3, 5, 10, 20, 50, 100]:
        ball = ball_volume(d)                   # ball radius 1
        cube = 2 ** d                           # cube side 2 (from -1 to 1)
        pct  = 100 * ball / cube
        print(f"{d:>5} | {ball:>15.4e} | {cube:>12.4e} | {pct:>12.6f}%")

    print("\n>> In 100D, the ball fills ~10^-70 % of the cube.")
    print(">> Everything lives in the corners — far from the center.")


# =====================================================================
# PROBLEM 3: Sparsity — you need exponentially more data
# =====================================================================
def show_sparsity():
    print("\n" + "=" * 65)
    print("PROBLEM 3: Sparsity — samples needed explodes")
    print("=" * 65)

    print(f"{'dims':>5} | {'points for 10/axis':>20} | {'written out':>20}")
    print("-" * 55)
    for d in [1, 2, 3, 5, 10, 20]:
        n = 10 ** d
        readable = f"{n:.0e}"
        print(f"{d:>5} | {n:>20,d} | {readable:>20}")

    print("\n>> 20 dims with 10 bins each = 10^20 = 100 quintillion samples.")
    print(">> No dataset is that big. In high-D, data is ALWAYS sparse.")


# =====================================================================
# PROBLEM 4: kNN accuracy drops as we add noise dimensions
# =====================================================================
def show_knn_degrades():
    print("\n" + "=" * 65)
    print("PROBLEM 4: kNN gets worse with more (noisy) features")
    print("=" * 65)

    # We always keep 2 *informative* features. We add noise features.
    print(f"{'total features':>15} | {'kNN accuracy':>13}")
    print("-" * 32)

    for d in [2, 5, 10, 20, 40, 80]:
        X, y = make_classification(
            n_samples=1500,
            n_features=d,
            n_informative=2,       # only 2 features matter
            n_redundant=0,
            n_repeated=0,
            n_classes=2,
            flip_y=0.02,
            random_state=42,
        )
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        clf = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)
        acc = accuracy_score(yte, clf.predict(Xte))
        print(f"{d:>15} | {acc:>13.4f}")

    print("\n>> Same signal (2 informative features), just more noise.")
    print(">> Accuracy collapses: noise features dominate the distance.")


# =====================================================================
# PROBLEM 5: Overfitting explodes with too many features
# =====================================================================
def show_overfitting():
    print("\n" + "=" * 65)
    print("PROBLEM 5: Overfitting — train accuracy 100%, test terrible")
    print("=" * 65)
    from sklearn.tree import DecisionTreeClassifier

    print(f"{'features':>8} | {'samples':>8} | {'train acc':>10} | {'test acc':>10}")
    print("-" * 45)

    for d in [5, 20, 50, 100]:
        X, y = make_classification(
            n_samples=200, n_features=d, n_informative=3,
            n_redundant=0, n_repeated=0, flip_y=0.05, random_state=0,
        )
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0)
        tree = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
        print(f"{d:>8} | {len(Xtr):>8} | "
              f"{accuracy_score(ytr, tree.predict(Xtr)):>10.4f} | "
              f"{accuracy_score(yte, tree.predict(Xte)):>10.4f}")

    print("\n>> Model perfectly memorizes training data but fails on new data.")
    print(">> This is overfitting — the curse makes it far worse.")


# =====================================================================
# VISUALIZATION: the classic "distance ratio" plot
# =====================================================================
def plot_distance_collapse():
    rng = np.random.default_rng(0)
    dims = list(range(1, 101, 2))
    ratios = []

    for d in dims:
        X = rng.random((200, d))
        # pairwise distances via broadcasting
        diff = X[:, None, :] - X[None, :, :]
        D = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(D, np.inf)
        ratios.append(D.max() / D.min())

    plt.figure(figsize=(8, 5))
    plt.plot(dims, ratios, marker="o", ms=3, color="crimson")
    plt.axhline(1.0, linestyle="--", color="gray", label="ratio = 1 (no contrast)")
    plt.title("Curse of Dimensionality: max-distance / min-distance\n"
              "Ratio → 1 means distances are useless")
    plt.xlabel("Number of dimensions")
    plt.ylabel("farthest distance / closest distance")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("curse_of_dimensionality.png", dpi=130)
    print("\nSaved plot: curse_of_dimensionality.png")


# =====================================================================
# RUN EVERYTHING
# =====================================================================
if __name__ == "__main__":
    show_distance_collapse()
    show_volume_in_corners()
    show_sparsity()
    show_knn_degrades()
    show_overfitting()
    plot_distance_collapse()
    print("\n✅ Done. All five problems of the curse demonstrated.")