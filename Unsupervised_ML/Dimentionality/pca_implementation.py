import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------
# 1. Load a real dataset
#    Wine dataset: 178 samples, 13 features, 3 classes
# ---------------------------------------------------------------------
data = load_wine()
X = data.data          # (178, 13)
y = data.target        # class labels: 0, 1, 2
feature_names = data.feature_names

print("=" * 60)
print("DATASET BEFORE PCA")
print("=" * 60)
print(f"Samples : {X.shape[0]}")
print(f"Features: {X.shape[1]}")
print(f"Classes : {np.unique(y)}")
print(f"Feature names: {feature_names}")

# ---------------------------------------------------------------------
# 2. Standardize (very important before PCA)
# ---------------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------------------
# 3. Apply PCA
#    We reduce 13 -> 2 dimensions for visualization
# ---------------------------------------------------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\n" + "=" * 60)
print("AFTER PCA")
print("=" * 60)
print(f"New shape        : {X_pca.shape}")
print(f"Explained variance: {pca.explained_variance_ratio_}")
print(f"Total variance kept: "
      f"{pca.explained_variance_ratio_.sum() * 100:.2f}%")

# ---------------------------------------------------------------------
# 4. Plot BEFORE vs AFTER side by side
# ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# --- BEFORE PCA: plot 2 raw features (alcohol vs malic acid) ---
ax = axes[0]
scatter = ax.scatter(
    X_scaled[:, 0], X_scaled[:, 1],
    c=y, cmap="viridis", edgecolor="k", s=50
)
ax.set_title("BEFORE PCA\n(2 of 13 original features)")
ax.set_xlabel(f"Feature 1: {feature_names[0]} (standardized)")
ax.set_ylabel(f"Feature 2: {feature_names[1]} (standardized)")
ax.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax, label="Wine class")

# --- AFTER PCA: plot PC1 vs PC2 ---
ax = axes[1]
scatter = ax.scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=y, cmap="viridis", edgecolor="k", s=50
)
ax.set_title("AFTER PCA\n(13 features → 2 principal components)")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
ax.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax, label="Wine class")

plt.tight_layout()
plt.savefig("pca_before_after.png", dpi=130, bbox_inches="tight")
print("\n✅ Saved: pca_before_after.png")

# ---------------------------------------------------------------------
# 5. Scree plot: how much variance each component explains
# ---------------------------------------------------------------------
pca_full = PCA().fit(X_scaled)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Individual variance per component
axes[0].bar(
    range(1, len(pca_full.explained_variance_ratio_) + 1),
    pca_full.explained_variance_ratio_,
    color="steelblue", edgecolor="k"
)
axes[0].set_title("Scree Plot — Variance per Component")
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Explained variance ratio")
axes[0].grid(True, alpha=0.3, axis="y")

# Cumulative variance
axes[1].plot(
    range(1, len(cum_var) + 1), cum_var,
    "o-", color="darkorange"
)
axes[1].axhline(0.95, color="red", ls="--", label="95% threshold")
axes[1].set_title("Cumulative Explained Variance")
axes[1].set_xlabel("Number of components")
axes[1].set_ylabel("Cumulative variance")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("pca_scree_plot.png", dpi=130, bbox_inches="tight")
print("✅ Saved: pca_scree_plot.png")

# ---------------------------------------------------------------------
# 6. Summary
# ---------------------------------------------------------------------
n_for_95 = np.argmax(cum_var >= 0.95) + 1
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Original dimensions : {X.shape[1]}")
print(f"Reduced dimensions  : 2")
print(f"Variance kept (2 PCs): "
      f"{pca.explained_variance_ratio_.sum() * 100:.2f}%")
print(f"Components needed for 95% variance: {n_for_95}")

# Show the plot window
plt.show()