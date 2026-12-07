import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Load the handwritten digits dataset
digits = load_digits()

# Features
X = digits.data

# Target labels
y = digits.target

# Display first five records
print(X[:5])

# Display dataset shape
print("Dataset Shape:", X.shape)

# Display target values
print("Target Labels:", y)

# Create StandardScaler object
scaler = StandardScaler()

# Standardize the dataset
X_scaled = scaler.fit_transform(X)

# Display standardized data
print(X_scaled[:5])

# Create t-SNE model
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    max_iter=1000,
    random_state=42,
    init='pca'
)

# Apply t-SNE to the standardized data
X_tsne = tsne.fit_transform(X_scaled)

# Display transformed data
print(X_tsne[:5])

# Display new shape
print("New Dataset Shape:", X_tsne.shape)


# ==========================================================
# VISUALIZATION OF DIGITS DATASET BEFORE AND AFTER t-SNE
# 1. Original Images (8x8)
# 2. t-SNE 2D Visualization
# 3. t-SNE 3D Visualization
# ==========================================================

# Step 1: Import Libraries
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Step 2: Load Digits Dataset
digits = load_digits()

X = digits.data
y = digits.target

print("Original Dataset Shape:", X.shape)

# ==========================================================
# VISUALIZATION 1: BEFORE APPLYING t-SNE
# Display Original Handwritten Digit Images
# ==========================================================

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):

    # Display original 8x8 digit image
    ax.imshow(digits.images[i], cmap='gray')

    # Display actual digit label
    ax.set_title(f"Digit: {y[i]}")

    ax.axis('off')

plt.suptitle("Original Handwritten Digits (Before t-SNE)")
plt.tight_layout()
plt.show()


# ==========================================================
# Step 3: Standardize the Dataset
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================================
# VISUALIZATION 2: AFTER APPLYING t-SNE (2D)
# ==========================================================

# Create 2D t-SNE model
tsne_2d = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    max_iter=1000,
    random_state=42,
    init='pca'
)

# Apply t-SNE
X_tsne_2d = tsne_2d.fit_transform(X_scaled)

# Display 2D scatter plot
plt.figure(figsize=(12, 8))

scatter = plt.scatter(
    X_tsne_2d[:, 0],
    X_tsne_2d[:, 1],
    c=y,
    cmap='tab10',
    s=15,
    alpha=0.8
)

plt.colorbar(scatter, label='Digit Labels')

plt.title("Digits Dataset Visualization After t-SNE (2D)")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ==========================================================
# VISUALIZATION 3: AFTER APPLYING t-SNE (3D)
# ==========================================================

# Import 3D plotting support
from mpl_toolkits.mplot3d import Axes3D

# Create 3D t-SNE model
tsne_3d = TSNE(
    n_components=3,
    perplexity=30,
    learning_rate=200,
    max_iter=1000,
    random_state=42,
    init='pca'
)

# Apply t-SNE
X_tsne_3d = tsne_3d.fit_transform(X_scaled)

# Create 3D figure
fig = plt.figure(figsize=(12, 9))

ax = fig.add_subplot(111, projection='3d')

# Create 3D scatter plot
scatter = ax.scatter(
    X_tsne_3d[:, 0],
    X_tsne_3d[:, 1],
    X_tsne_3d[:, 2],
    c=y,
    cmap='tab10',
    s=15,
    alpha=0.8
)

# Add color bar
fig.colorbar(scatter, ax=ax, label='Digit Labels', pad=0.1)

ax.set_title("Digits Dataset Visualization After t-SNE (3D)")

ax.set_xlabel("t-SNE Component 1")
ax.set_ylabel("t-SNE Component 2")
ax.set_zlabel("t-SNE Component 3")

plt.tight_layout()
plt.show()
