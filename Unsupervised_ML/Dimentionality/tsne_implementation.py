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

# Create a figure
plt.figure(figsize=(12, 8))

# Create scatter plot
scatter = plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=y,
    cmap='tab10',
    s=15
)

# Add color bar
plt.colorbar(scatter, label='Digit Labels')

# Add title
plt.title("t-SNE Visualization of Digits Dataset")

# Add axis labels
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")

# Display grid
plt.grid(alpha=0.3)

# Display the graph
plt.show()