
# ==========================================================
# LINEAR DISCRIMINANT ANALYSIS (LDA)
# Classification and Dimensionality Reduction
# Dataset: Wine Dataset
# ==========================================================

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# Step 2: Load Dataset
# ==========================================================

wine = load_wine()

X = wine.data
y = wine.target

# Create DataFrame
df = pd.DataFrame(X, columns=wine.feature_names)
df['target'] = y

print("First Five Records:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nClass Distribution:")
print(df['target'].value_counts().sort_index())


# ==========================================================
# Step 3: Separate Features and Target
# ==========================================================

X = df.drop('target', axis=1)
y = df['target']


# ==========================================================
# Step 4: Split Dataset
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ==========================================================
# Step 5: Create LDA Classification Model
# ==========================================================

lda = LinearDiscriminantAnalysis(
    solver='svd'
)


# ==========================================================
# Step 6: Train Model
# ==========================================================

lda.fit(X_train, y_train)

print("\nLDA Model Training Completed!")


# ==========================================================
# Step 7: Make Predictions
# ==========================================================

y_pred = lda.predict(X_test)

print("\nActual Values:")
print(y_test.values)

print("\nPredicted Values:")
print(y_pred)


# ==========================================================
# Step 8: Evaluate Model
# ==========================================================

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Visualize Confusion Matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=wine.target_names,
    yticklabels=wine.target_names
)

plt.title("LDA Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.show()


# Classification Report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=wine.target_names
    )
)


# ==========================================================
# Step 9: LDA Dimensionality Reduction
# ==========================================================

lda_visual = LinearDiscriminantAnalysis(
    n_components=2
)

# Transform original features into 2 dimensions
X_lda = lda_visual.fit_transform(X, y)

print("\nOriginal Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_lda.shape)


# ==========================================================
# Step 10: Visualize Reduced Dataset
# ==========================================================

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_lda[:, 0],
    X_lda[:, 1],
    c=y,
    cmap='viridis',
    s=50,
    alpha=0.8
)

plt.colorbar(scatter, label='Wine Classes')

plt.title("LDA Dimensionality Reduction")

plt.xlabel("LDA Component 1")
plt.ylabel("LDA Component 2")

plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
