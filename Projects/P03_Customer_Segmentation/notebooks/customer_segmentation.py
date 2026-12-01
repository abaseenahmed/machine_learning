"""Exploratory analysis for the Mall Customers segmentation dataset.

Run this file from any working directory with:
    python notebooks/customer_segmentation.py

The # %% markers also make the sections executable as notebook-style cells in VS Code.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Mall_Customers.csv"
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import DEFAULT_FEATURES, prepare_features


# %%
def load_data() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


customers = load_data()
print(f"Dataset shape: {customers.shape[0]} rows x {customers.shape[1]} columns")
print(customers.head().to_string(index=False))
print(customers.dtypes.rename("data_type").to_string())
print(customers.describe(include="all").T.to_string())


# %%
quality_report = pd.DataFrame(
    {
        "missing_values": customers.isna().sum(),
        "unique_values": customers.nunique(dropna=True),
        "data_type": customers.dtypes.astype(str),
    }
)
print(f"Duplicate rows: {customers.duplicated().sum()}")
print(quality_report.to_string())


# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for axis, column in zip(
    axes.flat[:3],
    ("Age", "Annual Income (k$)", "Spending Score (1-100)"),
    strict=True,
):
    sns.histplot(data=customers, x=column, kde=True, ax=axis, color="#16877d")
    axis.set_title(f"{column} distribution")

sns.countplot(data=customers, x="Gender", ax=axes.flat[3], color="#16877d")
axes.flat[3].set_title("Customer gender")
fig.tight_layout()
plt.show()


# %%
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=customers,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Gender",
    palette="Set2",
    s=65,
)
plt.title("Annual income and spending score")
plt.tight_layout()
plt.show()


# %%
selected_features = prepare_features(customers, list(DEFAULT_FEATURES))
scaled_features = StandardScaler().fit_transform(selected_features)
scaled_preview = pd.DataFrame(
    scaled_features,
    columns=selected_features.columns,
    index=selected_features.index,
)

print("Selected features:", ", ".join(selected_features.columns))
print("Customer identifier excluded: CustomerID is not a behavioral feature.")
print(selected_features.describe().T.to_string())
print(scaled_preview.head().to_string(index=False))
print("\nFeature means after scaling:")
print(scaled_preview.mean().round(6).to_string())


# %%
observations = {
    "Average age": f"{customers['Age'].mean():.1f} years",
    "Average annual income": f"${customers['Annual Income (k$)'].mean():.1f}k",
    "Average spending score": f"{customers['Spending Score (1-100)'].mean():.1f}",
    "Income/spending relationship": (
        "The scatter plot shows variation in spending at similar income levels; "
        "income alone does not describe customer behavior."
    ),
}
for title, observation in observations.items():
    print(f"{title}: {observation}")
