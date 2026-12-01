import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("../data/raw/Mall_Customers.csv")

# Display first five records
print(df.head())

# Check dataset dimensions
print(df.shape)

# Check column information
print(df.info())

# Statistical summary
print(df.describe())

# Checking Missing Values
print(f'\nMissing Values by Column: \n{df.isnull().sum()}')

# Checking Duplicated Values
print(f'\nDuplicated Rows: {df.duplicated().sum()}')

# Checking Unique Items in each column
print('\nUniques Values in Each Column: \n')
for column in df.columns:
    print(column, df[column].nunique())

# Checking Data Types of Each Column
print(f'\nData Types of Each Column: \n{df.dtypes}')

# Visualizing the Age distribution in histogram
sns.histplot(df['Age'], kde=True)
plt.title('Customers Age Distribution')
plt.show()

# Visualizing the Annual income distribution in histogram
sns.histplot(df['Annual Income (k$)'])
plt.title('Annual income distribution')
plt.show()

# Visualizing the Spending Score in histogram
sns.histplot(df['Spending Score (1-100)'])
plt.title('Spending Score distribution')
plt.show()

# Visualizing the Gender Based Customers
sns.countplot(data=df, x='Gender')
plt.title('Gender Based Distribution')
plt.show()

# Visualizing the Income VS Spending Score
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', hue='Gender')
plt.title("Annual Income vs Spending Score")
plt.show()

# Selecting Features
features = df[['Annual Income (k$)', 'Spending Score (1-100)']]
print(features.head(5))
print(features.shape)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(
    features["Annual Income (k$)"],
    kde=True
)
plt.title("Annual Income Distribution")

plt.subplot(1, 2, 2)
sns.histplot(
    features["Spending Score (1-100)"],
    kde=True
)
plt.title("Spending Score Distribution")
plt.tight_layout()

plt.show()

print(features.describe())

scalar = StandardScaler()
X_scaled = scalar.fit_transform(features)

X_scaled_df = pd.DataFrame(X_scaled, columns=features.columns, index=features.index)
print(X_scaled_df.head(5))
print(X_scaled_df.describe())

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=X_scaled_df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)"
)

plt.title("Scaled Customer Data")

plt.show()

customer_information = df[
    [
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
].copy()

print("Original dataset shape:", df.shape)

print("Selected features shape:", features.shape)

print("Scaled dataset shape:", X_scaled.shape)

print("\nScaled feature means:")

print(X_scaled_df.mean())

print("\nScaled feature standard deviations:")

print(X_scaled_df.std(ddof=0))

print("\nMissing values in scaled dataset:")

print(X_scaled_df.isnull().sum())