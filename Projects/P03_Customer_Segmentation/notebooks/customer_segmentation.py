import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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