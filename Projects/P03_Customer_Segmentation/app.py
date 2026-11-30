import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/Mall_Customers.csv")

# Display first five records
print(df.head())

# Check dataset dimensions
print(df.shape)

# Check column information
print(df.info())

# Statistical summary
print(df.describe())