import numpy as np
import pandas as pd

df = pd.read_csv("Data/house_price_prediction.csv")
print(df.head(5))
print(f'Column Names: {df.columns}')
print(df.describe())
print(df.dtypes)
print(df.info(5))