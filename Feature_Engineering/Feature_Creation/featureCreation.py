import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

# Original feature
X = np.array([
    [2],
    [3],
    [4],
    [5]
])

# Create polynomial features of degree 2
poly = PolynomialFeatures(degree=2)

X_poly = poly.fit_transform(X)

df = pd.DataFrame(
    X_poly,
    columns=poly.get_feature_names_out(['X'])
)

print(df)