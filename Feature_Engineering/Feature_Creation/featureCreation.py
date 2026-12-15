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
print('========================== Polynomial Features =======================')
print(df)

X2 = np.array([
    [1000, 2],
    [1500, 3],
    [2000, 4],
    [2500, 5]
])

poly = PolynomialFeatures(
    degree=2,
    interaction_only=True,
    include_bias=False
)

X_interaction = poly.fit_transform(X2)

df2 = pd.DataFrame(
    X_interaction,
    columns=poly.get_feature_names_out(
        ['House_Size', 'Bedrooms']
    )
)

print('========================== Interaction Terms =======================')
print(df2)