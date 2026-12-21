import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame({
    "City": ["Lahore", "Karachi", "Islamabad", "Lahore"]
})

# One Hot Encoding Method
encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

encoded = encoder.fit_transform(df[["City"]])

encoded_df = pd.DataFrame(
    encoded,
    columns=encoder.get_feature_names_out(["City"])
)

print(encoded_df)


import pandas as pd

from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame({
    "City": [
        "Lahore",
        "Karachi",
        "Islamabad",
        "Lahore",
        "Karachi"
    ]
})

lencoder = LabelEncoder()

df["City_Encoded"] = lencoder.fit_transform(df["City"])

print(df)