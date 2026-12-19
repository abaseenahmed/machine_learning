from pathlib import Path

import pandas as pd
from sklearn.preprocessing import PolynomialFeatures


DATA_DIR = Path(__file__).resolve().parents[1] / "Data"
INPUT_PATH = DATA_DIR / "house_price_prediction.csv"
OUTPUT_PATH = DATA_DIR / "house_price_prediction_featured.csv"

INTERACTION_COLUMNS = ("sqft_living", "bedrooms", "bathrooms")
INTERACTION_FEATURE_NAMES = (
    "sqft_living_x_bedrooms",
    "sqft_living_x_bathrooms",
    "bedrooms_x_bathrooms",
)


def create_house_price_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the house-price data with engineered features."""
    required_columns = {
        "date",
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "yr_renovated",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    featured = data.copy()
    sale_date = pd.to_datetime(featured["date"], errors="raise")
    sale_year = sale_date.dt.year
    featured["sale_year"] = sale_year
    featured["sale_month"] = sale_date.dt.month
    featured["sale_day_of_week"] = sale_date.dt.day_of_week

    featured["house_age_at_sale"] = (sale_year - featured["yr_built"]).clip(
        lower=0,
    )
    valid_renovation = (
        (featured["yr_renovated"] > 0)
        & (featured["yr_renovated"] >= featured["yr_built"])
        & (featured["yr_renovated"] <= sale_year)
    )
    effective_renovation_year = featured["yr_renovated"].where(
        valid_renovation, featured["yr_built"]
    )
    featured["was_renovated"] = valid_renovation.astype("int8")
    featured["years_since_renovation"] = (
        sale_year - effective_renovation_year
    ).clip(lower=0)

    featured["sqft_per_bedroom"] = (
        featured["sqft_living"]
        .div(featured["bedrooms"].replace(0, pd.NA))
        .fillna(0)
    )
    featured["bathrooms_per_bedroom"] = (
        featured["bathrooms"]
        .div(featured["bedrooms"].replace(0, pd.NA))
        .fillna(0)
    )
    featured["basement_sqft_ratio"] = (
        featured["sqft_basement"]
        .div(featured["sqft_living"].replace(0, pd.NA))
        .fillna(0)
    )
    featured["lot_to_living_sqft_ratio"] = (
        featured["sqft_lot"]
        .div(featured["sqft_living"].replace(0, pd.NA))
        .fillna(0)
    )

    polynomial = PolynomialFeatures(
        degree=2,
        interaction_only=True,
        include_bias=False,
    )
    interaction_values = polynomial.fit_transform(
        featured[list(INTERACTION_COLUMNS)]
    )
    interactions = pd.DataFrame(
        interaction_values[:, len(INTERACTION_COLUMNS) :],
        columns=INTERACTION_FEATURE_NAMES,
        index=featured.index,
    )
    return pd.concat([featured, interactions], axis=1)


def apply_feature_creation(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """Load the source CSV, create features, and save the resulting dataset."""
    data = pd.read_csv(input_path)
    featured = create_house_price_features(data)
    featured.to_csv(output_path, index=False)
    return featured


if __name__ == "__main__":
    result = apply_feature_creation()
    print(
        f"Saved {len(result)} rows and {len(result.columns)} columns "
        f"to {OUTPUT_PATH}"
    )
