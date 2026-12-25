from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_regression
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "Data"
INPUT_PATH = DATA_DIR / "house_price_prediction.csv"
OUTPUT_PATH = DATA_DIR / "house_price_prediction_ml_ready.csv"
SELECTION_REPORT_PATH = DATA_DIR / "house_price_prediction_feature_selection.csv"

TARGET_COLUMN = "price"
REQUIRED_COLUMNS = {
    TARGET_COLUMN,
    "date",
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "street",
    "city",
    "statezip",
    "country",
}
CATEGORICAL_COLUMNS = ("city", "statezip", "country")
LABEL_COLUMN = "street_label"
POLYNOMIAL_COLUMNS = ("sqft_living", "sqft_lot", "house_age_at_sale")
SELECTION_SIZE = 20
RANDOM_STATE = 42


def _training_indices(row_count: int) -> np.ndarray:
    if row_count < 10:
        raise ValueError("At least 10 rows are required for feature selection.")
    train_indices, _ = train_test_split(
        np.arange(row_count),
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    return train_indices


def create_house_price_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create numeric, encoded features while preserving price as the target."""
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")
    if data.empty:
        raise ValueError("The input dataset has no rows.")

    sale_date = pd.to_datetime(data["date"], errors="raise")
    numeric_columns = [
        column
        for column in data.columns
        if column in REQUIRED_COLUMNS
        and column not in {TARGET_COLUMN, "date", "street", "city", "statezip", "country"}
    ]
    numeric = data[numeric_columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Numeric input features must contain only finite values.")

    sale_year = sale_date.dt.year
    sale_day_of_week = sale_date.dt.day_of_week
    features = numeric.copy()
    features[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="raise")
    features["sale_year"] = sale_year
    features["sale_month"] = sale_date.dt.month
    features["sale_day_of_week"] = sale_day_of_week
    features["sale_month_sin"] = np.sin(2 * np.pi * sale_date.dt.month / 12)
    features["sale_month_cos"] = np.cos(2 * np.pi * sale_date.dt.month / 12)
    features["sale_day_of_week_sin"] = np.sin(
        2 * np.pi * sale_day_of_week / 7
    )
    features["sale_day_of_week_cos"] = np.cos(
        2 * np.pi * sale_day_of_week / 7
    )

    features["house_age_at_sale"] = (sale_year - features["yr_built"]).clip(
        lower=0
    )
    valid_renovation = (
        (features["yr_renovated"] > 0)
        & (features["yr_renovated"] >= features["yr_built"])
        & (features["yr_renovated"] <= sale_year)
    )
    effective_renovation_year = features["yr_renovated"].where(
        valid_renovation, features["yr_built"]
    )
    features["was_renovated"] = valid_renovation.astype("int8")
    features["years_since_renovation"] = (
        sale_year - effective_renovation_year
    ).clip(lower=0)
    features["has_basement"] = (features["sqft_basement"] > 0).astype("int8")
    features["total_finished_sqft"] = (
        features["sqft_above"] + features["sqft_basement"]
    )

    features["sqft_per_bedroom"] = (
        features["sqft_living"]
        .div(features["bedrooms"].replace(0, np.nan))
        .fillna(0)
    )
    features["bathrooms_per_bedroom"] = (
        features["bathrooms"]
        .div(features["bedrooms"].replace(0, np.nan))
        .fillna(0)
    )
    features["basement_sqft_ratio"] = (
        features["sqft_basement"]
        .div(features["sqft_living"].replace(0, np.nan))
        .fillna(0)
    )
    features["lot_to_living_sqft_ratio"] = (
        features["sqft_lot"]
        .div(features["sqft_living"].replace(0, np.nan))
        .fillna(0)
    )

    interactions = {
        "sqft_living_x_bedrooms": ("sqft_living", "bedrooms"),
        "sqft_living_x_bathrooms": ("sqft_living", "bathrooms"),
        "bedrooms_x_bathrooms": ("bedrooms", "bathrooms"),
    }
    for name, (left, right) in interactions.items():
        features[name] = features[left] * features[right]

    polynomial = PolynomialFeatures(degree=2, include_bias=False)
    polynomial_values = polynomial.fit_transform(features[list(POLYNOMIAL_COLUMNS)])
    polynomial_names = polynomial.get_feature_names_out(POLYNOMIAL_COLUMNS)
    for name, values in zip(
        polynomial_names[len(POLYNOMIAL_COLUMNS) :],
        polynomial_values[:, len(POLYNOMIAL_COLUMNS) :].T,
    ):
        features[f"poly_{name.replace(' ', '_')}"] = values

    categorical = data[list(CATEGORICAL_COLUMNS)].fillna("__missing__").astype(str)
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder_fit_indices = _training_indices(len(data))
    one_hot.fit(categorical.iloc[encoder_fit_indices])
    one_hot_values = one_hot.transform(categorical)
    one_hot_features = pd.DataFrame(
        one_hot_values,
        columns=one_hot.get_feature_names_out(CATEGORICAL_COLUMNS),
        index=data.index,
    )
    street = data[["street"]].fillna("__missing__").astype(str)
    street_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    label_features = pd.DataFrame(
        street_encoder.fit(street.iloc[encoder_fit_indices]).transform(street),
        columns=[LABEL_COLUMN],
        index=data.index,
    )

    features = features.drop(columns=["sale_year"])
    result = pd.concat([features, one_hot_features, label_features], axis=1)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Feature engineering produced non-finite values.")
    return result


def _scale_and_select_features(
    features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_values = features[TARGET_COLUMN].to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError("The target column must contain only finite values.")
    train_indices = _training_indices(len(target_values))

    continuous_columns = [
        column
        for column in features.columns
        if column != TARGET_COLUMN
        and not column.startswith(("city_", "statezip_", "country_"))
        and column != LABEL_COLUMN
    ]

    continuous_values = features[continuous_columns].to_numpy(dtype=float)
    transformed_frames = []
    scalers = (
        ("standard", StandardScaler()),
        ("minmax", MinMaxScaler()),
        ("robust", RobustScaler()),
    )
    for prefix, scaler in scalers:
        scaler.fit(continuous_values[train_indices])
        transformed = scaler.transform(continuous_values)
        transformed_frames.append(
            pd.DataFrame(
                transformed,
                columns=[f"{prefix}__{column}" for column in continuous_columns],
                index=features.index,
            )
        )
    normalized = Normalizer(norm="l2").fit_transform(continuous_values)
    transformed_frames.append(
        pd.DataFrame(
            normalized,
            columns=[f"l2norm__{column}" for column in continuous_columns],
            index=features.index,
        )
    )

    candidate_columns = [
        column
        for column in features.columns
        if column != TARGET_COLUMN and column != LABEL_COLUMN
        and features[column].nunique(dropna=False) > 1
    ]
    candidate_values = features[candidate_columns].to_numpy(dtype=float)
    selection_scaler = StandardScaler()
    train_values = selection_scaler.fit_transform(candidate_values[train_indices])
    all_values = selection_scaler.transform(candidate_values)
    target_scaler = StandardScaler()
    train_target = target_scaler.fit_transform(
        target_values[train_indices].reshape(-1, 1)
    ).ravel()
    selected_count = min(SELECTION_SIZE, len(candidate_columns))

    filter_selector = SelectKBest(score_func=f_regression, k=selected_count)
    filter_selector.fit(train_values, train_target)

    wrapper_selector = RFE(
        estimator=Ridge(alpha=1.0),
        n_features_to_select=selected_count,
        step=0.2,
    )
    wrapper_selector.fit(train_values, train_target)

    embedded_selector = SelectFromModel(
        estimator=RandomForestRegressor(
            n_estimators=60,
            min_samples_leaf=3,
            max_features=0.7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        threshold="mean",
        max_features=selected_count,
    )
    embedded_selector.fit(train_values, train_target)

    l1_selector = SelectFromModel(
        estimator=Lasso(alpha=0.01, max_iter=20_000),
        threshold="mean",
        max_features=selected_count,
    )
    l1_selector.fit(train_values, train_target)

    l2_model = Ridge(alpha=10.0)
    l2_model.fit(train_values, train_target)
    l2_indices = np.argsort(np.abs(l2_model.coef_))[-selected_count:]
    l2_mask = np.zeros(len(candidate_columns), dtype=bool)
    l2_mask[l2_indices] = True

    selectors = {
        "filter": filter_selector.get_support(),
        "wrapper": wrapper_selector.get_support(),
        "embedded": embedded_selector.get_support(),
        "l1": l1_selector.get_support(),
        "l2": l2_mask,
    }
    report_rows = []
    selected_frames = []
    for method, mask in selectors.items():
        selected_indices = np.flatnonzero(mask)
        selected_names = [candidate_columns[index] for index in selected_indices]
        selected_frames.append(
            pd.DataFrame(
                all_values[:, selected_indices],
                columns=[f"selected_{method}__{name}" for name in selected_names],
                index=features.index,
            )
        )
        report_rows.append(
            {
                "method": method,
                "selected_feature_count": len(selected_names),
                "selected_features": "|".join(selected_names),
                "selection_training_rows": len(train_indices),
                "selection_training_fraction": 0.8,
            }
        )

    result = pd.concat(
        [features, *transformed_frames, *selected_frames],
        axis=1,
    )
    result = result[[TARGET_COLUMN] + [c for c in result.columns if c != TARGET_COLUMN]]
    report = pd.DataFrame(report_rows)
    return result, report


def apply_feature_creation(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    selection_report_path: Path = SELECTION_REPORT_PATH,
) -> pd.DataFrame:
    """Engineer, encode, scale, select, and save model-ready house features."""
    data = pd.read_csv(input_path)
    features = create_house_price_features(data)
    featured, selection_report = _scale_and_select_features(features)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selection_report_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output_path, index=False)
    selection_report.to_csv(selection_report_path, index=False)
    return featured


if __name__ == "__main__":
    result = apply_feature_creation()
    print(
        f"Saved {len(result)} rows and {len(result.columns)} columns "
        f"to {OUTPUT_PATH}"
    )
    print(f"Feature-selection results saved to {SELECTION_REPORT_PATH}")
