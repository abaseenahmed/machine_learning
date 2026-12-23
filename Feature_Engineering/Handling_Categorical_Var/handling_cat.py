"""Demonstrate common categorical-feature encoding techniques."""

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)


def create_demo_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load a built-in dataset and add meaningful categorical features."""
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()

    df["alcohol_level"] = pd.cut(
        df["alcohol"],
        bins=[0, 12, 13.5, 100],
        labels=["Low", "Medium", "High"],
    ).astype("object")

    df["wine_class"] = df["target"].map(
        {0: "Cultivar A", 1: "Cultivar B", 2: "Cultivar C"}
    )

    target = df.pop("wine_class")
    df = df.drop(columns=["target"])
    return df, target


def demonstrate_encoders(df: pd.DataFrame) -> None:
    """Show one-hot and ordinal encoding for the categorical column."""
    alcohol = df[["alcohol_level"]].copy()

    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    one_hot_values = one_hot.fit_transform(alcohol)
    one_hot_df = pd.DataFrame(
        one_hot_values,
        columns=one_hot.get_feature_names_out(["alcohol_level"]),
    )

    ordinal = OrdinalEncoder(
        categories=[["Low", "Medium", "High"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    alcohol["alcohol_level_ordinal"] = ordinal.fit_transform(alcohol)

    print("\nOne-hot encoded alcohol levels:")
    print(one_hot_df.head())
    print("\nOrdinal encoded alcohol levels:")
    print(alcohol.head())


def demonstrate_label_encoding(target: pd.Series) -> None:
    """Encode the class labels for a traditional classifier."""
    encoder = LabelEncoder()
    encoded_target = encoder.fit_transform(target)

    print("\nLabel encoding:")
    for label, code in zip(encoder.classes_, range(len(encoder.classes_))):
        print(f"{label}: {code}")


def train_pipeline(df: pd.DataFrame, target: pd.Series) -> None:
    """Train a model using numeric scaling and categorical one-hot encoding."""
    X_train, X_test, y_train, y_test = train_test_split(
        df,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )

    categorical_features = ["alcohol_level"]
    numeric_features = [
        column for column in df.columns if column not in categorical_features
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nModel evaluation:")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions))


def main() -> None:
    df, target = create_demo_data()

    print(f"Dataset shape: {df.shape}")
    print("Categorical column: alcohol_level")
    print(df["alcohol_level"].value_counts().sort_index())

    demonstrate_encoders(df)
    demonstrate_label_encoding(target)
    train_pipeline(df, target)


if __name__ == "__main__":
    main()