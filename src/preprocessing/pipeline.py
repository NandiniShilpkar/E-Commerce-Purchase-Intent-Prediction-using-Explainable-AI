"""Reusable preprocessing pipeline."""

from typing import Iterable

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def build_preprocessing(
    numeric_columns: Iterable[str],
    categorical_columns: Iterable[str],
) -> Pipeline:
    """Build separate numeric/categorical transformations."""
    numeric_columns = list(numeric_columns)
    categorical_columns = list(categorical_columns)
    numeric = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", transformer)])
