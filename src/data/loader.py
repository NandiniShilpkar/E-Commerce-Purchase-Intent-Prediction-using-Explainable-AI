"""Dataset loading and validation."""

from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger

LOGGER = get_logger(__name__)

EXPECTED_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
    "Converted",
]


class DataValidationError(ValueError):
    """Raised when the session dataset is missing or malformed."""


def load_sessions(path: str | Path) -> pd.DataFrame:
    """Load and validate ecommerce sessions."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"E-commerce dataset not found: {data_path}")
    try:
        frame = pd.read_csv(data_path)
    except Exception as exc:
        raise DataValidationError(f"Could not read dataset {data_path}: {exc}") from exc

    missing = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(f"Dataset missing required columns: {missing}")
    if frame.empty:
        raise DataValidationError("Dataset contains no rows")
    missing_values = frame[EXPECTED_COLUMNS].isna().sum()
    missing_values = missing_values[missing_values > 0]
    if not missing_values.empty:
        raise DataValidationError(
            f"Dataset contains missing values: {missing_values.to_dict()}"
        )
    if frame["Converted"].isna().any():
        raise DataValidationError("Target column Contains missing values")
    if not set(frame["Converted"].dropna().unique()).issubset({0, 1}):
        raise DataValidationError("Target Converted must contain only 0 and 1")
    if frame.duplicated().sum():
        LOGGER.warning("Dataset contains %d duplicate rows", frame.duplicated().sum())
    LOGGER.info("Loaded %d sessions from %s", len(frame), data_path)
    return frame
