"""Behavioural feature engineering."""

import pandas as pd


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a small set of interpretable session features."""
    result = frame.copy()
    result["TotalPages"] = (
        result["Administrative"] + result["Informational"] + result["ProductRelated"]
    )
    result["TimePerPage"] = (
        result["Administrative_Duration"]
        + result["Informational_Duration"]
        + result["ProductRelated_Duration"]
    ) / result["TotalPages"].clip(lower=1)
    result["ProductEngagementRatio"] = result["ProductRelated"] / result[
        "TotalPages"
    ].clip(lower=1)
    result["ReturningVisitor"] = (result["VisitorType"] == "Returning_Visitor").astype(
        int
    )
    return result
