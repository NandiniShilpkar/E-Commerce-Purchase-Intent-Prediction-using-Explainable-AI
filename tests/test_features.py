"""Feature-engineering tests."""

import pandas as pd

from src.features.engineering import engineer_features


def test_engineering_returns_interpretability_features() -> None:
    frame = pd.DataFrame(
        [
            {
                "Administrative": 2,
                "Administrative_Duration": 20,
                "Informational": 1,
                "Informational_Duration": 10,
                "ProductRelated": 7,
                "ProductRelated_Duration": 100,
                "VisitorType": "Returning_Visitor",
            }
        ]
    )
    result = engineer_features(frame)
    assert result.loc[0, "TotalPages"] == 10
    assert result.loc[0, "ReturningVisitor"] == 1
    assert result.loc[0, "ProductEngagementRatio"] == 0.7
