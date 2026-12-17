"""SHAP and LIME explanation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline


class ExplanationService:
    """Generate local explanations for a fitted pipeline."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.model = pipeline.named_steps["model"]
        self.preprocess = pipeline.named_steps["preprocess"]

    def explain_local(self, frame: pd.DataFrame) -> list[dict[str, float | str]]:
        """Return top absolute SHAP contributors for one or many rows."""
        transformed = self.preprocess.transform(frame)
        if hasattr(shap, "TreeExplainer") and hasattr(
            self.model, "feature_importances_"
        ):
            explainer = shap.TreeExplainer(self.model)
            values = explainer.shap_values(transformed)
            if isinstance(values, list):
                values = values[1]
        else:
            explainer = shap.Explainer(self.model, transformed)
            values = explainer(transformed).values
        row_values = np.asarray(values)
        if row_values.ndim == 2:
            row_values = row_values[0]
        feature_names = list(
            self.preprocess.named_steps["preprocess"].get_feature_names_out(
                frame.columns
            )
        )
        ranked = sorted(
            zip(feature_names, row_values, strict=False),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )
        return [
            {"feature": str(feature), "contribution": float(contribution)}
            for feature, contribution in ranked[:5]
        ]

    def lime_explanation(
        self,
        row: pd.Series,
        training_frame: pd.DataFrame,
        class_names: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Generate an independent LIME explanation."""
        transformed_training = self.preprocess.transform(training_frame)
        transformed_row = self.preprocess.transform(row.to_frame().T)
        explainer = LimeTabularExplainer(
            transformed_training,
            feature_names=list(
                self.preprocess.named_steps["preprocess"].get_feature_names_out(
                    training_frame.columns
                )
            ),
            class_names=class_names or ["No Purchase", "Purchase"],
            mode="classification",
            random_state=42,
        )

        def predict(values: np.ndarray) -> np.ndarray:
            if hasattr(self.model, "predict_proba"):
                probability = self.model.predict_proba(values)
                return probability
            return np.column_stack([1 - values[:, 0], values[:, 0]])

        explanation = explainer.explain_instance(
            np.asarray(transformed_row[0]),
            predict,
            num_features=5,
        )
        return explanation.as_list()
