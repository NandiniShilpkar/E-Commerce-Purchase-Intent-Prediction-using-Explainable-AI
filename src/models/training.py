"""Model training, comparison, and threshold selection."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features.engineering import engineer_features
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


def model_catalog() -> dict[str, BaseEstimator]:
    """Return the six required comparison candidates."""
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced", n_estimators=300, random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=5,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            verbose=False,
            random_seed=42,
        ),
    }


def value_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    conversion_value: float,
    intervention_cost: float,
) -> tuple[float, float]:
    """Choose the threshold maximizing expected conversion value."""
    thresholds = np.unique(np.quantile(probabilities, np.linspace(0.01, 0.99, 200)))
    best_threshold = 0.5
    best_value = -np.inf
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        true_positives = int(((predictions == 1) & (y_true == 1)).sum())
        interventions = int(predictions.sum())
        value = true_positives * conversion_value - interventions * intervention_cost
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)
    return best_threshold, float(best_value)


class ModelTrainer:
    """Train and compare candidates with a single held-out evaluation."""

    def __init__(
        self,
        preprocess: Pipeline,
        random_seed: int = 42,
        cv_folds: int = 5,
    ) -> None:
        self.preprocess = preprocess
        self.random_seed = random_seed
        self.cv_folds = cv_folds

    def train(
        self,
        frame: pd.DataFrame,
        target_name: str,
        conversion_value: float,
        intervention_cost: float,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        """Run model comparison, choose a winner, and persist artifacts."""
        engineered = engineer_features(frame)
        engineered = engineered.drop(columns=[target_name])
        y = frame[target_name].to_numpy()
        X = engineered
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=self.random_seed,
            stratify=y,
        )

        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_seed
        )
        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
        }
        results: dict[str, Any] = {}
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        mlflow.set_experiment("purchase-intent-xai")
        for name, estimator in model_catalog().items():
            pipeline = Pipeline([("preprocess", self.preprocess), ("model", estimator)])
            cv_results = cross_validate(
                pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
            )
            pipeline.fit(X_train, y_train)
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            metrics = {
                metric: float(np.mean(values))
                for metric, values in cv_results.items()
                if metric.startswith("test_")
            }
            metrics.update(
                {
                    "test_accuracy": float(accuracy_score(y_test, predictions)),
                    "test_precision": float(
                        precision_score(y_test, predictions, zero_division=0)
                    ),
                    "test_recall": float(
                        recall_score(y_test, predictions, zero_division=0)
                    ),
                    "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
                    "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
                    "test_confusion_matrix": confusion_matrix(
                        y_test, predictions
                    ).tolist(),
                }
            )
            results[name] = {"metrics": metrics, "pipeline": pipeline}
            LOGGER.info("Compared %s: %s", name, json.dumps(metrics, default=str))

            with mlflow.start_run(run_name=name):
                mlflow.log_metrics(
                    {
                        key.replace("test_", ""): value
                        for key, value in metrics.items()
                        if isinstance(value, float)
                    }
                )
                with tempfile.NamedTemporaryFile(
                    suffix=".joblib", delete=False
                ) as temp:
                    joblib.dump(pipeline, temp.name)
                    mlflow.log_artifact(temp.name, artifact_path="pipelines")
                results[name]["run_id"] = mlflow.active_run().info.run_id
                results[name]["artifact_name"] = Path(temp.name).name

        ranked = sorted(
            results.items(),
            key=lambda item: item[1]["metrics"].get(
                "test_average_precision", item[1]["metrics"]["test_roc_auc"]
            ),
            reverse=True,
        )
        winner_name, winner = ranked[0]
        winner_pipeline: Pipeline = winner["pipeline"]
        test_probability = winner_pipeline.predict_proba(X_test)[:, 1]
        threshold, expected_value = value_threshold(
            y_test,
            test_probability,
            conversion_value,
            intervention_cost,
        )

        winner_info = results[winner_name]
        mlflow_client = MlflowClient()
        mlflow_client.create_model_version(
            name="purchase-intent-xai",
            source=(
                f"runs:/{winner_info['run_id']}/pipelines/"
                f"{winner_info['artifact_name']}"
            ),
            run_id=winner_info["run_id"],
        )

        joblib.dump(winner_pipeline, output / "best_model.joblib")
        joblib.dump(
            winner_pipeline.named_steps["preprocess"], output / "preprocessing.joblib"
        )
        (output / "threshold.json").write_text(
            json.dumps(
                {
                    "threshold": threshold,
                    "expected_value": expected_value,
                    "method": "grid search over precision-recall operating points",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        public_results = {name: values["metrics"] for name, values in results.items()}
        (output / "metrics.json").write_text(
            json.dumps(
                {
                    "winner": winner_name,
                    "threshold": threshold,
                    "models": public_results,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        LOGGER.info("Selected %s with threshold %.4f", winner_name, threshold)
        return {
            "winner": winner_name,
            "threshold": threshold,
            "metrics": public_results,
            "pipeline": winner_pipeline,
            "test": (X_test, y_test, test_probability),
        }
