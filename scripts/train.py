"""Train the full model comparison and write serving artifacts."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import load_settings
from src.data.loader import load_sessions
from src.models.training import ModelTrainer
from src.preprocessing.pipeline import build_preprocessing


def main() -> None:
    settings = load_settings()
    frame = load_sessions(settings.paths.data)
    engineered_numeric = settings.numeric_columns + [
        "TotalPages",
        "TimePerPage",
        "ProductEngagementRatio",
        "ReturningVisitor",
    ]
    preprocessing = build_preprocessing(
        engineered_numeric,
        settings.categorical_columns,
    )
    trainer = ModelTrainer(
        preprocessing,
        random_seed=settings.random_seed,
        cv_folds=settings.cv_folds,
    )
    trainer.train(
        frame,
        settings.target_name,
        settings.business.conversion_value,
        settings.business.intervention_cost,
        settings.paths.model_dir,
    )


if __name__ == "__main__":
    main()
