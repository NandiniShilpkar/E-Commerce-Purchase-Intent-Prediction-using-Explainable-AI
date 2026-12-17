"""Typed settings and YAML loading."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class Paths(BaseModel):
    data: str
    model_dir: str
    model: str
    pipeline: str
    metrics: str
    threshold: str
    model_card: str


class FeatureEngineering(BaseModel):
    include_page_values: bool = True


class Business(BaseModel):
    conversion_value: float = 100.0
    intervention_cost: float = 5.0


class Settings(BaseModel):
    paths: Paths
    random_seed: int = Field(default=42, ge=0)
    test_size: float = Field(default=0.2, gt=0, lt=1)
    cv_folds: int = Field(default=5, ge=2)
    target_name: str
    decision_threshold: float = Field(default=0.5, ge=0, le=1)
    categorical_columns: list[str]
    numeric_columns: list[str]
    feature_engineering: FeatureEngineering
    business: Business


def load_settings(path: str | Path = "config/config.yaml") -> Settings:
    """Load and validate project settings."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        payload: dict[str, Any] = yaml.safe_load(handle)
    return Settings.model_validate(payload)
