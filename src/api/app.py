"""FastAPI scoring service."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import PredictionResponse, SessionRequest
from src.config.settings import load_settings
from src.explain.xai import ExplanationService
from src.features.engineering import engineer_features
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load artifacts once during application startup."""
    settings = load_settings()
    model_path = Path(settings.paths.model)
    threshold_path = Path(settings.paths.threshold)
    if not model_path.exists():
        raise RuntimeError(
            f"Model artifact missing at {model_path}. Run `python scripts/train.py`."
        )
    application.state.settings = settings
    application.state.model = joblib.load(model_path)
    application.state.threshold = float(
        __import__("json").loads(threshold_path.read_text(encoding="utf-8"))[
            "threshold"
        ]
    )
    application.state.explainer = ExplanationService(application.state.model)
    LOGGER.info("Model and explanation service loaded")
    yield


app = FastAPI(
    title="E-Commerce Purchase Intent API",
    description="Scores session purchase intent with SHAP-based contributors.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Report service readiness."""
    return {"status": "ok", "model": "loaded"}


@app.post("/predict", response_model=PredictionResponse)
def predict(session: SessionRequest) -> PredictionResponse:
    """Score one session and return an explained decision."""
    try:
        raw = session.model_dump()
        frame = engineer_features(pd.DataFrame([raw]))
        probability = float(app.state.model.predict_proba(frame)[:, 1][0])
        threshold = float(app.state.threshold)
        converted = int(probability >= threshold)
        if probability >= 0.75 or probability <= 0.25:
            confidence = "High"
        elif probability >= 0.60 or probability <= 0.40:
            confidence = "Medium"
        else:
            confidence = "Low"
        contributors = app.state.explainer.explain_local(frame)
        return PredictionResponse(
            prediction="Purchase" if converted else "No Purchase",
            converted=converted,
            conversion_probability=round(probability, 6),
            confidence=confidence,
            threshold=threshold,
            top_contributing_features=contributors,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid session field: {exc}"
        ) from exc
    except Exception as exc:
        LOGGER.exception("Prediction failed")
        raise HTTPException(
            status_code=500, detail="Prediction could not be completed"
        ) from exc
