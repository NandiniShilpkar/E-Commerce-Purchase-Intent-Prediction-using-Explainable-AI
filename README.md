# E-Commerce Purchase-Intent Prediction with Explainable AI

An end-to-end CRISP-DM project that predicts whether an ecommerce session converts and explains the decision with SHAP and LIME.

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py
python scripts/serve_api.py
streamlit run dashboard/app.py --server.port 8501
```

Open:

- Streamlit: http://localhost:8501
- API: http://localhost:8000
- API documentation: http://localhost:8000/docs
- MLflow UI: `mlflow ui --port 5000`

## Docker

```bash
docker compose up --build
```

In GitHub Codespaces, open the **Ports** panel after Compose starts. Forward port
`8501` and open the forwarded `https://` Streamlit URL. Port `8000` is the API.

The API uses port 8000 and Streamlit uses port 8501.

## Project layout

- `dataset/`: supplied CSV and data dictionary
- `src/data/`: validated CSV loader
- `src/features/`: behavioural feature engineering
- `src/preprocessing/`: reusable ColumnTransformer
- `src/models/`: six-model trainer and threshold selection
- `src/explain/`: SHAP and LIME wrappers
- `src/api/`: FastAPI schemas and lifespan loading
- `dashboard/`: Streamlit app
- `models/`: trained model, preprocessing, metrics, threshold
- `mlruns/`: local MLflow experiment runs

## Tests and quality

```bash
pytest -q
ruff check .
black --check .
```

## Responsible use

Predictions describe session behaviour, not a person's character or intent. Keep identifiers out of the payload, confirm `PageValues` availability at prediction time, and document the intervention cost and conversion value used for threshold selection.

See [model card](docs/model_card.md), [architecture](docs/architecture.md), and [AWS deployment](docs/aws_deployment.md).

## PRD implementation status

| Area | Status |
|---|---|
| Data loader, configuration, preprocessing | Complete |
| Six-model comparison and value threshold | Complete |
| FastAPI health, prediction, and SHAP contributors | Complete |
| Streamlit overview, scoring, cohorts, comparison, XAI, performance | Complete |
| Docker Compose and CI workflow | Complete |
| MLflow local experiment logging | Complete |
| AWS deployment configuration | Documented; live cloud deployment not performed |
| LIME local explanation | Implemented in `ExplanationService`; ready for notebook/API use |
| PageValues deployment ablation | Documented as a limitation; stretch analysis pending |