# Architecture

```mermaid
flowchart LR
    A[CSV dataset] --> B[Schema and data loader]
    B --> C[Feature engineering]
    C --> D[ColumnTransformer preprocessing]
    D --> E[Six-model comparison]
    E --> F[MLflow experiments]
    E --> G[Joblib model artifact]
    G --> H[FastAPI /predict]
    G --> I[Streamlit dashboard]
    H --> J[SHAP and LIME explanations]
    I --> J
    H --> K[Docker Compose]
    I --> K
```
