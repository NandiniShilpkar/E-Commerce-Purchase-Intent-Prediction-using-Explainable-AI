# Model Card: E-Commerce Purchase Intent

## Intended use
This model estimates purchase probability for an individual, anonymised browsing session. It may support prioritising conversion interventions.

## Not intended use
Do not use it for eligibility, credit, employment, housing, profiling individuals, or linking predictions to personally identifying data.

## Data
The supplied dataset contains 12,000 sessions and 17 behavioural/context features. The positive class is about 15.7%.

## Decision policy
The default 0.5 threshold is not used. The operating threshold is selected by expected-value grid search using the configured conversion value and intervention cost.

## Metrics
PR-AUC and recall are primary minority-class metrics. Accuracy is reported for completeness only.

Observed held-out result: CatBoost was selected by PR-AUC, with test PR-AUC (average precision) 0.846 and test recall 0.753 at 0.5. The value-based threshold was 0.0208 in the supplied configuration.

## Leakage and limitations
`PageValues` is strongly predictive and may summarize checkout-adjacent or post-engagement value. It must be confirmed available at the intended scoring time. Use a PageValues ablation before early-session deployment. Cross-validation and final test evaluation use the supplied session-level data, so deployment performance may differ under temporal or population drift.

## Preprocessing
Numeric features use RobustScaler; int-coded IDs and textual categories use one-hot encoding with unknown-category handling; no resampling is applied outside the pipeline.
