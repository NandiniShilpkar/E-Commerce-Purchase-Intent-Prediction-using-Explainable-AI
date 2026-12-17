# API

## Health

`GET /health`

## Prediction

`POST /predict`

Example request:

```json
{
  "Administrative": 2,
  "Administrative_Duration": 120,
  "Informational": 1,
  "Informational_Duration": 80,
  "ProductRelated": 20,
  "ProductRelated_Duration": 1800,
  "BounceRates": 0.02,
  "ExitRates": 0.03,
  "PageValues": 25,
  "SpecialDay": 0,
  "Month": "Nov",
  "OperatingSystems": 2,
  "Browser": 2,
  "Region": 1,
  "TrafficType": 2,
  "VisitorType": "Returning_Visitor",
  "Weekend": false
}
```

The response contains `prediction`, `converted`, `conversion_probability`, `confidence`, `threshold`, and `top_contributing_features`.
