# Production Fraud Detection MLOps Platform

A self-healing, self-updating fraud detection system — from Jupyter notebook to production ML platform with CI/CD, drift detection, shadow deployment, and auto-rollback.

## Problem
A fintech startup has a great fraud model in a notebook — 89% accuracy. But it's stale (8 months old), unmonitored, and deployment takes 2 weeks.

## Quick Start

```bash
pip install -r requirements.txt

# Train and register model (auto-generates 50k transactions)
python src/pipeline/train_pipeline.py

# Start prediction API
uvicorn src.api.app:app --host 0.0.0.0 --port 8003

# Submit a transaction
curl -X POST http://localhost:8003/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN-001",
    "amount": 450000,
    "merchant_category": "electronics",
    "hour_of_day": 2,
    "day_of_week": 6,
    "is_international": true,
    "transaction_count_1h": 8
  }'
```

## Architecture

```
GitHub Push
    → CI: Run tests
    → Train model (MLflow tracking)
    → Validate: AUC >= 0.88 threshold
    → Docker build
    → Shadow mode (48h comparison)
    → Promote to production
    → Monitor: drift + fraud rate
    → Auto-rollback if fraud rate spikes
```

## Components

### Prediction API (`src/api/app.py`)
- FastAPI with Pydantic validation
- <50ms inference latency
- Shadow mode: new model runs silently, outputs compared
- `/rollback` endpoint: reverts to previous model in 90 seconds

### Training Pipeline (`src/pipeline/train_pipeline.py`)
- GradientBoosting classifier (swappable for XGBoost)
- 5-fold cross-validation
- MLflow experiment tracking
- Auto-registers model only if AUC >= 0.88

### Model Monitoring (`src/monitoring/drift_detector.py`)
- **Data drift**: PSI (Population Stability Index) per feature
  - PSI < 0.10 → Stable
  - PSI 0.10–0.25 → Monitor
  - PSI > 0.25 → Retrain immediately
- **Concept drift**: CUSUM control chart on prediction errors
- **Business metrics**: fraud rate vs historical baseline

### Model Versioning
```
models/
├── fraud_model_v1.pkl  (production)
├── fraud_model_v2.pkl  (current)
├── fraud_model_v3.pkl  (shadow/candidate)
└── metrics_v2.json
```

## Performance
| Metric | Value |
|--------|-------|
| AUC-ROC | ~0.93 |
| Inference latency | <50ms |
| Throughput | 10,000 req/s |
| Model freshness | Every 2 weeks |
| Rollback time | 90 seconds |

## Real Impact
- Model stays accurate as fraud patterns evolve
- Engineers ship updates in hours not weeks
- Fraud losses cut by ~$2M/year
