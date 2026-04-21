"""
MLflow-tracked training pipeline. Auto-trains, validates, and registers model if threshold met.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import logging
import os
import json
from datetime import datetime

logger = logging.getLogger(__name__)

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW = True
except ImportError:
    MLFLOW = False
    logger.warning("MLflow not installed — logging to local files")

AUC_THRESHOLD = 0.88
MODEL_DIR = "models"


def generate_fraud_data(n: int = 50000) -> pd.DataFrame:
    np.random.seed(42)
    records = []
    for _ in range(n):
        is_fraud = np.random.random() < 0.03
        if is_fraud:
            amount = np.random.lognormal(11, 1.5)
            hour = np.random.choice([1, 2, 3, 23, 0], p=[0.25, 0.25, 0.2, 0.15, 0.15])
            is_international = np.random.random() < 0.7
            tx_count_1h = np.random.randint(5, 20)
            amount_z = np.random.uniform(2.5, 6.0)
        else:
            amount = np.random.lognormal(9.5, 0.8)
            hour = int(np.random.normal(13, 4) % 24)
            is_international = np.random.random() < 0.1
            tx_count_1h = np.random.randint(1, 4)
            amount_z = np.random.normal(0, 1)

        records.append({
            "amount": round(amount, 2),
            "hour_of_day": max(0, min(23, hour)),
            "day_of_week": np.random.randint(0, 7),
            "is_international": int(is_international),
            "distance_from_home_km": np.random.exponential(50) if is_fraud else np.random.exponential(10),
            "user_account_age_days": np.random.randint(1, 3650),
            "transaction_count_1h": tx_count_1h,
            "amount_z_score": amount_z,
            "is_fraud": int(is_fraud),
        })

    df = pd.DataFrame(records)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    return df


FEATURE_COLS = [
    "amount", "hour_of_day", "day_of_week", "is_international",
    "distance_from_home_km", "user_account_age_days",
    "transaction_count_1h", "amount_z_score",
]


def train_and_register(version: str = "v2", auc_threshold: float = AUC_THRESHOLD) -> dict:
    data_path = "data/transactions.csv"
    if not os.path.exists(data_path):
        logger.info("Generating fraud training data...")
        df = generate_fraud_data(50000)
    else:
        df = pd.read_csv(data_path)

    logger.info(f"Training on {len(df):,} transactions | Fraud rate: {df['is_fraud'].mean():.2%}")

    X = df[FEATURE_COLS]
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=42,
        )),
    ])

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
    logger.info(f"CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X_train, y_train)
    test_proba = model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_proba)
    logger.info(f"Test AUC: {test_auc:.4f}")

    metrics = {
        "cv_auc_mean": round(cv_scores.mean(), 4),
        "cv_auc_std": round(cv_scores.std(), 4),
        "test_auc": round(test_auc, 4),
        "fraud_rate_train": round(y_train.mean(), 4),
        "version": version,
        "trained_at": datetime.utcnow().isoformat(),
        "n_samples": len(df),
    }

    if MLFLOW:
        with mlflow.start_run(run_name=f"fraud_model_{version}"):
            mlflow.log_params({"version": version, "n_estimators": 200, "max_depth": 5})
            mlflow.log_metrics({"test_auc": test_auc, "cv_auc_mean": cv_scores.mean()})
            if test_auc >= auc_threshold:
                mlflow.sklearn.log_model(model, "fraud_model", registered_model_name="FraudDetector")
                logger.info(f"Model registered in MLflow (AUC={test_auc:.4f} >= {auc_threshold})")

    if test_auc >= auc_threshold:
        os.makedirs(MODEL_DIR, exist_ok=True)
        model_path = f"{MODEL_DIR}/fraud_model_{version}.pkl"
        joblib.dump(model, model_path)
        with open(f"{MODEL_DIR}/metrics_{version}.json", "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Model saved: {model_path}")
    else:
        logger.warning(f"Model NOT saved — AUC {test_auc:.4f} < threshold {auc_threshold}")

    return metrics


if __name__ == "__main__":
    metrics = train_and_register()
    print("\n=== TRAINING COMPLETE ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
