"""
Model monitoring: detects data drift, concept drift, and business metric degradation.
"""
import numpy as np
import pandas as pd
from scipy import stats
import logging
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


class DataDriftDetector:
    """
    Detects when input feature distributions shift — sign that model needs retraining.
    Uses Population Stability Index (PSI) and KS test.
    """
    PSI_THRESHOLDS = {"stable": 0.1, "monitor": 0.2, "retrain": 0.25}

    def __init__(self):
        self.reference_distributions = {}

    def fit_reference(self, df: pd.DataFrame, feature_cols: list):
        for col in feature_cols:
            if df[col].dtype in [np.float64, np.float32, float, int]:
                self.reference_distributions[col] = {
                    "type": "numeric",
                    "hist": np.histogram(df[col].dropna(), bins=20),
                    "mean": df[col].mean(),
                    "std": df[col].std(),
                    "percentiles": df[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict(),
                }
            else:
                vc = df[col].value_counts(normalize=True)
                self.reference_distributions[col] = {"type": "categorical", "distribution": vc.to_dict()}

    def psi(self, expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        min_val = min(expected.min(), actual.min())
        max_val = max(expected.max(), actual.max())
        edges = np.linspace(min_val, max_val, bins + 1)
        expected_pct = np.histogram(expected, bins=edges)[0] / len(expected)
        actual_pct = np.histogram(actual, bins=edges)[0] / len(actual)
        expected_pct = np.clip(expected_pct, 1e-4, None)
        actual_pct = np.clip(actual_pct, 1e-4, None)
        return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))

    def check_drift(self, current_df: pd.DataFrame) -> dict:
        results = {}
        for col, ref in self.reference_distributions.items():
            if col not in current_df.columns:
                continue
            if ref["type"] == "numeric":
                ref_data = np.random.normal(ref["mean"], ref["std"], 10000)
                cur_data = current_df[col].dropna().values
                psi_score = self.psi(ref_data, cur_data)
                ks_stat, ks_pval = stats.ks_2samp(ref_data, cur_data)
                status = ("STABLE" if psi_score < self.PSI_THRESHOLDS["stable"]
                          else "MONITOR" if psi_score < self.PSI_THRESHOLDS["retrain"]
                          else "RETRAIN NOW")
                results[col] = {
                    "psi": round(psi_score, 4),
                    "ks_statistic": round(ks_stat, 4),
                    "ks_p_value": round(ks_pval, 4),
                    "status": status,
                    "drift_detected": psi_score >= self.PSI_THRESHOLDS["monitor"],
                }
        return results


class ConceptDriftDetector:
    """
    CUSUM (Cumulative Sum) control chart for detecting concept drift in prediction errors.
    """
    def __init__(self, threshold: float = 5.0, drift_threshold: float = 0.05):
        self.threshold = threshold
        self.drift_threshold = drift_threshold
        self.cusum_pos = 0
        self.cusum_neg = 0
        self.reference_error_rate = None
        self.error_history = []

    def set_reference(self, reference_errors: list[float]):
        self.reference_error_rate = np.mean(reference_errors)

    def update(self, prediction_error: float) -> bool:
        self.error_history.append(prediction_error)
        if self.reference_error_rate is None:
            return False
        deviation = prediction_error - self.reference_error_rate
        self.cusum_pos = max(0, self.cusum_pos + deviation - self.drift_threshold)
        self.cusum_neg = max(0, self.cusum_neg - deviation - self.drift_threshold)
        return self.cusum_pos > self.threshold or self.cusum_neg > self.threshold

    def is_drifting(self) -> bool:
        return self.cusum_pos > self.threshold or self.cusum_neg > self.threshold

    def reset(self):
        self.cusum_pos = 0
        self.cusum_neg = 0


class ModelMonitor:
    def __init__(self, alert_fraud_rate_threshold: float = 0.08):
        self.data_drift = DataDriftDetector()
        self.concept_drift = ConceptDriftDetector()
        self.alert_fraud_rate_threshold = alert_fraud_rate_threshold
        self.prediction_history = []

    def record_prediction(self, features: dict, prediction: float,
                          actual_label: Optional[int] = None):
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "prediction": prediction,
            "actual": actual_label,
            **features,
        }
        self.prediction_history.append(entry)

    def generate_report(self) -> dict:
        if not self.prediction_history:
            return {"status": "no data"}

        df = pd.DataFrame(self.prediction_history)
        recent_fraud_rate = (df["prediction"] >= 0.5).mean()
        labeled = df[df["actual"].notna()] if "actual" in df.columns else pd.DataFrame()
        actual_fraud_rate = labeled["actual"].mean() if len(labeled) > 0 else None

        return {
            "total_predictions": len(df),
            "predicted_fraud_rate": round(float(recent_fraud_rate), 4),
            "actual_fraud_rate": round(float(actual_fraud_rate), 4) if actual_fraud_rate else "unlabeled",
            "alert_triggered": recent_fraud_rate > self.alert_fraud_rate_threshold,
            "data_drift_status": "run check_drift() for details",
            "concept_drift_detected": self.concept_drift.is_drifting(),
            "report_time": datetime.utcnow().isoformat(),
        }
