from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "transactions_test.csv"
MODEL_DIR = BASE_DIR / "model"
PIPELINE_PATH = MODEL_DIR / "payshield_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.joblib"

RAW_INPUT_FIELDS = [
    "transaction_time",
    "transaction_amount",
    "merchant_risk_score",
    "ip_risk_score",
    "is_international",
    "txn_count_1h",
    "failed_txn_count_24h",
    "geo_distance_from_last_txn",
    "amount_deviation_from_user_mean",
]

MODEL_FEATURES = [
    "txn_hour",
    "transaction_amount",
    "merchant_risk_score",
    "ip_risk_score",
    "is_international",
    "txn_count_1h",
    "failed_txn_count_24h",
    "geo_distance_from_last_txn",
    "amount_deviation_from_user_mean",
]

BINARY_FEATURE_NAMES = [
    "is_international",
    "txn_1h_high",
    "failed_24h_1plus",
    "failed_24h_2plus",
    "failed_24h_3plus",
    "merchant_risk_high",
    "ip_risk_high",
    "geo_dist_high",
    "amount_low_probe",
    "amount_high",
    "dev_high",
    "odd_hour",
]

TARGET_COL = "is_fraud"


class FraudFeatureBinarizer(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "FraudFeatureBinarizer":
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=MODEL_FEATURES)
        self.thresholds_ = {
            "mrisk_p75": float(df["merchant_risk_score"].quantile(0.75)),
            "ip_p75": float(df["ip_risk_score"].quantile(0.75)),
            "geo_p90": float(df["geo_distance_from_last_txn"].quantile(0.90)),
            "amt_p20": float(df["transaction_amount"].quantile(0.20)),
            "amt_p90": float(df["transaction_amount"].quantile(0.90)),
            "dev_p90": float(df["amount_deviation_from_user_mean"].quantile(0.90)),
        }
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=MODEL_FEATURES)
        t = self.thresholds_
        out = pd.DataFrame(index=df.index)
        out["is_international"] = (df["is_international"] > 0).astype(int)
        out["txn_1h_high"] = (df["txn_count_1h"] >= 4).astype(int)
        out["failed_24h_1plus"] = (df["failed_txn_count_24h"] >= 1).astype(int)
        out["failed_24h_2plus"] = (df["failed_txn_count_24h"] >= 2).astype(int)
        out["failed_24h_3plus"] = (df["failed_txn_count_24h"] >= 3).astype(int)
        out["merchant_risk_high"] = (df["merchant_risk_score"] >= t["mrisk_p75"]).astype(int)
        out["ip_risk_high"] = (df["ip_risk_score"] >= t["ip_p75"]).astype(int)
        out["geo_dist_high"] = (df["geo_distance_from_last_txn"] >= t["geo_p90"]).astype(int)
        out["amount_low_probe"] = (df["transaction_amount"] <= t["amt_p20"]).astype(int)
        out["amount_high"] = (df["transaction_amount"] >= t["amt_p90"]).astype(int)
        out["dev_high"] = (df["amount_deviation_from_user_mean"] >= t["dev_p90"]).astype(int)
        out["odd_hour"] = df["txn_hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
        return out[BINARY_FEATURE_NAMES].to_numpy(dtype=np.int64)


def load_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    df = pd.read_csv(data_path)
    df = df.drop_duplicates().copy()
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' missing from dataset.")
    missing = [col for col in RAW_INPUT_FIELDS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    df = df.dropna(subset=RAW_INPUT_FIELDS + [TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    parsed_time = pd.to_datetime(df["transaction_time"], errors="coerce")
    if parsed_time.isna().any():
        raise ValueError("Invalid transaction_time value. Use format YYYY-MM-DD HH:MM:SS.")
    features = pd.DataFrame(index=df.index)
    features["txn_hour"] = parsed_time.dt.hour.astype(int)
    for col in MODEL_FEATURES[1:]:
        features[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    return features[MODEL_FEATURES]


def build_pipeline(alpha: float = 1.0) -> Pipeline:
    return Pipeline(
        steps=[
            ("binarizer", FraudFeatureBinarizer()),
            ("classifier", BernoulliNB(alpha=alpha, binarize=None)),
        ]
    )


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
        "predicted_fraud_count": int(np.sum(y_pred == 1)),
    }


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return _compute_metrics(y_test, y_pred, y_prob)


def train_and_evaluate(data_path: Path = DATA_PATH) -> tuple[Pipeline, dict[str, Any]]:
    df = load_data(data_path)
    X = prepare_features(df)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(alpha=1.0)
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)

    baseline = BernoulliNB(alpha=1.0, binarize=0.0)
    baseline.fit(X_train, y_train)
    baseline_metrics = _compute_metrics(
        y_test, baseline.predict(X_test), baseline.predict_proba(X_test)[:, 1]
    )

    total_txns = int(len(df))
    fraud_txns = int((y == 1).sum())
    genuine_txns = int((y == 0).sum())

    metadata = {
        "algorithm": "Bernoulli Naive Bayes (BernoulliNB)",
        "hyperparameters": {"alpha": 1.0, "binarize": "None (custom FraudFeatureBinarizer)"},
        "input_fields": RAW_INPUT_FIELDS,
        "model_features": MODEL_FEATURES,
        "binary_features": BINARY_FEATURE_NAMES,
        "thresholds": pipeline.named_steps["binarizer"].thresholds_,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_fraud_count": int((y_test == 1).sum()),
        "test_genuine_count": int((y_test == 0).sum()),
        "dataset_summary": {
            "total": total_txns,
            "genuine": genuine_txns,
            "fraud": fraud_txns,
            "fraud_pct": float((fraud_txns / total_txns) * 100),
            "date_min": str(pd.to_datetime(df["transaction_time"]).min().date()),
            "date_max": str(pd.to_datetime(df["transaction_time"]).max().date()),
        },
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "excluded_columns": [
            "transaction_id",
            "customer_id",
            "merchant_id",
            "is_fraud (target)",
            "post_auth_risk_score (post-authorization leakage)",
        ],
    }
    return pipeline, metadata


def save_artifacts(pipeline: Pipeline, metadata: dict[str, Any]) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH)
    joblib.dump(metadata, METADATA_PATH)


def load_artifacts() -> tuple[Pipeline, dict[str, Any]]:
    if not PIPELINE_PATH.exists() or not METADATA_PATH.exists():
        pipeline, metadata = train_and_evaluate()
        save_artifacts(pipeline, metadata)
        return pipeline, metadata
    pipeline = joblib.load(PIPELINE_PATH)
    metadata = joblib.load(METADATA_PATH)
    return pipeline, metadata


def _validate_input(user_input: dict[str, Any]) -> dict[str, Any]:
    missing = [k for k in RAW_INPUT_FIELDS if k not in user_input or user_input[k] is None or user_input[k] == ""]
    if missing:
        raise ValueError(f"Please fill in all required fields: {', '.join(missing)}.")

    cleaned: dict[str, Any] = {}
    parsed_time = pd.to_datetime(user_input["transaction_time"], errors="coerce")
    if pd.isna(parsed_time):
        raise ValueError("Transaction Time is invalid. Use format YYYY-MM-DD HH:MM:SS.")
    cleaned["transaction_time"] = str(parsed_time)

    float_fields = [
        ("transaction_amount", "Transaction Amount", 0.0, None),
        ("merchant_risk_score", "Merchant Risk Score", 0.0, 1.0),
        ("ip_risk_score", "IP Risk Score", 0.0, 1.0),
        ("geo_distance_from_last_txn", "Geographical Distance", 0.0, None),
        ("amount_deviation_from_user_mean", "Amount Deviation from User Mean", None, None),
    ]
    for key, label, lo, hi in float_fields:
        try:
            val = float(user_input[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a valid number.") from exc
        if not np.isfinite(val):
            raise ValueError(f"{label} must be a finite number.")
        if lo is not None and val < lo:
            raise ValueError(f"{label} must be at least {lo}.")
        if hi is not None and val > hi:
            raise ValueError(f"{label} must be at most {hi}.")
        cleaned[key] = val

    int_fields = [
        ("is_international", "International Transaction", 0, 1),
        ("txn_count_1h", "Transactions in Last 1 Hour", 0, None),
        ("failed_txn_count_24h", "Failed Transactions in Last 24 Hours", 0, None),
    ]
    for key, label, lo, hi in int_fields:
        try:
            val = int(user_input[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a whole number.") from exc
        if lo is not None and val < lo:
            raise ValueError(f"{label} must be at least {lo}.")
        if hi is not None and val > hi:
            raise ValueError(f"{label} must be at most {hi}.")
        cleaned[key] = val

    return cleaned


def _explain_indicators(features_row: pd.Series, thresholds: dict[str, float]) -> list[str]:
    reasons: list[str] = []
    if features_row["is_international"] > 0:
        reasons.append("International transaction (elevated cross-border fraud risk).")
    failed = int(features_row["failed_txn_count_24h"])
    if failed >= 3:
        reasons.append(f"{failed} failed transactions in the last 24 hours (very high retry activity).")
    elif failed >= 2:
        reasons.append(f"{failed} failed transactions in the last 24 hours (elevated retry activity).")
    elif failed == 1:
        reasons.append("1 failed transaction in the last 24 hours.")
    txn_1h = int(features_row["txn_count_1h"])
    if txn_1h >= 4:
        reasons.append(f"High short-term velocity: {txn_1h} transactions in the last 1 hour (threshold ≥ 4).")
    if features_row["merchant_risk_score"] >= thresholds["mrisk_p75"]:
        reasons.append(
            f"Elevated merchant risk score ({features_row['merchant_risk_score']:.2f} ≥ {thresholds['mrisk_p75']:.2f})."
        )
    if features_row["ip_risk_score"] >= thresholds["ip_p75"]:
        reasons.append(
            f"Elevated IP risk score ({features_row['ip_risk_score']:.2f} ≥ {thresholds['ip_p75']:.2f})."
        )
    if features_row["geo_distance_from_last_txn"] >= thresholds["geo_p90"]:
        reasons.append(
            f"Large geographical jump ({features_row['geo_distance_from_last_txn']:.1f} km ≥ {thresholds['geo_p90']:.1f} km)."
        )
    if features_row["transaction_amount"] <= thresholds["amt_p20"]:
        reasons.append(
            f"Low transaction amount ({features_row['transaction_amount']:.2f} ≤ {thresholds['amt_p20']:.2f}), consistent with card-testing probes."
        )
    elif features_row["transaction_amount"] >= thresholds["amt_p90"]:
        reasons.append(
            f"High transaction amount ({features_row['transaction_amount']:.2f} ≥ {thresholds['amt_p90']:.2f})."
        )
    if features_row["amount_deviation_from_user_mean"] >= thresholds["dev_p90"]:
        reasons.append(
            f"Large deviation from user average spend ({features_row['amount_deviation_from_user_mean']:.2f} ≥ {thresholds['dev_p90']:.2f})."
        )
    if int(features_row["txn_hour"]) in [0, 1, 2, 3, 4, 5]:
        reasons.append(f"Late-night / early-morning transaction hour ({int(features_row['txn_hour']):02d}:00).")
    return reasons


def predict_transaction(
    user_input: dict[str, Any],
    pipeline: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if pipeline is None or metadata is None:
        pipeline, metadata = load_artifacts()

    cleaned = _validate_input(user_input)
    features_df = prepare_features(pd.DataFrame([cleaned]))
    prediction = int(pipeline.predict(features_df)[0])
    fraud_probability = float(pipeline.predict_proba(features_df)[0, 1])

    if fraud_probability >= 0.50:
        risk_level = "Critical"
    elif fraud_probability >= 0.25:
        risk_level = "High"
    elif fraud_probability >= 0.05:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    indicators = _explain_indicators(features_df.iloc[0], metadata["thresholds"])

    return {
        "prediction": prediction,
        "label": "FRAUD DETECTED" if prediction == 1 else "GENUINE TRANSACTION",
        "fraud_probability": fraud_probability,
        "risk_level": risk_level,
        "risk_indicators": indicators,
        "cleaned_input": cleaned,
    }


def main() -> None:
    pipeline, metadata = train_and_evaluate()
    save_artifacts(pipeline, metadata)
    m = metadata["metrics"]
    b = metadata["baseline_metrics"]
    ds = metadata["dataset_summary"]
    print(f"Dataset: {ds['total']:,} transactions ({ds['genuine']:,} genuine, {ds['fraud']:,} fraud | {ds['fraud_pct']:.2f}%)")
    print(f"Split: {metadata['train_size']:,} train / {metadata['test_size']:,} test (stratified)")
    print(f"Model: {metadata['algorithm']}")
    print(f"Hold-out Test Metrics (Clean Pipeline + BernoulliNB):")
    print(f"  Accuracy          : {m['accuracy'] * 100:.2f}%")
    print(f"  Precision (Fraud) : {m['precision'] * 100:.2f}%")
    print(f"  Recall (Fraud)    : {m['recall'] * 100:.2f}%")
    print(f"  F1 Score (Fraud)  : {m['f1'] * 100:.2f}%")
    print(f"  ROC-AUC           : {m['roc_auc']:.4f}")
    print(f"  Confusion Matrix  : {m['confusion_matrix']}")
    print(f"Baseline (Raw 9 features, binarize=0.0): Prec={b['precision']*100:.2f}% Rec={b['recall']*100:.2f}% AUC={b['roc_auc']:.4f}")
    print(f"Saved artifacts to: {MODEL_DIR}")


if __name__ == "__main__":
    from model import main as _run_main

    _run_main()
