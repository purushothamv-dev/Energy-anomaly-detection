"""Train unsupervised anomaly detectors using normal observations only."""
from pathlib import Path
import argparse
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from .data import load_data
from .features import build_features
from .config import TARGET, RANDOM_STATE, CONTAMINATION

def train(dataset: str, model_dir: str, report_dir: str) -> dict:
    frame = load_data(dataset)
    X = build_features(frame)
    y = frame[TARGET].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("is_anomaly must contain only 0 and 1.")
    # Keep a held-out test set. Fit anomaly detectors only on normal training rows.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    X_normal = X_train.loc[y_train == 0]
    if len(X_normal) < 50:
        raise ValueError("At least 50 normal training samples are required.")
    model = Pipeline([
        ("scale", StandardScaler()),
        ("detector", IsolationForest(
            n_estimators=300, contamination=CONTAMINATION,
            random_state=RANDOM_STATE, n_jobs=-1
        ))
    ])
    model.fit(X_normal)
    # IsolationForest: -1 means anomaly, +1 means normal.
    predictions = (model.predict(X_test) == -1).astype(int)
    scores = -model.decision_function(X_test)
    metrics = {
        "model": "IsolationForest",
        "train_rows": int(len(X_train)),
        "normal_rows_used_for_fit": int(len(X_normal)),
        "test_rows": int(len(X_test)),
        "anomaly_precision": float(classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )["1"]["precision"]),
        "anomaly_recall": float(classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )["1"]["recall"]),
        "anomaly_f1": float(classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )["1"]["f1-score"]),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist()
    }
    model_path = Path(model_dir)
    report_path = Path(report_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    report_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path / "isolation_forest.joblib")
    (report_path / "metrics.json").write_text(
        __import__("json").dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/energy_consumption.csv")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--report-dir", default="reports")
    args = parser.parse_args()
    print(__import__("json").dumps(train(args.data, args.model_dir, args.report_dir), indent=2))

if __name__ == "__main__":
    main()
