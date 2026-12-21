"""Evaluate detection output against labels for the supplied labelled sample."""
from pathlib import Path
import argparse
import json
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def evaluate(labels_path: str, predictions_path: str, output_path: str) -> dict:
    labels = pd.read_csv(labels_path)
    predictions = pd.read_csv(predictions_path)
    if len(labels) != len(predictions):
        raise ValueError("Label and prediction row counts do not match.")
    if "is_anomaly" not in labels or "predicted_anomaly" not in predictions:
        raise ValueError("Required evaluation columns are missing.")
    y = labels["is_anomaly"].astype(int)
    pred = predictions["predicted_anomaly"].astype(int)
    scores = predictions["anomaly_score"].astype(float)
    report = classification_report(y, pred, output_dict=True, zero_division=0)
    metrics = {
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1_score": report["1"]["f1-score"],
        "roc_auc": roc_auc_score(y, scores),
        "confusion_matrix": confusion_matrix(y, pred).tolist()
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", default="data/energy_consumption.csv")
    p.add_argument("--predictions", default="reports/detection_results.csv")
    p.add_argument("--output", default="reports/evaluation.json")
    a = p.parse_args()
    print(json.dumps(evaluate(a.labels, a.predictions, a.output), indent=2))

if __name__ == "__main__":
    main()
