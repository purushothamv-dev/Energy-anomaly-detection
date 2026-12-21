"""Score new energy observations using a trained detector."""
from pathlib import Path
import argparse
import joblib
import pandas as pd
from .data import load_data
from .features import build_features

def detect(dataset: str, model_path: str, output: str) -> pd.DataFrame:
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model not found: {model_file}. Run training first.")
    frame = load_data(dataset)
    model = joblib.load(model_file)
    features = build_features(frame)
    result = frame[["timestamp", "energy_kwh", "temperature_c", "occupancy"]].copy()
    result["anomaly_score"] = -model.decision_function(features)
    result["predicted_anomaly"] = (model.predict(features) == -1).astype(int)
    result["risk_level"] = pd.cut(
        result["anomaly_score"],
        bins=[float("-inf"), 0, 0.08, float("inf")],
        labels=["Normal", "Review", "High"]
    ).astype(str)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/energy_consumption.csv")
    parser.add_argument("--model", default="models/isolation_forest.joblib")
    parser.add_argument("--output", default="reports/detection_results.csv")
    args = parser.parse_args()
    result = detect(args.data, args.model, args.output)
    print(f"Scored {len(result):,} rows; flagged {int(result.predicted_anomaly.sum()):,} anomalies.")
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
