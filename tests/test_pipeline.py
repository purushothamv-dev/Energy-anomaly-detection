from pathlib import Path
import tempfile
import unittest
import pandas as pd
from src.data import load_data
from src.features import build_features
from src.train import train
from src.detect import detect

ROOT = Path(__file__).resolve().parents[1]

class PipelineTests(unittest.TestCase):
    def test_dataset_loads_and_has_expected_rows(self):
        frame = load_data(ROOT / "data" / "energy_consumption.csv")
        self.assertEqual(len(frame), 2400)
        self.assertTrue(frame["energy_kwh"].ge(0).all())

    def test_feature_builder_returns_six_features(self):
        frame = load_data(ROOT / "data" / "energy_consumption.csv")
        self.assertEqual(build_features(frame).shape[1], 6)

    def test_train_and_detect_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "models"
            report_dir = Path(tmp) / "reports"
            metrics = train(
                str(ROOT / "data" / "energy_consumption.csv"),
                str(model_dir), str(report_dir)
            )
            self.assertGreaterEqual(metrics["roc_auc"], 0.5)
            self.assertTrue((model_dir / "isolation_forest.joblib").exists())
            output = Path(tmp) / "detections.csv"
            result = detect(
                str(ROOT / "data" / "energy_consumption.csv"),
                str(model_dir / "isolation_forest.joblib"),
                str(output)
            )
            self.assertEqual(len(result), 2400)
            self.assertIn("predicted_anomaly", result.columns)

if __name__ == "__main__":
    unittest.main()
