# Project 010 — Smart Energy Consumption Anomaly Detection

An end-to-end machine learning project that identifies unusual electricity-consumption patterns in a commercial building. It uses an **Isolation Forest** trained only on normal training observations, then scores new hourly readings.

> **Data note:** The included 2,400-row dataset is synthetic and generated with a fixed random seed. It is intended for portfolio demonstration and reproducible testing, not real-world energy or financial decisions.

## Problem

Unexpected energy spikes, abnormal overnight usage, and sudden consumption drops can indicate equipment faults, scheduling problems, or sensor issues. Manual inspection of hourly readings does not scale well.

## Solution

- Generate a reproducible hourly energy dataset with occupancy, temperature, calendar features, and injected anomaly events.
- Validate input data and feature columns.
- Split labelled observations into train and held-out test partitions.
- Fit Isolation Forest using **normal rows from the training partition only**.
- Report precision, recall, F1, ROC-AUC, and a confusion matrix on held-out data.
- Score a dataset and export anomaly scores and risk categories.

## Repository structure

```text
Project-010-Energy-Anomaly-Detection/
├── data/
│   └── energy_consumption.csv
├── models/                 # trained model generated locally
├── reports/                # metrics and detection exports
├── src/
│   ├── config.py
│   ├── data.py
│   ├── detect.py
│   ├── evaluate.py
│   ├── features.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## Quick start (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
python -m src.detect
python -m src.evaluate
python -m unittest discover -s tests -v
```

## Commands

Train:
```powershell
python -m src.train --data data/energy_consumption.csv
```

Detect:
```powershell
python -m src.detect --data data/energy_consumption.csv --output reports/detection_results.csv
```

Evaluate:
```powershell
python -m src.evaluate --labels data/energy_consumption.csv --predictions reports/detection_results.csv
```

## Output fields

| Field | Meaning |
|---|---|
| `anomaly_score` | Higher values indicate observations more unusual to the fitted detector |
| `predicted_anomaly` | 1 for flagged anomaly, otherwise 0 |
| `risk_level` | Rule-based Normal / Review / High label derived from the anomaly score |

Risk bands are demonstration thresholds, not calibrated operational risk probabilities.

## Engineering and ML considerations

- The test partition is held out from model fitting.
- The detector is unsupervised and does not use anomaly labels during fitting.
- Evaluation labels are used only for measuring performance on the synthetic benchmark.
- A real deployment should validate seasonality, building-specific baselines, sensor quality, drift, and false-alarm cost.
- The model and generated reports are ignored by Git; reproduce them locally with the commands above.

## Limitations and next improvements

1. Add time-based validation and rolling-window evaluation for production deployments.
2. Tune contamination using domain review rather than assuming a universal anomaly rate.
3. Add explainability, alert grouping, and operator feedback.
4. Validate against real building-management-system data before deployment.

## License

MIT — add a `LICENSE` file if you choose to publish under this license.
