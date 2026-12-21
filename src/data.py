"""Data loading and validation."""
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "timestamp", "energy_kwh", "temperature_c", "occupancy",
    "is_weekend", "hour", "day_of_week", "is_anomaly"
}

def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if frame["energy_kwh"].isna().any() or (frame["energy_kwh"] < 0).any():
        raise ValueError("energy_kwh must contain non-null, non-negative values.")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    return frame
