"""Feature preparation."""
import pandas as pd
from .config import FEATURES

def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")
    features = frame[FEATURES].copy()
    if features.isna().any().any():
        raise ValueError("Model features contain missing values.")
    return features
