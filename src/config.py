"""Project configuration and feature definitions."""
FEATURES = [
    "energy_kwh", "temperature_c", "occupancy",
    "is_weekend", "hour", "day_of_week"
]
TARGET = "is_anomaly"
RANDOM_STATE = 41
CONTAMINATION = 0.045
