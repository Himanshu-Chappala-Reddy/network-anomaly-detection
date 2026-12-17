
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "packets",
    "failed_logins",
    "connection_count",
    "unique_dst_ports",
    "protocol_tcp",
    "protocol_udp",
    "protocol_icmp",
]


def load_dataset(path=None):
    """Load the generated network traffic dataset."""

    if path is None:
        path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "raw"
            / "network_traffic.csv"
        )

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. "
            "Run python -m src.data_generator first."
        )

    return pd.read_csv(path)


def prepare_features(dataset):
    """Separate network features and ground-truth labels."""

    missing = [
        column for column in FEATURE_COLUMNS
        if column not in dataset.columns
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = dataset[FEATURE_COLUMNS].copy()
    y = dataset["label"].copy()

    if X.isnull().any().any():
        raise ValueError("Dataset contains missing feature values.")

    if not X.select_dtypes(include="number").shape[1] == len(FEATURE_COLUMNS):
        raise ValueError("All model features must be numerical.")

    return X, y


def scale_features(X_train, X_test):
    """Fit scaling on training data and transform both datasets."""

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler
