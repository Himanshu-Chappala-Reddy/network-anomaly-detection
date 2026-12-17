
import pandas as pd
import pytest

from src.preprocessing import (
    FEATURE_COLUMNS,
    load_dataset,
    prepare_features,
    scale_features,
)


def create_sample_dataset():
    """Create a small dataset for testing."""

    return pd.DataFrame({
        "duration": [1.0, 2.0, 3.0, 4.0],
        "src_bytes": [100, 200, 300, 400],
        "dst_bytes": [150, 250, 350, 450],
        "packets": [10, 20, 30, 40],
        "failed_logins": [0, 0, 2, 5],
        "connection_count": [2, 3, 15, 30],
        "unique_dst_ports": [1, 2, 10, 20],
        "protocol_tcp": [1, 1, 0, 1],
        "protocol_udp": [0, 0, 1, 0],
        "protocol_icmp": [0, 0, 0, 0],
        "label": ["normal", "normal", "anomaly", "anomaly"],
    })


def test_prepare_features():
    dataset = create_sample_dataset()

    X, y = prepare_features(dataset)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 4
    assert len(y) == 4
    assert X.isnull().sum().sum() == 0


def test_prepare_features_missing_column():
    dataset = create_sample_dataset()

    dataset = dataset.drop(columns=["src_bytes"])

    with pytest.raises(ValueError, match="Missing features"):
        prepare_features(dataset)


def test_prepare_features_missing_values():
    dataset = create_sample_dataset()

    dataset.loc[0, "duration"] = float("nan")

    with pytest.raises(ValueError, match="missing feature values"):
        prepare_features(dataset)


def test_scale_features():
    dataset = create_sample_dataset()

    X, _ = prepare_features(dataset)

    X_train = X.iloc[:2]
    X_test = X.iloc[2:]

    train_scaled, test_scaled, scaler = scale_features(
        X_train,
        X_test,
    )

    assert train_scaled.shape == (2, len(FEATURE_COLUMNS))
    assert test_scaled.shape == (2, len(FEATURE_COLUMNS))
    assert scaler is not None


def test_load_dataset():
    dataset = create_sample_dataset()

    loaded = load_dataset()

    assert isinstance(loaded, pd.DataFrame)
    assert not loaded.empty
    assert "label" in loaded.columns
