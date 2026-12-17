
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "anomaly_detector.joblib"
)


def load_model():
    """Load the trained anomaly detection model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python -m src.train first."
        )

    return joblib.load(MODEL_PATH)


def predict_traffic(
    duration,
    src_bytes,
    dst_bytes,
    packets,
    failed_logins,
    connection_count,
    unique_dst_ports,
    protocol_tcp,
    protocol_udp,
    protocol_icmp,
):
    """Predict whether a network connection is anomalous."""

    bundle = load_model()

    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    input_data = pd.DataFrame(
        [[
            duration,
            src_bytes,
            dst_bytes,
            packets,
            failed_logins,
            connection_count,
            unique_dst_ports,
            protocol_tcp,
            protocol_udp,
            protocol_icmp,
        ]],
        columns=features,
    )

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0]
    anomaly_score = model.decision_function(scaled_data)[0]

    result = (
        "Anomaly"
        if prediction == -1
        else "Normal"
    )

    return {
        "prediction": result,
        "anomaly_score": float(anomaly_score),
    }


if __name__ == "__main__":

    result = predict_traffic(
        duration=15,
        src_bytes=500000,
        dst_bytes=200,
        packets=250,
        failed_logins=7,
        connection_count=60,
        unique_dst_ports=25,
        protocol_tcp=1,
        protocol_udp=0,
        protocol_icmp=0,
    )

    print("\nNETWORK TRAFFIC ANALYSIS")
    print("------------------------")
    print("Prediction:", result["prediction"])
    print("Anomaly score:", round(result["anomaly_score"], 4))
