
from pathlib import Path

import joblib
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    load_dataset,
    prepare_features,
    scale_features,
)

from src.evaluation import evaluate_model


def main():
    # Load the dataset
    dataset = load_dataset()

    # Separate features and labels
    X, y = prepare_features(dataset)

    # Split into training and testing datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    # Train exclusively on normal traffic
    X_train_normal = X_train[y_train == "normal"]

    # Scale training and testing features
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train_normal,
        X_test,
    )

    # Initialize Isolation Forest
    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    # Train the model
    model.fit(X_train_scaled)

    # Predict anomalies
    predictions = model.predict(X_test_scaled)

    # Evaluate the model
    evaluate_model(y_test, predictions)

    # Save the model and scaler
    output_dir = (
        Path(__file__).resolve().parents[1] / "models"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "anomaly_detector.joblib"

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": list(X.columns),
        },
        model_path,
    )

    print("\nMODEL TRAINING COMPLETED")
    print("------------------------")
    print(f"Training records: {len(X_train_normal)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Model saved to: {model_path}")
    print(f"Predicted anomalies: {(predictions == -1).sum()}")
    print(f"Predicted normal: {(predictions == 1).sum()}")


if __name__ == "__main__":
    main()
