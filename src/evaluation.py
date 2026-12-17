
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


def evaluate_model(y_true, predictions):
    """
    Evaluate anomaly detection results.

    Ground truth:
        0 = normal
        1 = anomaly

    Isolation Forest predictions:
        1 = normal
       -1 = anomaly
    """

    actual = (y_true == "anomaly").astype(int)
    predicted = (predictions == -1).astype(int)

    print("\nMODEL EVALUATION")
    print("================")

    print(f"Accuracy:  {accuracy_score(actual, predicted):.4f}")
    print(f"Precision: {precision_score(actual, predicted, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(actual, predicted, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(actual, predicted, zero_division=0):.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            actual,
            predicted,
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted))

    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1_score": f1_score(actual, predicted, zero_division=0),
    }
