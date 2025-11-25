"""Evaluation functions for noise fingerprint classifier."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from typing import Optional


def evaluate_classifier(
    classifier,
    scaler,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[list[str]] = None
) -> dict[str, float]:
    """
    Evaluate classifier on test set.

    Args:
        classifier: Trained classifier model
        scaler: Fitted scaler
        X_test: Test features
        y_test: True labels
        class_names: Optional class names for display

    Returns:
        Dictionary with metrics (macro_f1, confusion_matrix, y_pred)
    """
    X_scaled = scaler.transform(X_test)
    y_pred = classifier.predict(X_scaled)

    macro_f1 = f1_score(y_test, y_pred, average='macro')
    cm = confusion_matrix(y_test, y_pred)

    return {
        'macro_f1': macro_f1,
        'confusion_matrix': cm,
        'y_pred': y_pred
    }


def predict_noise_type(
    classifier,
    scaler,
    X: np.ndarray
) -> np.ndarray:
    """
    Predict noise channel type.

    Args:
        classifier: Trained classifier model
        scaler: Fitted scaler
        X: Feature matrix (n_samples, n_features)

    Returns:
        Predicted labels (n_samples,)
    """
    X_scaled = scaler.transform(X)
    return classifier.predict(X_scaled)
