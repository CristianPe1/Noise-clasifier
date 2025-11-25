"""Noise fingerprint classifier - learns to discriminate noise channels."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from typing import Optional

from data_generation.feature_extraction import extract_features, get_feature_names
from .evaluation import evaluate_classifier, predict_noise_type
from .visualization import plot_confusion_matrix as plot_cm


class NoiseFingerprint:
    """
    Learns noise fingerprints from quantum circuit measurements.

    Extracts statistical features from measurement distributions and trains
    a classifier to identify the underlying noise channel type.
    """

    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        """
        Initialize fingerprint classifier.

        Args:
            n_estimators: Number of trees in random forest
            random_state: Random seed for reproducibility
        """
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=10,
            min_samples_split=5
        )
        self.scaler = StandardScaler()
        self.classes_: Optional[np.ndarray] = None

    @staticmethod
    def get_feature_names(n_qubits: int) -> list[str]:
        """
        Get descriptive names for fingerprint features.

        Args:
            n_qubits: Number of qubits

        Returns:
            List of feature names
        """
        return get_feature_names(n_qubits)

    def extract_features(
        self,
        noisy_counts: dict[str, int],
        ideal_counts: dict[str, int],
        n_qubits: int
    ) -> np.ndarray:
        """
        Extract fingerprint features from measurement distributions.

        Features include:
        - Shannon entropy
        - L1 distance from ideal
        - Hellinger distance
        - JS divergence
        - Z-basis parity expectation
        - X-basis parity (estimated via symmetry)
        - Per-qubit bit frequencies

        Args:
            noisy_counts: Measurement counts from noisy circuit
            ideal_counts: Measurement counts from ideal circuit
            n_qubits: Number of qubits

        Returns:
            Feature vector (1D array)
        """
        return extract_features(noisy_counts, ideal_counts, n_qubits)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'NoiseFingerprint':
        """
        Train the fingerprint classifier.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Noise channel labels (n_samples,)

        Returns:
            self
        """
        X_scaled = self.scaler.fit_transform(X)
        self.classifier.fit(X_scaled, y)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict noise channel type.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Predicted labels (n_samples,)
        """
        return predict_noise_type(self.classifier, self.scaler, X)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        class_names: Optional[list[str]] = None
    ) -> dict[str, float]:
        """
        Evaluate classifier on test set.

        Args:
            X_test: Test features
            y_test: True labels
            class_names: Optional class names for display

        Returns:
            Dictionary with metrics (macro_f1, confusion_matrix)
        """
        return evaluate_classifier(
            self.classifier,
            self.scaler,
            X_test,
            y_test,
            class_names
        )

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: list[str],
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot confusion matrix.

        Args:
            cm: Confusion matrix
            class_names: Class names
            save_path: Optional path to save figure
        """
        plot_cm(cm, class_names, save_path)
