"""Noise fingerprint classification module.

This module implements the "Learning the Noise Fingerprint of Quantum Devices"
approach for quantum noise characterization. It extracts statistical features
from quantum measurement distributions and trains machine learning classifiers
to identify underlying noise channel types.

Main Components:
- NoiseFingerprint: Main classifier class using Random Forest
- evaluate_classifier: Evaluation utilities with metrics
- predict_noise_type: Prediction functions
- plot_confusion_matrix: Visualization tools

The approach works by:
1. Running quantum circuits on noisy simulators
2. Extracting statistical features from measurement outcomes
3. Training ML models to discriminate between noise types
4. Using the trained model for noise characterization

This enables automated identification of quantum hardware noise
without requiring detailed knowledge of the underlying physical processes.
"""

from .classifier import NoiseFingerprint
from .evaluation import evaluate_classifier, predict_noise_type
from .visualization import plot_confusion_matrix

__all__ = [
    "NoiseFingerprint",
    "evaluate_classifier",
    "predict_noise_type",
    "plot_confusion_matrix"
]
