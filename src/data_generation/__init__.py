"""Dataset generation and feature extraction for quantum noise fingerprinting.

This module provides tools for generating training datasets and extracting
statistical features from quantum measurement distributions. The features
capture the "fingerprint" of different noise channels, enabling machine
learning approaches to noise characterization.

Key Components:
- DatasetGenerator: Main class for generating noise datasets
- NoiseConfig: Configuration class for noise model parameters
- Feature extraction functions: Statistical measures from measurement data

Feature Types:
- Information-theoretic: Shannon entropy, JS divergence
- Distance metrics: L1 distance, Hellinger distance
- Quantum observables: Z-parity, X-parity proxy
- Per-qubit statistics: Individual qubit measurement frequencies

The module supports both synthetic noise models and real backend data,
making it suitable for both simulation studies and experimental analysis.
"""

from .generator import DatasetGenerator, NoiseConfig, save_dataset, load_dataset
from .feature_extraction import (
    extract_features,
    get_feature_names,
    normalize_counts,
    compute_shannon_entropy,
    compute_l1_distance,
    compute_hellinger_distance,
    compute_js_divergence,
    compute_z_parity,
    compute_x_parity_proxy,
    compute_qubit_frequencies
)

__all__ = [
    "DatasetGenerator",
    "NoiseConfig",
    "save_dataset",
    "load_dataset",
    "extract_features",
    "get_feature_names",
    "normalize_counts",
    "compute_shannon_entropy",
    "compute_l1_distance",
    "compute_hellinger_distance",
    "compute_js_divergence",
    "compute_z_parity",
    "compute_x_parity_proxy",
    "compute_qubit_frequencies"
]
