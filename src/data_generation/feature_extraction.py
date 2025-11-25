"""Feature extraction functions for noise fingerprinting."""
import numpy as np


def get_feature_names(n_qubits: int) -> list[str]:
    """
    Get descriptive names for fingerprint features.

    Args:
        n_qubits: Number of qubits

    Returns:
        List of feature names
    """
    names = [
        'shannon_entropy',
        'l1_distance',
        'hellinger_distance',
        'js_divergence',
        'z_parity',
        'x_parity_proxy'
    ]
    # Add per-qubit features
    for i in range(n_qubits):
        names.append(f'qubit_{i}_freq')
    return names


def normalize_counts(
    noisy_counts: dict[str, int],
    ideal_counts: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Normalize measurement counts to probability distributions.

    Args:
        noisy_counts: Measurement counts from noisy circuit
        ideal_counts: Measurement counts from ideal circuit

    Returns:
        Tuple of (noisy_probs, ideal_probs, bitstrings)
    """
    all_keys = set(noisy_counts.keys()) | set(ideal_counts.keys())
    bitstrings = sorted(all_keys)

    p = np.array([noisy_counts.get(s, 0) for s in bitstrings], dtype=float)
    q = np.array([ideal_counts.get(s, 0) for s in bitstrings], dtype=float)

    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)

    return p, q, bitstrings


def compute_shannon_entropy(p: np.ndarray) -> float:
    """
    Compute Shannon entropy of probability distribution.

    Args:
        p: Probability distribution

    Returns:
        Shannon entropy in bits
    """
    p_safe = np.clip(p, 1e-12, 1.0)
    return -np.sum(p_safe * np.log2(p_safe))


def compute_l1_distance(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute L1 distance between two distributions.

    Args:
        p: First probability distribution
        q: Second probability distribution

    Returns:
        L1 distance
    """
    return np.sum(np.abs(p - q))


def compute_hellinger_distance(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute Hellinger distance between two distributions.

    Args:
        p: First probability distribution
        q: Second probability distribution

    Returns:
        Hellinger distance
    """
    return np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q))**2))


def compute_js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute Jensen-Shannon divergence between two distributions.

    Args:
        p: First probability distribution
        q: Second probability distribution

    Returns:
        JS divergence
    """
    m = 0.5 * (p + q)
    m_safe = np.clip(m, 1e-12, 1.0)
    p_safe = np.clip(p, 1e-12, 1.0)
    q_safe = np.clip(q, 1e-12, 1.0)

    kl_pm = -np.sum(p_safe * np.log2(m_safe / p_safe))
    kl_qm = -np.sum(q_safe * np.log2(m_safe / q_safe))

    return 0.5 * (kl_pm + kl_qm)


def compute_z_parity(p: np.ndarray, bitstrings: list[str]) -> float:
    """
    Compute Z-basis parity expectation value.

    Args:
        p: Probability distribution
        bitstrings: List of measurement bitstrings

    Returns:
        Z-parity expectation value
    """
    parities = [(s.count('1') % 2) for s in bitstrings]
    return np.sum((1 - 2 * np.array(parities)) * p)


def compute_x_parity_proxy(p: np.ndarray, bitstrings: list[str]) -> float:
    """
    Compute X-parity proxy using variance in bit distribution.

    Args:
        p: Probability distribution
        bitstrings: List of measurement bitstrings

    Returns:
        X-parity proxy value
    """
    if not bitstrings:
        return 0.0

    bit_matrix = np.array([[int(c) for c in s] for s in bitstrings])
    qubit_freqs = (bit_matrix.T @ p)
    return np.std(qubit_freqs)


def compute_qubit_frequencies(
    p: np.ndarray,
    bitstrings: list[str],
    n_qubits: int
) -> list[float]:
    """
    Compute per-qubit bit frequencies.

    Args:
        p: Probability distribution
        bitstrings: List of measurement bitstrings
        n_qubits: Number of qubits

    Returns:
        List of qubit frequencies
    """
    frequencies = []
    for i in range(n_qubits):
        freq = sum(p[j] for j, s in enumerate(bitstrings) if len(s) > i and s[-(i+1)] == '1')
        frequencies.append(freq)
    return frequencies


def extract_features(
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
    # Normalize to probabilities
    p, q, bitstrings = normalize_counts(noisy_counts, ideal_counts)

    # Core statistical features
    features = []

    features.append(compute_shannon_entropy(p))
    features.append(compute_l1_distance(p, q))
    features.append(compute_hellinger_distance(p, q))
    features.append(compute_js_divergence(p, q))
    features.append(compute_z_parity(p, bitstrings))
    features.append(compute_x_parity_proxy(p, bitstrings))

    # Per-qubit bit frequencies
    features.extend(compute_qubit_frequencies(p, bitstrings, n_qubits))

    return np.array(features, dtype=float)
