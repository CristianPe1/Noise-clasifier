# src/noise_models/basic.py
"""Basic Pauli noise models for quantum noise fingerprinting.

This module implements common quantum noise channels based on Pauli operators:
- Bit-flip (X) noise
- Phase-flip (Z) noise
- Depolarizing noise

These models are used to simulate realistic quantum hardware noise for
training and testing noise fingerprint classifiers.
"""

from qiskit_aer.noise import NoiseModel, pauli_error, depolarizing_error
from qiskit_aer.noise.errors import ReadoutError

# Minimal gate sets that survive transpilation in Qiskit 1.x
ONE_QUBIT_GATES = ("id", "rz", "sx", "x")
TWO_QUBIT_GATES = ("cx",)


def make_noise_model_bitflip(p: float) -> NoiseModel:
    """
    Create bit-flip noise model.

    Bit-flip noise randomly applies X gates to qubits, simulating
    classical bit-flip errors in quantum computation.

    Args:
        p: Probability of bit-flip error (0 <= p <= 1)

    Returns:
        NoiseModel: Bit-flip noise model applied to 1-qubit gates

    Note:
        Also includes symmetric readout errors for realistic simulation.
    """
    nm = NoiseModel()
    x_err = pauli_error([("X", p), ("I", 1 - p)])
    nm.add_all_qubit_quantum_error(x_err, list(ONE_QUBIT_GATES))

    ro = ReadoutError([[1 - p, p], [p, 1 - p]])
    nm.add_all_qubit_readout_error(ro)
    return nm


def make_noise_model_phaseflip(p: float) -> NoiseModel:
    """
    Create phase-flip noise model.

    Phase-flip noise randomly applies Z gates to qubits, simulating
    phase errors that affect quantum superposition states.

    Args:
        p: Probability of phase-flip error (0 <= p <= 1)

    Returns:
        NoiseModel: Phase-flip noise model applied to 1-qubit gates

    Note:
        Also includes symmetric readout errors for realistic simulation.
    """
    nm = NoiseModel()
    z_err = pauli_error([("Z", p), ("I", 1 - p)])
    nm.add_all_qubit_quantum_error(z_err, list(ONE_QUBIT_GATES))

    ro = ReadoutError([[1 - p, p], [p, 1 - p]])
    nm.add_all_qubit_readout_error(ro)
    return nm


def make_noise_model_depolarizing(p1: float, p2: float) -> NoiseModel:
    """
    Create depolarizing noise model.

    Depolarizing noise randomly applies Pauli operators (I, X, Y, Z)
    with equal probability, representing a mixture of different error types.

    Args:
        p1: Depolarizing probability for 1-qubit gates (0 <= p1 <= 1)
        p2: Depolarizing probability for 2-qubit gates (0 <= p2 <= 1)

    Returns:
        NoiseModel: Depolarizing noise model

    Note:
        This is a common noise model for modeling realistic quantum hardware,
        as it captures various types of errors that occur in practice.
    """
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), list(ONE_QUBIT_GATES))
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), list(TWO_QUBIT_GATES))
    return nm
