"""Quantum circuit generators for noise fingerprinting experiments.

This module provides functions to generate various quantum circuits used in
noise characterization experiments. These circuits serve as test cases for
extracting statistical fingerprints from measurement distributions.
"""

import numpy as np
from qiskit import QuantumCircuit


def make_ghz_circuit(n_qubits: int = 3) -> QuantumCircuit:
    """
    Create a GHZ (Greenberger-Horne-Zeilinger) state circuit.

    GHZ states are highly entangled quantum states that are sensitive to
    various types of noise, making them excellent for noise fingerprinting.

    Args:
        n_qubits: Number of qubits in the GHZ state (default: 3)

    Returns:
        QuantumCircuit: GHZ state preparation circuit with measurements

    Example:
        >>> ghz = make_ghz_circuit(4)
        >>> print(ghz.num_qubits)
        4
    """
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)
    qc.measure_all()
    return qc


def make_random_circuit(n_qubits: int = 3, depth: int = 3, seed: int = 42) -> QuantumCircuit:
    """
    Create a random quantum circuit with specified depth.

    Random circuits provide diverse quantum states for comprehensive noise
    characterization across different circuit structures.

    Args:
        n_qubits: Number of qubits in the circuit (default: 3)
        depth: Circuit depth (number of gate layers) (default: 3)
        seed: Random seed for reproducibility (default: 42)

    Returns:
        QuantumCircuit: Random circuit with measurements

    Note:
        The circuit includes single-qubit gates (H, X, RZ) and random CNOT gates.
        This creates varied quantum states for robust noise fingerprinting.

    Example:
        >>> random_circ = make_random_circuit(4, 5, seed=123)
        >>> print(random_circ.depth())
        5
    """
    np.random.seed(seed)
    qc = QuantumCircuit(n_qubits)

    for _ in range(depth):
        # Single-qubit gates
        for q in range(n_qubits):
            gate = np.random.choice(['h', 'x', 'rz'])
            if gate == 'h':
                qc.h(q)
            elif gate == 'x':
                qc.x(q)
            else:
                qc.rz(np.random.uniform(0, 2*np.pi), q)

        # Random CNOT gate
        if n_qubits > 1:
            ctrl = np.random.randint(0, n_qubits - 1)
            qc.cx(ctrl, ctrl + 1)

    qc.measure_all()
    return qc