"""Physical noise models based on realistic quantum hardware effects.

This module implements noise models that simulate physical processes
occurring in real quantum devices:

- Amplitude damping: Energy relaxation (T1 processes)
- Phase damping: Dephasing (T2 processes)
- Thermal relaxation: Combined T1 and T2 effects

These models provide more realistic noise simulation for advanced
noise fingerprinting experiments.
"""

from qiskit_aer.noise import NoiseModel, thermal_relaxation_error, amplitude_damping_error, phase_damping_error

ONE_QUBIT_GATES = ("id", "rz", "sx", "x")


def make_noise_model_amplitude_damping(gamma: float) -> NoiseModel:
    """
    Create amplitude damping noise model.

    Amplitude damping simulates energy relaxation where excited qubits
    spontaneously decay to the ground state. This is characterized by
    the amplitude damping parameter gamma.

    Args:
        gamma: Damping probability (0 <= gamma <= 1)
               Higher values mean faster relaxation

    Returns:
        NoiseModel: Amplitude damping noise applied to 1-qubit gates

    Note:
        This models T1 relaxation processes in superconducting qubits
        and spontaneous emission in atomic systems.
    """
    nm = NoiseModel()
    ad_err = amplitude_damping_error(gamma)
    nm.add_all_qubit_quantum_error(ad_err, list(ONE_QUBIT_GATES))
    return nm


def make_noise_model_phase_damping(gamma: float) -> NoiseModel:
    """
    Create phase damping (dephasing) noise model.

    Phase damping simulates loss of quantum coherence without energy
    relaxation. This occurs due to fluctuations in the qubit environment.

    Args:
        gamma: Dephasing probability (0 <= gamma <= 1)
               Higher values mean faster dephasing

    Returns:
        NoiseModel: Phase damping noise applied to 1-qubit gates

    Note:
        This models T2 dephasing processes and is often the dominant
        noise source in well-isolated quantum systems.
    """
    nm = NoiseModel()
    pd_err = phase_damping_error(gamma)
    nm.add_all_qubit_quantum_error(pd_err, list(ONE_QUBIT_GATES))
    return nm


def make_noise_model_t1_t2(t1: float, t2: float, gate_time: float = 50e-9) -> NoiseModel:
    """
    Create thermal relaxation noise model with T1 and T2 times.

    This model combines both energy relaxation (T1) and dephasing (T2)
    processes, providing the most realistic simulation of qubit dynamics.

    Args:
        t1: T1 relaxation time in seconds (energy relaxation time)
        t2: T2 dephasing time in seconds (coherence time)
        gate_time: Typical gate execution time in seconds (default: 50ns)

    Returns:
        NoiseModel: Thermal relaxation noise applied to 1-qubit gates

    Note:
        The relationship T2 <= 2*T1 typically holds in real systems.
        T1 and T2 values are characteristic of specific quantum hardware.

    Example:
        >>> # Typical superconducting qubit parameters
        >>> t1, t2 = 30e-6, 20e-6  # 30μs T1, 20μs T2
        >>> noise_model = make_noise_model_t1_t2(t1, t2)
    """
    nm = NoiseModel()
    t1_t2_err = thermal_relaxation_error(t1, t2, gate_time)
    nm.add_all_qubit_quantum_error(t1_t2_err, list(ONE_QUBIT_GATES))
    return nm
