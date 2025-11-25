"""Quantum noise models for realistic circuit simulation.

This module provides noise models that simulate various types of errors
occurring in quantum hardware. The models range from simple Pauli errors
to complex physical processes based on real quantum device characteristics.

Noise Model Categories:

Basic Models (Pauli errors):
- Bit-flip: Classical bit errors (X gates)
- Phase-flip: Quantum phase errors (Z gates)
- Depolarizing: Mixed Pauli errors

Physical Models (Hardware-inspired):
- Amplitude damping: Energy relaxation (T1 processes)
- Phase damping: Dephasing (T2 processes)
- Thermal relaxation: Combined T1/T2 effects

These models enable studying how different noise sources affect quantum
computation and developing noise mitigation strategies through fingerprinting.
"""

from .basic import (
    make_noise_model_bitflip,
    make_noise_model_phaseflip,
    make_noise_model_depolarizing
)
from .physical import (
    make_noise_model_amplitude_damping,
    make_noise_model_phase_damping,
    make_noise_model_t1_t2
)

__all__ = [
    "make_noise_model_bitflip",
    "make_noise_model_phaseflip",
    "make_noise_model_depolarizing",
    "make_noise_model_amplitude_damping",
    "make_noise_model_phase_damping",
    "make_noise_model_t1_t2"
]
