"""Quantum circuit generators for noise fingerprinting experiments.

This module provides quantum circuit templates specifically designed for
noise characterization studies. The circuits are chosen to be sensitive
to different types of quantum noise while remaining computationally tractable.

Available Circuits:
- GHZ states: Highly entangled states sensitive to coherent errors
- Random circuits: Diverse quantum states for comprehensive noise sampling

These circuits serve as probes for extracting statistical fingerprints
that can discriminate between different noise channels in quantum devices.
"""

from .circuits import make_ghz_circuit, make_random_circuit

__all__ = ["make_ghz_circuit", "make_random_circuit"]
