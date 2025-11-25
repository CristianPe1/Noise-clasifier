"""Flexible dataset generator for quantum noise characterization."""
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from typing import Callable, Optional
from pathlib import Path
from datetime import datetime

from .feature_extraction import extract_features, get_feature_names
from typing import Union


class NoiseConfig:
    """Configuration for noise model generation."""
    def __init__(self, name: str, noise_fn: Callable[[float], NoiseModel],
                 param_range: tuple[float, float] = (0.01, 0.15), label: Optional[int] = None):
        self.name, self.noise_fn, self.param_range, self.label = name, noise_fn, param_range, label


class DatasetGenerator:
    """Generate quantum noise datasets with fingerprint/estimator features."""

    def __init__(self, shots: int = 1000, seed: int = 42):
        self.shots, self.seed, self.rng = shots, seed, np.random.RandomState(seed)
        self._sim_ideal = AerSimulator()
        self.extract_fingerprint = True

    @staticmethod
    def df_to_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Convert DataFrame to (X, y, class_names) format.

        Args:
            df: DataFrame with features and 'label' column

        Returns:
            X: Feature matrix (n_samples, n_features)
            y: Label array (n_samples,)
            class_names: List of class names in order of labels
        """
        # Get feature columns (exclude metadata)
        feature_cols = [col for col in df.columns
                       if col not in ['noise_type', 'circuit_type', 'n_qubits', 'label', 'backend_name']]

        X = df[feature_cols].values
        y = df['label'].values if 'label' in df.columns else np.zeros(len(df), dtype=int)

        # Get class names from noise_type
        if 'noise_type' in df.columns:
            class_names = df.groupby('label')['noise_type'].first().sort_index().tolist() if 'label' in df.columns else [df['noise_type'].iloc[0]]
        else:
            class_names = [f"class_{i}" for i in range(len(np.unique(y)))]

        return X, y, class_names

    def _extract_features(self, noisy_counts: dict, ideal_counts: dict, n_qubits: int) -> dict:
        """Extract fingerprint and estimator features with descriptive names."""
        features = {}
        if self.extract_fingerprint:
            names = get_feature_names(n_qubits)
            values = extract_features(noisy_counts, ideal_counts, n_qubits)
            for name, value in zip(names, values):
                features[f'{name}'] = value

        return features

    def generate_dataset(self, circuits: list[QuantumCircuit], noise_configs: list[NoiseConfig],
                        n_samples_per_config: int = 50, extract_fingerprint: bool = True,
                        extract_estimator: bool = True,
                        return_format: str = 'dataframe') -> Union[pd.DataFrame, tuple[np.ndarray, np.ndarray, list[str]]]:
        """
        Generate dataset from noise model configurations.

        Args:
            circuits: List of quantum circuits to use
            noise_configs: List of noise configurations
            n_samples_per_config: Number of samples per noise type
            extract_fingerprint: Whether to extract fingerprint features
            extract_estimator: Whether to extract estimator features (not implemented)
            return_format: 'dataframe' or 'arrays' (X, y, class_names)

        Returns:
            If return_format='dataframe': pd.DataFrame
            If return_format='arrays': tuple[np.ndarray, np.ndarray, list[str]]
        """
        self.extract_fingerprint = extract_fingerprint

        print(f"Generating {len(noise_configs)} noise types × {n_samples_per_config} samples\n")
        data = []

        for i, cfg in enumerate(noise_configs):
            print(f"[{i+1}/{len(noise_configs)}] {cfg.name}...", end=" ")
            for _ in range(n_samples_per_config):
                circ = circuits[self.rng.randint(len(circuits))]
                ideal = self._sim_ideal.run(circ, shots=self.shots).result().get_counts()
                noisy = AerSimulator(noise_model=cfg.noise_fn(self.rng.uniform(*cfg.param_range))) \
                       .run(circ, shots=self.shots).result().get_counts()

                row = {'noise_type': cfg.name, 'circuit_type': getattr(circ, 'name', 'unknown'),
                       'n_qubits': circ.num_qubits, **self._extract_features(noisy, ideal, circ.num_qubits)}
                if cfg.label is not None: row['label'] = cfg.label
                data.append(row)
            print("✓")

        print(f"\n✓ Generated: {len(data)} samples")
        df = pd.DataFrame(data)

        if return_format == 'arrays':
            X, y, class_names = self.df_to_arrays(df)
            print(f"✓ Converted to arrays: X{X.shape}, y{y.shape}, {len(class_names)} classes")
            return X, y, class_names
        else:
            return df

    def generate_from_backend(self, circuits: list[QuantumCircuit], backend, n_samples: int = 100,
                              extract_fingerprint: bool = True, extract_estimator: bool = True,
                              noise_type_name: str = "backend_noise", label: int = 0,
                              return_format: str = 'dataframe') -> Union[pd.DataFrame, tuple[np.ndarray, np.ndarray, list[str]]]:
        """
        Generate dataset from quantum backend (fake or real).

        Args:
            circuits: List of quantum circuits to use
            backend: Quantum backend to use
            n_samples: Number of samples to generate
            extract_fingerprint: Whether to extract fingerprint features
            extract_estimator: Whether to extract estimator features (not implemented)
            noise_type_name: Name for the noise type
            label: Label for classification (default 0)
            return_format: 'dataframe' or 'arrays' (X, y, class_names)

        Returns:
            If return_format='dataframe': pd.DataFrame
            If return_format='arrays': tuple[np.ndarray, np.ndarray, list[str]]
        """
        self.extract_fingerprint = extract_fingerprint

        print(f"Backend: {backend.name}, Samples: {n_samples}\n")
        data = []

        for i in range(n_samples):
            if i % 20 == 0: print(f"  {i}/{n_samples}")
            circ = circuits[self.rng.randint(len(circuits))]
            ideal = self._sim_ideal.run(circ, shots=self.shots).result().get_counts()
            noisy = backend.run(circ, shots=self.shots).result().get_counts()

            data.append({'noise_type': noise_type_name, 'backend_name': backend.name,
                        'circuit_type': getattr(circ, 'name', 'unknown'), 'n_qubits': circ.num_qubits,
                        'label': label, **self._extract_features(noisy, ideal, circ.num_qubits)})

        print(f"  {n_samples}/{n_samples} ✓\n")
        df = pd.DataFrame(data)

        if return_format == 'arrays':
            X, y, class_names = self.df_to_arrays(df)
            print(f"✓ Converted to arrays: X{X.shape}, y{y.shape}, {len(class_names)} classes")
            return X, y, class_names
        else:
            return df


def save_dataset(df: pd.DataFrame, filepath: str | Path, metadata: Optional[dict] = None) -> None:
    """Save dataset to CSV with optional metadata JSON."""
    import json
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)

    if metadata:
        metadata.update({'generated_at': datetime.now().isoformat(),
                        'n_samples': len(df), 'n_features': len(df.columns)})
        filepath.with_suffix('.json').write_text(json.dumps(metadata, indent=2))

    print(f"✓ Saved: {filepath}")


def load_dataset(filepath: str | Path) -> tuple[pd.DataFrame, Optional[dict]]:
    """Load dataset from CSV with optional metadata JSON."""
    import json
    filepath = Path(filepath)
    df = pd.read_csv(filepath)
    meta = json.loads(filepath.with_suffix('.json').read_text()) if filepath.with_suffix('.json').exists() else None
    print(f"✓ Loaded: {len(df)} samples")
    return df, meta
