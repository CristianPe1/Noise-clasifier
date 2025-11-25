# Noise Fingerprint - Minimal Implementation

Implementación minimalista del clasificador de ruido cuántico (Noise Fingerprint).

---

## 📁 Estructura

```
code_minimalist/
├── src/
│   ├── circuits/
│   │   └── circuits.py           # Circuit generators (GHZ, random)
│   ├── noise_models/
│   │   ├── basic.py              # Pauli noise (bit-flip, phase-flip, depolarizing)
│   │   └── physical.py           # Physical noise (amplitude/phase damping, T1/T2)
│   ├── fingerprint/
│   │   ├── classifier.py         # NoiseFingerprint (Random Forest)
│   │   ├── evaluation.py         # Model evaluation utilities
│   │   └── visualization.py      # Plotting functions
│   ├── data_generation/
│   │   ├── generator.py          # DatasetGenerator
│   │   └── feature_extraction.py # Feature extraction functions
│   └── notebooks/
│       ├── noise_fingerprint.ipynb           # Main fingerprint notebook
│       └── noise_fingerprint_parallel.ipynb  # Parallel processing version
│
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

---

## 🚀 Instalación

```bash
cd code_minimalist

# Crear ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt

# Verificar instalación
python -c "from qiskit_aer import AerSimulator; print('✓ Qiskit-Aer instalado')"
```

---

## 📓 Uso en Notebooks

```bash
cd code_minimalist
source .venv/bin/activate
jupyter notebook src/notebooks/noise_fingerprint.ipynb
```

---

## 💻 Ejemplos de Uso

### **1. Generar Dataset**

```python
from circuits.circuits import make_ghz_circuit, make_random_circuit
from data_generation.generator import DatasetGenerator, NoiseConfig
from noise_models.basic import make_noise_model_bitflip, make_noise_model_phaseflip
from noise_models.physical import make_noise_model_amplitude_damping, make_noise_model_phase_damping

# Configurar ruidos
configs = [
    NoiseConfig("bit_flip", lambda p: make_noise_model_bitflip(p), (0.01, 0.15), 0),
    NoiseConfig("phase_flip", lambda p: make_noise_model_phaseflip(p), (0.01, 0.15), 1),
]

# Generar dataset
circuits = [make_ghz_circuit(3), make_random_circuit(3, 3)]
gen = DatasetGenerator(shots=1000, seed=42)
df = gen.generate_dataset(circuits, configs, n_samples_per_config=50)

print(f"✓ Generadas {len(df)} muestras")
```

### **2. Entrenar Clasificador**

```python
from fingerprint.classifier import NoiseFingerprint
from sklearn.model_selection import train_test_split

# Preparar datos
X = df[['shannon_entropy', 'l1_distance', ...]].values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Entrenar
model = NoiseFingerprint(n_estimators=100)
model.fit(X_train, y_train)

# Evaluar
results = model.evaluate(X_test, y_test, class_names=['bit_flip', 'phase_flip'])
print(f"F1-Score: {results['macro_f1']:.4f}")
```

```

---

## 🐛 Troubleshooting

### **ImportError: No module named 'fingerprint'**

Asegúrate de estar en `code_minimalist/src/notebooks/` o ajusta el path:
```python
import sys
sys.path.insert(0, "../..")
```

---

## 📚 Documentación

### **Módulos del Proyecto**

#### **circuits** - Generadores de Circuitos Cuánticos
- `make_ghz_circuit(n_qubits)`: Crea estados GHZ altamente entrelazados
- `make_random_circuit(n_qubits, depth, seed)`: Genera circuitos aleatorios con profundidad controlada

#### **noise_models** - Modelos de Ruido Cuántico
**Modelos Básicos (Pauli):**
- `make_noise_model_bitflip(p)`: Ruido de bit-flip (errores clásicos)
- `make_noise_model_phaseflip(p)`: Ruido de phase-flip (errores de fase)
- `make_noise_model_depolarizing(p1, p2)`: Ruido depolarizante mixto

**Modelos Físicos (Hardware-realistas):**
- `make_noise_model_amplitude_damping(gamma)`: Amortiguamiento de amplitud (T1)
- `make_noise_model_phase_damping(gamma)`: Amortiguamiento de fase (T2)
- `make_noise_model_t1_t2(t1, t2, gate_time)`: Relajación térmica completa

#### **data_generation** - Generación de Datasets y Extracción de Features
- `DatasetGenerator`: Clase principal para generar datasets de ruido
- `NoiseConfig`: Configuración de modelos de ruido con parámetros
- Funciones de extracción de features estadísticos:
  - `extract_features()`: Extrae vector completo de features
  - `get_feature_names()`: Nombres descriptivos de features
  - Métricas individuales: entropía, distancias, paridades, frecuencias por qubit

#### **fingerprint** - Clasificación por Fingerprint
- `NoiseFingerprint`: Clasificador principal usando Random Forest
- `evaluate_classifier()`: Evaluación con métricas (F1-score, matriz de confusión)
- `predict_noise_type()`: Predicción de tipos de ruido
- `plot_confusion_matrix()`: Visualización de resultados

### **Features Estadísticos Extraídos**

1. **Entropía de Shannon**: Medida de incertidumbre en la distribución
2. **Distancia L1**: Diferencia absoluta con distribución ideal
3. **Distancia de Hellinger**: Métrica de distancia probabilística
4. **Divergencia JS**: Divergencia Jensen-Shannon
5. **Paridad Z**: Expectación del observable Z-parity
6. **Proxy de Paridad X**: Estimación de paridad en base X
7. **Frecuencias por Qubit**: Estadísticas individuales de cada qubit

### **Notebooks Disponibles**
- `noise_fingerprint.ipynb`: Implementación principal del fingerprint
- `noise_fingerprint_parallel.ipynb`: Versión con procesamiento paralelo

---

<!-- ## 🔬 Antecedentes Teóricos

### **¿Qué es Noise Fingerprinting?**

El *Noise Fingerprinting* es una técnica de aprendizaje automático para caracterizar
ruido cuántico sin conocimiento detallado de los procesos físicos subyacentes.

**Idea principal:** Diferentes tipos de ruido dejan "huellas dactilares" estadísticas
distintas en las distribuciones de medición de circuitos cuánticos.

### **Ventajas del Enfoque:**
- ✅ No requiere conocimiento físico detallado del dispositivo
- ✅ Funciona con datos de medición estándar (counts)
- ✅ Escalable a diferentes plataformas cuánticas
- ✅ Robusto contra calibración imperfecta

### **Aplicaciones:**
- Diagnóstico automático de fallos en hardware cuántico
- Clasificación de tipos de ruido para corrección de errores
- Benchmarking de dispositivos cuánticos
- Optimización de protocolos de mitigación de ruido

--- -->

## 📖 Referencias y Lecturas Adicionales

### **Paper Original:**
- *"Learning the Noise Fingerprint of Quantum Devices"* - Wallman et al.

<!-- ### **Conceptos Relacionados:**
- **Process Tomography**: Caracterización completa de canales cuánticos
- **Randomized Benchmarking**: Evaluación de fidelidad de gates
- **Gate Set Tomography**: Caracterización de conjuntos de gates

### **Extensiones Posibles:**
- Integración con Qiskit Runtime para backends reales
- Features adicionales (tomografía parcial, estimadores bayesianos)
- Aplicación a corrección de errores cuánticos
- Escalado a sistemas multi-qubit grandes

--- -->

---

