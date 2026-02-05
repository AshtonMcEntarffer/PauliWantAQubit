Quantum Circuit Performance Predictor

This repository implements a high-performance inference pipeline to predict the Optimal Error Threshold and Execution Runtime for quantum circuits across varying simulator backends and computational precisions.

The system utilizes an ensemble of specialist Residual Neural Networks (ResNets) enhanced by Denoising Diffusion Implicit Model (DDIM) inversion to capture latent topological characteristics of quantum circuits.

Setup and Installation

Dependencies

The pipeline requires Python 3.8 or higher. Install the necessary libraries using the following command:

pip install torch numpy pandas scikit-learn joblib qiskit networkx imbalanced-learn


File Organization

For successful execution, artifacts must be structured as follows:

.
├── predict.py                  # Primary inference script
├── pipeline_manifest.json      # Metadata and architecture registry
├── model_Small_cls.pth         # Classifier weights (<= 20 qubits)
├── model_Small_reg.pth         # Regressor weights (<= 20 qubits)
├── model_Small_diffusion.pth   # DDIM weights (<= 20 qubits)
├── model_Small_preprocessor.pkl# Scikit-learn preprocessor (Small)
├── model_Large_cls.pth         # Classifier weights (>= 100 qubits)
├── model_Large_reg.pth         # Regressor weights (>= 100 qubits)
├── model_Large_diffusion.pth   # DDIM weights (>= 100 qubits)
├── model_Large_preprocessor.pkl# Scikit-learn preprocessor (Large)
└── circuits/                   # Directory containing .qasm source files


Inference Execution

The predict.py script manages manifest loading, specialist routing, and data preprocessing automatically.

Command Syntax

python predict.py
(...then)
  thresh <file> <backend> <precision>  (e.g., thresh circuits/test.qasm GPU double)
  run <file> <backend> <precision>     (e.g., run circuits/test.qasm CPU single)
  quit

Input Parameters

--data: Path to a JSON file containing task definitions. Supports both standard training and holdout schemas.

--circuits: Path to the directory containing the QASM files referenced in the data JSON.

Output

Results are exported to final_predictions.csv with the following fields:

id / file: Circuit identifier.

pred_thresh: Predicted optimal error threshold rung.

pred_runtime: Predicted execution duration in seconds.

Feature Engineering

The pipeline extracts over 50 features per circuit to describe its structural and computational complexity:

Gate Metrics: Qubit count, total gate count, circuit depth, and specific counts for CX, CZ, CP, H, U3, and U2 operations.

Structural Topology: Interaction graph metrics including edge density, max/average node degree, sampled betweenness centrality, graph diameter, average path length, and approximate treewidth.

Derived Ratios: Parallelism (gates per depth), entanglement ratio (2q/total), Clifford gate density, and average qubit span for two-qubit operations.

Operational Context: Target fidelity (fixed at 0.75), simulator backend (CPU/GPU), and numerical precision (Single/Double).

Modeling Methodology

Specialist Ensemble

The system employs a routing logic that dispatches circuits to specialist models optimized for specific qubit regimes:

Small Specialist: Optimized for circuits with $N \le 20$ qubits.

Large Specialist: Optimized for circuits with $N \ge 100$ qubits.

Architecture: Dynamic ResNet

Models are built using a Residual Neural Network architecture optimized for tabular data. It features linear embeddings with Layer Normalization and GELU activation, followed by residual blocks to facilitate the learning of high-dimensional interactions.

Feature Augmentation via DDIM Inversion

To improve runtime prediction on complex topologies, the pipeline uses Tabular Diffusion:

A diffusion model is trained to learn the distribution of circuit features.

During inference, the deterministic DDIM Inversion maps raw features to a latent noise representation.

The latent vector is concatenated with raw features, providing the regressor with a linearized view of the circuit's structural manifold.

Validation Protocol

A rigorous validation approach was used to ensure generalizability:

5-Fold Cross-Validation: Training and evaluation were performed across five distinct data splits.

Leakage Prevention: The runtime model is strictly independent; it does not use the threshold (true or predicted) as an input feature, ensuring robust performance on unseen data.

Performance Metrics: Evaluated using exact threshold accuracy and symmetric ratio scores for runtime accuracy.

Known Limitations

Filename Conventions: The script expects QASM files to match the identifiers provided in the JSON input. Mismatched naming conventions may lead to extraction failures.

Data Extrapolation: While the specialists are highly accurate within their trained qubit ranges, performance on circuits exceeding 200 qubits may vary as they lie at the edge of the training distribution.