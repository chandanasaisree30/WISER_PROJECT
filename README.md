# WISER_PROJECT
ModernaChallenge
# Adaptive Quantum RNA Folding using QAOA

An adaptive quantum optimization framework for RNA secondary-structure prediction using **QUBO formulation, QAOA, and IBM Quantum hardware**, with classical validation against **ViennaRNA**.

---

## Overview

RNA secondary-structure prediction is a combinatorial optimization problem in which an RNA sequence must be mapped to a physically plausible folding pattern.

This project investigates a hybrid quantum-classical approach for RNA folding. The RNA folding problem is transformed into a reduced binary optimization problem and then solved using the **Quantum Approximate Optimization Algorithm (QAOA)**.

The implementation combines:

* Candidate base-pair generation
* Pair-feature scoring
* Interaction-graph construction
* Adaptive problem reduction
* Multi-objective QUBO construction
* QAOA optimization
* Classical simulation
* IBM Quantum hardware execution
* ViennaRNA comparison
* Noise and depth analysis
* Resource/scaling analysis

The project was developed as part of the **WISER Global Quantum+AI Program 2026**, addressing the WISER × Moderna challenge on optimization of mRNA secondary-structure prediction using quantum computing.

---

## Problem Statement

Given an RNA sequence containing the nucleotides `A`, `U`, `C`, and `G`, the objective is to identify a low-energy secondary structure.

Classical RNA folding tools such as ViennaRNA use thermodynamic models and dynamic-programming-based methods to identify Minimum Free Energy (MFE) structures.

The quantum-computing formulation instead represents candidate base-pair decisions as binary variables and converts the resulting optimization problem into a QUBO suitable for quantum optimization.

The WISER challenge specifically asks participants to investigate quantum or quantum-inspired approaches, compare candidate structures with ViennaRNA reference structures, and analyze how quantum resources scale with RNA sequence length.

---

## Proposed Approach

The overall workflow is:

```text
RNA Sequence
     │
     ▼
Candidate Pair Generation
     │
     ▼
Pair Feature Extraction
     │
     ▼
Interaction Graph
     │
     ▼
Adaptive Problem Reduction
     │
     ▼
Multi-Objective QUBO
     │
     ▼
QAOA
     │
     ├──────────────► Classical Simulation
     │
     └──────────────► IBM Quantum Hardware
     │
     ▼
Solution Decoding
     │
     ▼
RNA Secondary Structure
     │
     ├──────────────► QUBO Energy
     │
     ├──────────────► ViennaRNA Comparison
     │
     └──────────────► Scaling / Resource Analysis
```

### 1. Candidate Pair Generation

Potential nucleotide base pairs are generated from the input RNA sequence.

Candidate interactions are scored using sequence-dependent pair features and structural considerations.

### 2. Adaptive Problem Reduction

The complete candidate-pair space can become large as sequence length increases.

The implementation therefore performs adaptive reduction before constructing the quantum optimization problem. The reduction uses candidate scores and interaction information to retain a manageable subset of relevant decisions.

### 3. Multi-Objective QUBO

The selected candidate pairs are represented using binary decision variables.

The QUBO incorporates multiple objectives and penalties related to the RNA folding problem, allowing the classical structural information to be translated into a binary optimization model.

### 4. QAOA

The resulting QUBO is converted into a quadratic program and solved using QAOA.

The implementation supports simulator-based optimization and hardware-oriented execution.

### 5. Solution Decoding

The optimized binary solution is decoded back into selected base pairs and then represented as RNA secondary structure in dot-bracket notation.

### 6. Classical Validation

The resulting structure is evaluated and compared with ViennaRNA reference results.

The WISER challenge recommends evaluating candidate structures using metrics such as energy gap from the MFE structure, accuracy, and runtime.

---

## Key Features

* Adaptive candidate-pair reduction
* Binary RNA folding representation
* QUBO-based optimization
* Multi-objective scoring
* QAOA-based optimization
* Aer/noisy simulation support
* IBM Quantum hardware execution
* ViennaRNA MFE comparison
* QAOA depth analysis
* Hardware comparison
* Noise analysis
* Ablation studies
* Resource scaling experiments
* RNA structure visualization
* CSV-based experimental result storage

---

## Technologies

| Technology          | Purpose                         |
| ------------------- | ------------------------------- |
| Python              | Implementation                  |
| Qiskit              | Quantum circuit development     |
| Qiskit Aer          | Quantum simulation              |
| Qiskit Algorithms   | QAOA and optimization           |
| Qiskit Optimization | Quadratic programming and QUBO  |
| Qiskit IBM Runtime  | IBM Quantum hardware execution  |
| ViennaRNA           | Classical RNA folding benchmark |
| NumPy               | Numerical computation           |
| SciPy               | Sparse numerical operations     |
| NetworkX            | Interaction graph               |
| Matplotlib          | Visualization                   |
| Docplex             | Optimization-model support      |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/chandanasaisree30/WISER_PROJECT.git
cd WISER_PROJECT
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Requirements

The main dependencies are:

```text
numpy
scipy
matplotlib
networkx

qiskit
qiskit-aer
qiskit-algorithms
qiskit-optimization
qiskit-ibm-runtime

docplex
ViennaRNA
```

Exact versions are specified in `requirements.txt`.

---

## Running the Project

The main command-line interface is:

```bash
python src/interface.py <RNA_SEQUENCE>
```

Example:

```bash
python src/interface.py AUGCGCUAGCUA
```

The interface performs the RNA folding workflow and reports the resulting optimization and structural information.

---

## Running with Real IBM Quantum Hardware

Real-hardware execution is supported through IBM Quantum Runtime.

The hardware execution is designed to avoid repeatedly performing the expensive classical optimization on the QPU.

The workflow is:

```text
QAOA parameter optimization
        │
        ▼
Noisy simulator
        │
        ▼
Converged parameters
        │
        ▼
IBM Quantum hardware
        │
        ▼
Final sampling / validation
```

Before using real hardware, configure your own IBM Quantum account locally.

For example, IBM Runtime credentials can be saved using:

```python
from qiskit_ibm_runtime import QiskitRuntimeService

QiskitRuntimeService.save_account(
    channel="ibm_quantum_platform",
    token="YOUR_TOKEN",
    instance="YOUR_INSTANCE",
    overwrite=True
)
```

**Never commit IBM Quantum credentials to GitHub.**

Credential files such as:

```text
src/credentials.py
```

are intentionally excluded through `.gitignore`.

The repository therefore contains only the code required to perform the hardware workflow; users must configure their own IBM Quantum credentials.

---

## Example Hardware Command

For real-hardware execution:

```bash
python src/interface.py AUGCGCUAGCUA --real
```

Scaling experiments can be executed using:

```bash
python src/interface.py AUGCGCUAGCUA --real --scaling-lengths 10 20 30
```

The exact available hardware backend depends on IBM Quantum account access and backend availability.

---

## Project Structure

```text
WISER_PROJECT/
│
├── .gitignore
├── requirements.txt
├── WISER_PROJECT_REPORT.docx
│
├── figures/
│   ├── real_hardware_bitstring_histogram.png
│   └── real_hardware_rna_structure.svg
│
├── results/
│   ├── benchmark_results.csv
│   ├── real_hardware_comparison.csv
│   └── resource_scaling.csv
│
└── src/
    ├── ablation_study.py
    ├── benchmark.py
    ├── candidate_pairs.py
    ├── config.py
    ├── depth_comparison.py
    ├── hardware_comparison.py
    ├── hardware_solver.py
    ├── interaction_graph.py
    ├── interface.py
    ├── noise_analysis.py
    ├── pair_features.py
    ├── problem_analyzer.py
    ├── problem_reducer.py
    ├── qaoa_solver.py
    ├── quantum_model.py
    ├── quantum_solver.py
    ├── qubo_builder.py
    ├── qubo_energy.py
    ├── real_hardware_run.py
    ├── report_generator.py
    ├── resource_scaling.py
    ├── scoring.py
    ├── solution_decoder.py
    ├── test.py
    ├── test_qiskit.py
    ├── vienna_comparison.py
    └── visualization.py
```

---

## Important Source Modules

### `candidate_pairs.py`

Generates candidate nucleotide interactions for the folding problem.

### `pair_features.py`

Extracts features used to score candidate base pairs.

### `scoring.py`

Computes candidate-pair scores used by the optimization pipeline.

### `interaction_graph.py`

Builds the interaction representation used during problem reduction and QUBO construction.

### `problem_reducer.py`

Performs adaptive reduction of the candidate problem before quantum optimization.

### `qubo_builder.py`

Constructs the binary quadratic optimization model.

### `quantum_model.py`

Converts the reduced folding formulation into a quadratic program.

### `qaoa_solver.py`

Runs the QAOA-based optimization workflow.

### `hardware_solver.py`

Provides the quantum simulation and IBM Quantum hardware execution components.

### `solution_decoder.py`

Converts the optimized binary solution into selected RNA base pairs and structural representation.

### `vienna_comparison.py`

Compares the quantum-derived structure against ViennaRNA results.

### `resource_scaling.py`

Measures how the optimization problem and quantum resources change with RNA sequence length.

### `visualization.py`

Produces visual representations of the obtained RNA structures and optimization results.

---

## Experimental Results

The repository includes experimental outputs under:

```text
results/
```

### Benchmark Results

```text
results/benchmark_results.csv
```

Contains benchmark measurements produced during the experimental evaluation.

### Real Hardware Comparison

```text
results/real_hardware_comparison.csv
```

Contains simulator-versus-hardware comparison results.

### Resource Scaling

```text
results/resource_scaling.csv
```

Contains scaling measurements for different RNA sequence lengths.

The WISER challenge specifically requires analysis of variables such as qubit count, circuit depth, runtime, and practical quantum-resource limitations.

---

## Visual Results

Generated figures are available in:

```text
figures/
```

### Real Hardware Bitstring Histogram

![Real Hardware Bitstring Histogram](figures/real_hardware_bitstring_histogram.png)

### RNA Structure from Hardware Execution

![RNA Structure](figures/real_hardware_rna_structure.svg)

---

## ViennaRNA Benchmark

ViennaRNA is used as the classical reference for RNA secondary-structure prediction.

The benchmark workflow is:

```text
RNA Sequence
     │
     ├──────────────► Quantum/QAOA Pipeline
     │                         │
     │                         ▼
     │                  Candidate Structure
     │
     └──────────────► ViennaRNA
                               │
                               ▼
                         MFE Structure
```

The quantum-derived structure can then be evaluated against the ViennaRNA reference using structural and energy-based metrics.

The WISER challenge identifies ViennaRNA as an appropriate classical benchmark and recommends comparing candidate structures with the reference MFE structure.

---

## Scaling Analysis

The project evaluates how the optimization pipeline changes as RNA sequence length increases.

The analysis considers:

* Number of candidate pairs
* Number of optimization variables
* Qubit requirements
* Circuit depth
* Runtime
* Hardware feasibility
* Practical limitations

The purpose is not only to obtain a solution for a small sequence, but also to understand the resource requirements of applying the approach to larger RNA sequences.

---

## Reproducibility

To reproduce the simulator experiments:

```bash
git clone https://github.com/chandanasaisree30/WISER_PROJECT.git
cd WISER_PROJECT

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

python src/interface.py AUGCGCUAGCUA
```

For IBM Quantum hardware experiments, users must additionally configure their own IBM Quantum Runtime account.

No IBM Quantum credentials are included in this repository.

---

## Limitations

This implementation focuses on small RNA sequences and near-term quantum optimization.

Important limitations include:

* Qubit requirements increase with problem size.
* QAOA circuit depth affects execution cost and noise sensitivity.
* Current quantum hardware introduces sampling and hardware noise.
* The candidate-space reduction is necessary to keep the optimization problem manageable.
* The approach is intended as an investigation of quantum optimization for RNA folding rather than a replacement for mature classical RNA-folding software.

The WISER challenge itself notes that the objective is not necessarily to outperform classical methods, but to reproduce benchmark structures for small sequences and investigate quantum-resource scaling.

---

## Project Report

The complete technical report is available in:

```text
WISER_PROJECT_REPORT.docx
```

The report covers:

1. Abstract
2. Introduction
3. Background
4. Problem Statement
5. Proposed Method
6. Implementation
7. IBM Quantum Hardware Execution
8. Experimental Results
9. ViennaRNA Comparison
10. Scaling & Resource Analysis
11. Discussion
12. Future Work
13. Conclusion
14. References

---

## Future Work

Potential extensions include:

* Larger RNA sequences
* Improved candidate-pair reduction
* Alternative quantum encodings
* Deeper QAOA circuits
* Improved noise mitigation
* Pseudoknot-aware formulations
* More extensive hardware benchmarking
* Comparison with additional classical RNA-folding methods

The WISER challenge also identifies pseudoknot-aware formulations, alternative encodings, and noise-aware evaluation as possible advanced directions.

---

## Challenge Context

This project was developed for the **WISER Global Quantum+AI Program 2026 — WISER × Moderna Quantum Challenge**.

Challenge theme:

**Optimization of mRNA Secondary Structure Prediction Using Quantum Computing**

The challenge asks participants to formulate RNA secondary-structure prediction as an optimization problem, implement a quantum or quantum-inspired method, compare results with ViennaRNA, and analyze scaling and quantum-resource requirements.

---

## License

This repository is provided for educational and research purposes as part of the WISER Quantum+AI Program 2026 project submission.
