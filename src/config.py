"""
config.py

Central configuration for the Adaptive Multi-Objective
RNA Folding QUBO.
"""

# -------------------------------------------------
# RNA Pair Energies (simplified thermodynamic model)
# -------------------------------------------------

PAIR_ENERGY = {
    "GC": -3,
    "CG": -3,
    "AU": -2,
    "UA": -2,
    "GU": -1,
    "UG": -1,
}

# -------------------------------------------------
# Linear (Diagonal) QUBO Weights
# -------------------------------------------------

SCORING = {
    "energy_weight": 1.0,
    "stem_weight": 0.4,
    "long_pair_weight": 0.2,
    "loop_penalty_weight": 0.15,
    "gc_bonus_weight": 0.5,
}

# -------------------------------------------------
# Quadratic (Off-Diagonal) QUBO Weights
# -------------------------------------------------
INTERACTION = {
    "stem_reward": -3.0,
    "conflict_penalty": 15.0,
    "pseudoknot_penalty": 8.0,
    "independent_weight": 0.0,
}

# ==========================================================
# QAOA Configuration
# ==========================================================

QAOA_CONFIG = {
    "backend": "aer",          # aer / ibm
    "shots": 1024,
    "reps": 1,
    "max_iterations": 20
}

# ==========================================================
# Ablation Study Configuration
# ==========================================================
#
# Each entry describes one ablation run: which SCORING key or
# INTERACTION key to zero out, and a human-readable label used
# in reports. See ablation_study.py.

ABLATIONS = {
    "baseline": {
        "label": "Full Model (baseline)",
        "scoring_overrides": {},
        "interaction_overrides": {},
    },
    "no_gc_bonus": {
        "label": "Without GC Bonus",
        "scoring_overrides": {"gc_bonus_weight": 0.0},
        "interaction_overrides": {},
    },
    "no_loop_reward": {
        "label": "Without Loop Reward (long_pair_bonus)",
        "scoring_overrides": {"long_pair_weight": 0.0},
        "interaction_overrides": {},
    },
    "no_pseudoknot_penalty": {
        "label": "Without Pseudoknot Penalty",
        "scoring_overrides": {},
        "interaction_overrides": {"pseudoknot_penalty": 0.0},
    },
}

# ==========================================================
# Resource Scaling Test Sequences
# ==========================================================
#
# Approximate lengths used for the scaling study. Real RNA
# sequences are used where convenient; longer ones are randomly
# generated (seeded, so results are reproducible) since curated
# benchmark sequences of every exact length aren't on hand.

SCALING_LENGTHS = [20, 40, 60, 80]
SCALING_SEED = 7

# Lengths used specifically by resource_scaling.py's
# run_quantum_scaling_analysis() / build_final_scaling_report() --
# the deliverable "RNA Length | Candidate Pairs | Variables |
# Logical Qubits | Circuit Depth | Runtime" table. Kept separate
# from SCALING_LENGTHS (the classical, Qiskit-free sweep above)
# since each QAOA run here is much more expensive, so this list
# is shorter.
QUANTUM_SCALING_LENGTHS = [10, 20, 30, 40]

# ==========================================================
# Noise Analysis Configuration
# ==========================================================

NOISE_ANALYSIS_RUNS = 10

# ==========================================================
# QAOA Depth Sweep
# ==========================================================

DEPTH_SWEEP = [1, 2, 3]