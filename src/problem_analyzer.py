"""
problem_analyzer.py

Difficulty Estimation + Adaptive Parameter Selection
for the Adaptive RNA QUBO problem.

This module inspects the reduced problem (post ACAMOR
reduction, pre-QAOA) and decides how "hard" it is, then
picks QAOA parameters (reps, iterations) accordingly.

Pipeline position
------------------
RNA -> ACAMOR Reduction -> QUBO -> [problem_analyzer] -> QAOA
"""

import numpy as np


# ==========================================================
# Step 4.1 — Difficulty Estimation
# ==========================================================

def analyze_problem(problem):
    """
    Compute difficulty metrics for a prepared quantum problem.

    Parameters
    ----------
    problem : dict
        Output of qaoa_solver.prepare_quantum_problem().
        Must contain:
            "pairs"  -> list of scored candidate pairs
            "matrix" -> Q, the QUBO matrix (ndarray)

    Returns
    -------
    dict
        {
            "variables": int,
            "density": float,
            "difficulty": "Easy" | "Medium" | "Hard"
        }
    """

    matrix = problem["matrix"]

    n = len(problem["pairs"])

    if matrix.size == 0:
        density = 0.0
    else:
        density = float(np.count_nonzero(matrix) / matrix.size)

    difficulty = classify_difficulty(n, density)

    return {

        "variables": n,

        "density": round(density, 3),

        "difficulty": difficulty

    }


def classify_difficulty(n, density):
    """
    Turn variable count (and, if useful later, density) into
    a coarse difficulty label used for parameter selection.
    """

    if n < 10:
        return "Easy"

    elif n < 20:
        return "Medium"

    else:
        return "Hard"


# ==========================================================
# Step 4.2 — Adaptive Parameter Selection
# ==========================================================

def select_qaoa_parameters(analysis):
    """
    Choose QAOA circuit depth (reps), optimizer iteration
    budget, and optimizer algorithm based on estimated
    problem difficulty.

    Difficulty -> Optimizer mapping (Step 4.3)
    -------------------------------------------
    Easy   -> COBYLA  (fast, precise, cheap problems)
    Medium -> SPSA    (more robust as the landscape grows)
    Hard   -> COBYLA  (more iterations to compensate)

    Parameters
    ----------
    analysis : dict
        Output of analyze_problem().

    Returns
    -------
    dict
        {
            "reps": int,
            "iterations": int,
            "optimizer": "COBYLA" | "SPSA"
        }
    """

    n = analysis["variables"]

    if n < 10:

        reps = 1
        iterations = 50
        optimizer = "COBYLA"

    elif n < 20:

        reps = 2
        iterations = 100
        optimizer = "SPSA"

    else:

        reps = 3
        iterations = 200
        optimizer = "COBYLA"

    return {

        "reps": reps,

        "iterations": iterations,

        "optimizer": optimizer

    }


# ==========================================================
# Step 4.4 (preview) — Print Adaptation Decisions
# ==========================================================

def print_adaptation_summary(analysis, adaptive_params, optimizer_name="COBYLA"):

    print("=" * 50)
    print("Adaptive QAOA Configuration")
    print("=" * 50)
    print()

    print(f"Variables             : {analysis['variables']}")
    print(f"Matrix Density        : {analysis['density']}")
    print(f"Estimated Difficulty  : {analysis['difficulty']}")

    print()
    print("Selected Parameters")
    print()

    print(f"Optimizer   : {optimizer_name}")
    print(f"Repetitions : {adaptive_params['reps']}")
    print(f"Iterations  : {adaptive_params['iterations']}")

    print()


# ==========================================================
# Standalone test
# ==========================================================

if __name__ == "__main__":

    from qaoa_solver import prepare_quantum_problem, QAOAConfig

    sequence = (
        "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"
    )

    config = QAOAConfig()

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    print_adaptation_summary(
        analysis,
        adaptive_params,
        optimizer_name=adaptive_params["optimizer"]
    )