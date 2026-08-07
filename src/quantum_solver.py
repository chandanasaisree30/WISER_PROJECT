"""
quantum_solver.py

Adaptive RNA Quantum Solver

Supports:
1. Classical optimization
2. (Future) QAOA optimization

Pipeline

RNA
 ↓
QUBO
 ↓
Quadratic Program
 ↓
Solver
 ↓
Solution Decoder
 ↓
Report Generator
"""

from quantum_model import build_quadratic_program
from solution_decoder import decode_solution
from report_generator import print_report

from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_algorithms import NumPyMinimumEigensolver


# ==========================================================
# Classical Solver
# ==========================================================

def solve_classically(sequence, max_variables=None):

    qp, scored_pairs, Q = build_quadratic_program(
        sequence,
        max_variables=20
    )

    optimizer = MinimumEigenOptimizer(
        NumPyMinimumEigensolver()
    )

    result = optimizer.solve(qp)

    decoded = decode_solution(
        sequence,
        result.x.astype(int).tolist()
    )

    return {
        "solver": "Classical",
        "result": result,
        "decoded": decoded,
        "Q": Q,
        "pairs": scored_pairs,
    }


# ==========================================================
# Placeholder for QAOA
# ==========================================================

def solve_qaoa(sequence):
    raise NotImplementedError(
        "QAOA implementation will be added next."
    )


# ==========================================================
# Utility
# ==========================================================

def print_solver_summary(solution):

    result = solution["result"]

    print("=" * 60)
    print(solution["solver"], "Optimization")
    print("=" * 60)

    print()

    print("Objective Value")
    print(result.fval)

    print()

    print("Binary Solution")

    binary = result.x.astype(int).tolist()

    print(binary)

    print()

    print("Status")

    print(result.status)

    print()

    print("Decoded RNA Solution")

    print_report(solution["decoded"])


# ==========================================================
# Compare multiple solvers
# ==========================================================

def compare_results(*solutions):

    print()
    print("=" * 80)
    print("Solver Comparison")
    print("=" * 80)

    for solution in solutions:

        decoded = solution["decoded"]

        print()

        print(f"Solver : {solution['solver']}")

        print(
            "Objective :",
            solution["result"].fval
        )

        print(
            "QUBO Energy :",
            decoded["qubo_energy"]
        )

        print(
            "Dot-Bracket :",
            decoded["dot_bracket"]
        )

        print(
            "Selected Pairs :",
            len(decoded["selected_pairs"])
        )

    print("=" * 80)


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    sequence = "AUGCGCUA"

    classical = solve_classically(
        sequence,
        max_variables=20
    )

    print_solver_summary(classical)

    compare_results(classical)