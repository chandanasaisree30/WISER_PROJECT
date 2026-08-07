"""
quantum_model.py

Convert the Adaptive RNA QUBO matrix into a
Qiskit QuadraticProgram.

Pipeline

RNA
 ↓
Adaptive Problem Reduction (optional)
 ↓
QUBO Matrix
 ↓
QuadraticProgram
 ↓
Classical / QAOA
"""

from qiskit_optimization import QuadraticProgram

from qubo_builder import build_qubo
from problem_reducer import reduce_problem


def build_quadratic_program(sequence, max_variables=None, scoring_weights=None, interaction_weights=None):
    """
    Build a Qiskit QuadraticProgram from the RNA QUBO.

    Parameters
    ----------
    sequence : str

    max_variables : int or None
        If provided, reduce the optimization problem
        before constructing the QUBO.

    scoring_weights, interaction_weights : dict or None
        Overrides for config.SCORING / config.INTERACTION. Only
        honored when max_variables is None -- problem_reducer's
        greedy reduction is not weight-override-aware, so ablation
        runs should call this with max_variables=None (or pre-reduce
        the candidate set themselves). See ablation_study.py.

    Returns
    -------
    qp : QuadraticProgram

    scored_pairs : list

    Q : ndarray
    """

    # -----------------------------------------
    # Build QUBO
    # -----------------------------------------

    if max_variables is None:

        Q, scored_pairs = build_qubo(
            sequence,
            scoring_weights=scoring_weights,
            interaction_weights=interaction_weights
        )

    else:

        reduced_pairs = reduce_problem(
            sequence,
            max_variables
        )

        Q, scored_pairs = build_qubo(
            sequence,
            reduced_pairs
        )

    # -----------------------------------------
    # Create Quadratic Program
    # -----------------------------------------

    qp = QuadraticProgram("Adaptive_RNA_Folding")

    n = len(scored_pairs)

    # -----------------------------------------
    # Binary Variables
    # -----------------------------------------

    for i in range(n):
        qp.binary_var(name=f"x{i}")

    # -----------------------------------------
    # Linear Terms
    # -----------------------------------------

    linear = {}

    for i in range(n):
        linear[f"x{i}"] = float(Q[i, i])

    # -----------------------------------------
    # Quadratic Terms
    # -----------------------------------------

    quadratic = {}

    for i in range(n):

        for j in range(i + 1, n):

            if abs(Q[i, j]) > 1e-12:

                quadratic[(f"x{i}", f"x{j}")] = float(Q[i, j])

    # -----------------------------------------
    # Objective
    # -----------------------------------------

    qp.minimize(

        linear=linear,

        quadratic=quadratic

    )

    return qp, scored_pairs, Q


def print_model_summary(qp, scored_pairs, Q):

    print("=" * 60)
    print("Adaptive RNA Quantum Model")
    print("=" * 60)
    print()

    print("Variables :", len(scored_pairs))
    print("Matrix Size :", Q.shape)
    print()

    print("Quadratic Program")
    print("-" * 30)
    print(qp)
    print()

    print("Model Statistics")
    print("-" * 30)

    print("Binary Variables :", qp.get_num_binary_vars())
    print("Linear Terms     :", len(qp.objective.linear.to_dict()))
    print("Quadratic Terms  :", len(qp.objective.quadratic.to_dict()))

    print("=" * 60)


if __name__ == "__main__":

    sequence = (
        "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"
    )

    qp, scored_pairs, Q = build_quadratic_program(
        sequence,
        max_variables=20
    )

    print_model_summary(
        qp,
        scored_pairs,
        Q
    )