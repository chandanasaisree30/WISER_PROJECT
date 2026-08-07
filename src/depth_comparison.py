"""
depth_comparison.py

Feature 7 -- Compare Different QAOA Depths.

Runs QAOA at several circuit depths (config.DEPTH_SWEEP, default
p = 1, 2, 3) on the exact simulator, holding everything else fixed
(same problem, same optimizer, same iteration budget, same seed),
and compares runtime, final objective, and convergence behavior.

Requires Qiskit + this project's qaoa_solver.py -- not installed
in this sandbox, so this script has not been executed here.
"""

import csv
import os

from qaoa_solver import (
    prepare_quantum_problem,
    QAOAConfig,
    run_qaoa,
    get_optimization_history,
    Timer,
)
from problem_analyzer import analyze_problem, select_qaoa_parameters
from solution_decoder import decode_solution
from qubo_energy import compute_qubo_energy
from config import DEPTH_SWEEP


# ==========================================================
# Sweep
# ==========================================================

def run_depth_sweep(sequence, depths=None, seed=42):
    """
    Run QAOA once per depth in `depths`, keeping the optimizer,
    iteration budget, and seed fixed so depth is the only variable
    that changes between runs.

    Returns
    -------
    list of dict : one entry per depth, each with
        depth, objective, runtime, evaluations, history, dot_bracket
    """

    if depths is None:
        depths = DEPTH_SWEEP

    config = QAOAConfig()

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    Q = problem["matrix"]

    results = []

    for reps in depths:

        print("=" * 70)
        print(f"QAOA Depth p = {reps}")
        print("=" * 70)

        depth_params = {**adaptive_params, "reps": reps}

        timer = Timer()
        timer.start()

        result, _ = run_qaoa(problem, config, depth_params, seed=seed)

        timer.stop()

        history = get_optimization_history()

        bitstring = result.x.astype(int).tolist()

        objective = compute_qubo_energy(bitstring, Q)

        decoded = decode_solution(bitstring, problem["pairs"], Q)

        results.append({

            "depth": reps,

            "objective": round(objective, 4),

            "runtime": round(timer.elapsed, 3),

            "evaluations": len(history),

            "history": history,

            "dot_bracket": decoded["dot_bracket"],

            "selected_pairs": decoded["statistics"]["selected_pairs"],

        })

        print(f"Objective: {objective:.4f}   Runtime: {timer.elapsed:.2f}s   "
              f"Evaluations: {len(history)}")
        print()

    return results


# ==========================================================
# Reporting
# ==========================================================

def print_depth_table(results):

    print()
    print("=" * 90)
    print("QAOA Depth Comparison")
    print("=" * 90)
    print()

    print(f"{'Depth (p)':<12}{'Objective':<14}{'Runtime (s)':<14}"
          f"{'Evaluations':<14}{'Selected Pairs':<16}")
    print("-" * 90)

    for r in results:
        print(
            f"{r['depth']:<12}"
            f"{r['objective']:<14.4f}"
            f"{r['runtime']:<14.2f}"
            f"{r['evaluations']:<14}"
            f"{r['selected_pairs']:<16}"
        )

    print("-" * 90)
    print()

    best = min(results, key=lambda r: r["objective"])

    print(f"Best objective at p = {best['depth']} ({best['objective']:.4f}).")
    print(
        "Deeper circuits (higher p) generally explore a richer variational "
        "landscape and can reach lower objectives, at the cost of more "
        "parameters to optimize (slower convergence per iteration budget) "
        "and, on real hardware, more gates -> more accumulated noise."
    )
    print()


def plot_depth_convergence(results, save_path="figures/qaoa_depth_convergence.png"):

    from visualization import plot_convergence

    histories = [r["history"] for r in results]
    labels = [f"p={r['depth']}" for r in results]

    return plot_convergence(
        histories, labels=labels,
        title="QAOA Convergence by Depth",
        save_path=save_path
    )


def save_depth_csv(results, path="results/depth_comparison.csv"):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["depth", "objective", "runtime_s", "evaluations", "selected_pairs"])

        for r in results:
            writer.writerow([
                r["depth"], r["objective"], r["runtime"],
                r["evaluations"], r["selected_pairs"]
            ])

    print(f"Saved: {path}")


if __name__ == "__main__":

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    results = run_depth_sweep(sequence)

    print_depth_table(results)

    plot_depth_convergence(results)

    save_depth_csv(results)