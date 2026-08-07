"""
noise_analysis.py

Feature 5 -- Noise Analysis.

Runs the same QAOA circuit against a noisy backend multiple times
(different random seeds -> different initial points, same circuit),
collects the objective from each run, and reports:

    Best objective
    Average objective
    Standard deviation

...as a stand-in for "hardware noise -> objective distribution":
run-to-run spread here mixes both optimizer variance (different
starting points can converge to different local optima) and
sampling/shot noise, which is the practical noise profile you'd see
running the same circuit repeatedly on real hardware.

Requires Qiskit + this project's qaoa_solver.py / hardware_solver.py
-- not installed in this sandbox, so this script has not been
executed here.
"""

import csv
import os

import numpy as np

from qaoa_solver import prepare_quantum_problem, QAOAConfig, Timer
from problem_analyzer import analyze_problem, select_qaoa_parameters
from hardware_solver import get_small_test_backend, run_qaoa_hardware
from solution_decoder import decode_solution
from qubo_energy import compute_qubo_energy
from config import NOISE_ANALYSIS_RUNS


# ==========================================================
# Repeated Runs
# ==========================================================

def run_noise_analysis(sequence, num_runs=NOISE_ANALYSIS_RUNS,
                        hardware_backend=None, shots=1024, base_seed=100):
    """
    Run QAOA against a noisy backend `num_runs` times.

    Returns
    -------
    dict with keys:
        runs : list of per-run dicts (seed, objective, bitstring, runtime)
        best_objective, average_objective, std_objective
    """

    config = QAOAConfig()

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    Q = problem["matrix"]

    if hardware_backend is None:
        hardware_backend = get_small_test_backend(
            num_qubits=problem["num_variables"] + 2
        )

    runs = []

    for run_idx in range(num_runs):

        seed = base_seed + run_idx

        print(f"--- Noise Run {run_idx + 1}/{num_runs} (seed={seed}) ---")

        timer = Timer()
        timer.start()

        hw_run = run_qaoa_hardware(
            problem, hardware_backend,
            reps=adaptive_params["reps"],
            max_iterations=adaptive_params["iterations"],
            optimizer_name=adaptive_params["optimizer"],
            shots=shots, seed=seed,
        )

        timer.stop()

        objective = compute_qubo_energy(hw_run["bitstring"], Q)

        runs.append({

            "run": run_idx + 1,

            "seed": seed,

            "bitstring": hw_run["bitstring"],

            "objective": round(objective, 4),

            "runtime": round(timer.elapsed, 3),

        })

        print(f"Objective: {objective:.4f}   Time: {timer.elapsed:.2f}s")
        print()

    objectives = np.array([r["objective"] for r in runs])

    summary = {

        "runs": runs,

        "best_objective": float(objectives.min()),

        "average_objective": float(objectives.mean()),

        "std_objective": float(objectives.std()),

        "problem": problem,

    }

    return summary


# ==========================================================
# Reporting
# ==========================================================

def print_noise_summary(summary):

    print()
    print("=" * 70)
    print("Noise Analysis Summary")
    print("=" * 70)
    print()

    print(f"{'Run':<6}{'Seed':<8}{'Objective':<14}{'Runtime (s)':<12}")
    print("-" * 70)

    for r in summary["runs"]:
        print(f"{r['run']:<6}{r['seed']:<8}{r['objective']:<14.4f}{r['runtime']:<12.2f}")

    print("-" * 70)
    print()

    print(f"Best Objective     : {summary['best_objective']:.4f}")
    print(f"Average Objective  : {summary['average_objective']:.4f}")
    print(f"Std. Deviation     : {summary['std_objective']:.4f}")
    print()


def plot_objective_distribution(summary, save_path="figures/noise_objective_distribution.png"):
    """
    Histogram of the per-run objectives -- the "Objective
    Distribution" figure. Kept here (rather than in
    visualization.py) since it consumes noise_analysis's own output
    shape directly.
    """

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    objectives = [r["objective"] for r in summary["runs"]]

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.hist(objectives, bins=min(10, len(objectives)), color="#4C72B0",
            edgecolor="black", alpha=0.85)

    ax.axvline(summary["average_objective"], color="black", linestyle="--",
               linewidth=1.5, label=f"Mean = {summary['average_objective']:.2f}")

    ax.set_xlabel("Objective (QUBO Energy)")
    ax.set_ylabel("Number of Runs")
    ax.set_title("Hardware Noise: Objective Distribution")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {save_path}")

    return save_path


def save_noise_csv(summary, path="results/noise_analysis.csv"):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["run", "seed", "objective", "runtime_s"])

        for r in summary["runs"]:
            writer.writerow([r["run"], r["seed"], r["objective"], r["runtime"]])

        writer.writerow([])
        writer.writerow(["best_objective", summary["best_objective"]])
        writer.writerow(["average_objective", summary["average_objective"]])
        writer.writerow(["std_objective", summary["std_objective"]])

    print(f"Saved: {path}")


if __name__ == "__main__":

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    summary = run_noise_analysis(sequence, num_runs=10)

    print_noise_summary(summary)

    plot_objective_distribution(summary)

    save_noise_csv(summary)