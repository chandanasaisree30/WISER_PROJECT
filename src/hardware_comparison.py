"""
hardware_comparison.py

Feature 1 -- Simulator vs. Hardware Comparison Table
Feature 2 -- Compute Hardware Objective via E = x^T Q x

Runs the same RNA-folding QUBO on:
  (a) the exact StatevectorSampler simulator (qaoa_solver.py), and
  (b) a noisy backend -- a local noisy-simulator by default
      (hardware_solver.get_noisy_backend / get_small_test_backend),
      or a REAL IBM backend if you pass one in explicitly.

Requires Qiskit + the project's qaoa_solver.py / hardware_solver.py
(this sandbox does not have Qiskit installed, so this script is
written to match those modules' existing APIs exactly but has not
been executed here -- run it in your own Qiskit environment).

Usage
-----
    python hardware_comparison.py

    # or, to validate against a REAL backend instead of the noisy
    # local simulator (spends real QPU minutes -- see
    # real_hardware_run.py for the confirmation-gated pattern):
    from qiskit_ibm_runtime import QiskitRuntimeService
    from hardware_solver import get_real_backend
    service = QiskitRuntimeService()
    real_backend = get_real_backend(service)
    run_comparison(sequence, hardware_backend=real_backend, shots=4096)
"""

import csv
import os
import time

from qaoa_solver import (
    prepare_quantum_problem,
    QAOAConfig,
    run_qaoa,
    Timer,
)
from problem_analyzer import analyze_problem, select_qaoa_parameters
from hardware_solver import get_small_test_backend, run_qaoa_hardware
from solution_decoder import decode_solution
from qubo_energy import compute_qubo_energy, compare_energies


# ==========================================================
# Run Both Solvers
# ==========================================================

def run_comparison(sequence, hardware_backend=None, shots=4096, seed=42):
    """
    Run the simulator and (noisy/real) hardware solvers on the same
    problem and return everything needed for the comparison table.

    Parameters
    ----------
    hardware_backend : Backend or None
        If None, uses a small fully-connected noisy fake backend
        (hardware_solver.get_small_test_backend) sized to the
        problem -- safe to run freely, no IBM account needed. Pass
        a real backend (hardware_solver.get_real_backend(service))
        to validate against actual IBM hardware instead.

    Returns
    -------
    dict with keys: problem, simulator, hardware
    """

    config = QAOAConfig()

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    Q = problem["matrix"]

    # --------------------------------------------------------
    # Simulator (exact statevector)
    # --------------------------------------------------------

    print("=" * 70)
    print("Running on Simulator (StatevectorSampler)")
    print("=" * 70)

    sim_timer = Timer()
    sim_timer.start()

    sim_result, _ = run_qaoa(problem, config, adaptive_params, seed=seed)

    sim_timer.stop()

    sim_bitstring = sim_result.x.astype(int).tolist()

    sim_objective = compute_qubo_energy(sim_bitstring, Q)

    sim_decoded = decode_solution(sim_bitstring, problem["pairs"], Q)

    simulator_summary = {

        "backend": "Statevector Simulator",

        "bitstring": sim_bitstring,

        "objective": sim_objective,

        "runtime": round(sim_timer.elapsed, 3),

        "shots": None,  # exact simulator -- no shot noise

        "decoded": sim_decoded,

    }

    # --------------------------------------------------------
    # Hardware (noisy sim by default, or a real backend if given)
    # --------------------------------------------------------

    if hardware_backend is None:
        hardware_backend = get_small_test_backend(
            num_qubits=problem["num_variables"] + 2
        )
        backend_label = "Noisy Local Simulator"
    else:
        backend_label = getattr(hardware_backend, "name", str(hardware_backend))

    print()
    print("=" * 70)
    print(f"Running on Hardware ({backend_label})")
    print("=" * 70)

    hw_timer = Timer()
    hw_timer.start()

    hw_run = run_qaoa_hardware(
        problem,
        hardware_backend,
        reps=adaptive_params["reps"],
        max_iterations=adaptive_params["iterations"],
        optimizer_name=adaptive_params["optimizer"],
        shots=shots,
        seed=seed,
    )

    hw_timer.stop()

    hw_bitstring = hw_run["bitstring"]

    # Feature 2: compute the objective directly from the ORIGINAL Q
    # and the measured bitstring, rather than trusting the Ising/
    # offset-converted "objective" hardware_solver reports -- this
    # keeps simulator and hardware objectives on an identical scale.
    hw_objective = compute_qubo_energy(hw_bitstring, Q)

    hw_decoded = decode_solution(hw_bitstring, problem["pairs"], Q)

    hardware_summary = {

        "backend": backend_label,

        "bitstring": hw_bitstring,

        "objective": hw_objective,

        "runtime": round(hw_timer.elapsed, 3),

        "shots": shots,

        "decoded": hw_decoded,

        "counts": hw_run["counts"],

    }

    return {

        "problem": problem,

        "simulator": simulator_summary,

        "hardware": hardware_summary,

    }


# ==========================================================
# Reporting (Feature 1 table + Feature 2 sentence)
# ==========================================================

def print_comparison_table(results):

    sim = results["simulator"]
    hw = results["hardware"]

    sim_stats = sim["decoded"]["statistics"]
    hw_stats = hw["decoded"]["statistics"]

    print()
    print("=" * 90)
    print("Hardware vs. Simulator Comparison")
    print("=" * 90)
    print()

    rows = [
        ("Backend", sim["backend"], hw["backend"]),
        ("Best Objective", f"{sim['objective']:.2f}", f"{hw['objective']:.2f}"),
        ("Selected Pairs", sim_stats["selected_pairs"], hw_stats["selected_pairs"]),
        ("GC Pairs", sim_stats["gc_pairs"], hw_stats["gc_pairs"]),
        ("AU Pairs", sim_stats["au_pairs"], hw_stats["au_pairs"]),
        ("GU Pairs", sim_stats["gu_pairs"], hw_stats["gu_pairs"]),
        ("Runtime (s)", f"{sim['runtime']:.2f}", f"{hw['runtime']:.2f}"),
        ("Shots", sim["shots"] or "N/A (exact)", hw["shots"]),
    ]

    print(f"{'Metric':<20}{'Simulator':<30}{'Hardware':<30}")
    print("-" * 90)

    for label, sim_val, hw_val in rows:
        print(f"{label:<20}{str(sim_val):<30}{str(hw_val):<30}")

    print("-" * 90)
    print()

    # Feature 2: plain-language comparison sentence
    comparison = compare_energies(
        "Simulator", sim["bitstring"],
        "Hardware", hw["bitstring"],
        results["problem"]["matrix"]
    )

    print(comparison["summary"])
    print()

    return comparison


def save_comparison_csv(results, path="results/hardware_comparison.csv"):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    sim = results["simulator"]
    hw = results["hardware"]

    sim_stats = sim["decoded"]["statistics"]
    hw_stats = hw["decoded"]["statistics"]

    with open(path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["metric", "simulator", "hardware"])

        writer.writerow(["backend", sim["backend"], hw["backend"]])
        writer.writerow(["objective", sim["objective"], hw["objective"]])
        writer.writerow(["selected_pairs", sim_stats["selected_pairs"], hw_stats["selected_pairs"]])
        writer.writerow(["gc_pairs", sim_stats["gc_pairs"], hw_stats["gc_pairs"]])
        writer.writerow(["au_pairs", sim_stats["au_pairs"], hw_stats["au_pairs"]])
        writer.writerow(["gu_pairs", sim_stats["gu_pairs"], hw_stats["gu_pairs"]])
        writer.writerow(["runtime_s", sim["runtime"], hw["runtime"]])
        writer.writerow(["shots", sim["shots"], hw["shots"]])

    print(f"Saved: {path}")


if __name__ == "__main__":

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    results = run_comparison(sequence)

    print_comparison_table(results)

    save_comparison_csv(results)