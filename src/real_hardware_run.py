"""
real_hardware_run.py

Run the RNA-folding QAOA solution on REAL IBM Quantum hardware.

Budget-conscious by design: the free Open Plan gives ~10 minutes of
QPU runtime per 28-day window, and a single COBYLA optimization loop
(30+ circuit evaluations, each a separate job) will eat through that
in one run. So this script does NOT re-run the classical optimization
on hardware.

Instead it:
  1. Converges QAOA parameters on the noisy simulator (free, unlimited)
  2. Connects to a real backend
  3. Spends ONE short sampling job on real hardware at those converged
     parameters, via run_final_hardware_validation()

Prerequisites
-------------
You must have already run, once, in a plain interactive shell
(never in a committed file):

    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(
        channel="ibm_quantum_platform",   # or "ibm_quantum" for legacy accounts
        token="...",
        instance="...",                   # CRN or instance name, if applicable
        overwrite=True,
    )

This script assumes that has already happened and reads credentials
from ~/.qiskit/qiskit-ibm-runtime.json automatically -- no token
appears anywhere in this file.

Reporting
---------
Since this script already produces BOTH a simulator result (Phase A)
and a real-hardware result (Phase B) on the exact same problem, it
also builds the Simulator vs. Hardware comparison table, computes
both objectives directly from the QUBO matrix (E = x^T Q x, see
qubo_energy.py), and saves the comparison CSV + bitstring histogram
+ RNA structure figures -- see run_report() below.
"""

import csv
import os
import time

from qiskit_ibm_runtime import QiskitRuntimeService

from qaoa_solver import prepare_quantum_problem, QAOAConfig
from problem_analyzer import (
    analyze_problem,
    select_qaoa_parameters,
    print_adaptation_summary,
)
from solution_decoder import decode_solution
from qubo_energy import compute_qubo_energy, compare_energies, print_energy_comparison
from visualization import plot_bitstring_histogram, plot_rna_structure

from hardware_solver import (
    get_noisy_backend,
    get_small_test_backend,
    run_qaoa_hardware,
    get_real_backend,
    run_final_hardware_validation,
)


# ==========================================================
# Comparison Table (Feature 1) + Objective Diff (Feature 2)
# ==========================================================

def print_comparison_table(problem, sim_result, sim_decoded, sim_runtime,
                            hw_result, hw_decoded, hw_runtime, real_backend):

    Q = problem["matrix"]

    sim_objective = compute_qubo_energy(sim_result["bitstring"], Q)
    hw_objective = compute_qubo_energy(hw_result["bitstring"], Q)

    sim_stats = sim_decoded["statistics"]
    hw_stats = hw_decoded["statistics"]

    print()
    print("=" * 90)
    print("Simulator vs. Hardware Comparison")
    print("=" * 90)
    print()

    rows = [
        ("Backend", "Noisy Local Simulator", real_backend.name),
        ("Best Objective", f"{sim_objective:.2f}", f"{hw_objective:.2f}"),
        ("Selected Pairs", sim_stats["selected_pairs"], hw_stats["selected_pairs"]),
        ("GC Pairs", sim_stats["gc_pairs"], hw_stats["gc_pairs"]),
        ("AU Pairs", sim_stats["au_pairs"], hw_stats["au_pairs"]),
        ("GU Pairs", sim_stats["gu_pairs"], hw_stats["gu_pairs"]),
        ("Runtime (s)", f"{sim_runtime:.2f}", f"{hw_runtime:.2f}"),
        ("Shots", sim_result.get("counts") and sum(sim_result["counts"].values()) or "N/A", 4096),
    ]

    print(f"{'Metric':<20}{'Simulator':<30}{'Hardware':<30}")
    print("-" * 90)

    for label, sim_val, hw_val in rows:
        print(f"{label:<20}{str(sim_val):<30}{str(hw_val):<30}")

    print("-" * 90)
    print()

    comparison = compare_energies(
        "Simulator", sim_result["bitstring"],
        "Hardware", hw_result["bitstring"],
        Q
    )

    print_energy_comparison(comparison)

    return sim_objective, hw_objective, comparison


def save_comparison_csv(sim_objective, sim_decoded, sim_runtime,
                         hw_objective, hw_decoded, hw_runtime, real_backend,
                         path="results/real_hardware_comparison.csv"):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    sim_stats = sim_decoded["statistics"]
    hw_stats = hw_decoded["statistics"]

    with open(path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["metric", "simulator", real_backend.name])
        writer.writerow(["objective", sim_objective, hw_objective])
        writer.writerow(["selected_pairs", sim_stats["selected_pairs"], hw_stats["selected_pairs"]])
        writer.writerow(["gc_pairs", sim_stats["gc_pairs"], hw_stats["gc_pairs"]])
        writer.writerow(["au_pairs", sim_stats["au_pairs"], hw_stats["au_pairs"]])
        writer.writerow(["gu_pairs", sim_stats["gu_pairs"], hw_stats["gu_pairs"]])
        writer.writerow(["runtime_s", sim_runtime, hw_runtime])
        writer.writerow(["dot_bracket", sim_decoded["dot_bracket"], hw_decoded["dot_bracket"]])

    print(f"Saved: {path}")


def main():

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    config = QAOAConfig()

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    print_adaptation_summary(
        analysis,
        adaptive_params,
        optimizer_name=adaptive_params["optimizer"],
    )

    # --------------------------------------------------------
    # Phase A -- converge parameters on the (free) noisy sim
    # --------------------------------------------------------

    print("=" * 70)
    print("Phase A: Converging parameters on noisy simulator (free)")
    print("=" * 70)
    print()

    sim_backend = get_small_test_backend(
        num_qubits=problem["num_variables"] + 2
    )
    # Swap the line above for:
    #   sim_backend = get_noisy_backend("fake_sherbrooke")
    # if you want to converge against a topology closer to the real
    # device you'll validate on below -- slower, but the routing
    # overhead will better match what hardware actually sees.

    phase_a_start = time.perf_counter()

    sim_result = run_qaoa_hardware(
        problem,
        sim_backend,
        reps=adaptive_params["reps"],
        max_iterations=adaptive_params["iterations"],
        optimizer_name=adaptive_params["optimizer"],
    )

    sim_runtime = time.perf_counter() - phase_a_start

    print("Converged objective (sim):", sim_result["objective"])
    print("Converged params          :", sim_result["optimized_params"])
    print()

    # --------------------------------------------------------
    # Phase B -- ONE validation job on real hardware
    # --------------------------------------------------------

    print("=" * 70)
    print("Phase B: Connecting to IBM Quantum")
    print("=" * 70)
    print()

    service = QiskitRuntimeService()

    real_backend = get_real_backend(service)  # least busy operational QPU

    print(f"Selected real backend: {real_backend.name}")
    print(f"Qubits available      : {real_backend.num_qubits}")
    print()

    confirm = input(
        f"About to submit ONE sampling job (shots=4096) to "
        f"'{real_backend.name}'. This spends real QPU minutes. "
        f"Continue? [y/N] "
    )

    if confirm.strip().lower() != "y":
        print("Aborted -- no job submitted.")
        return

    phase_b_start = time.perf_counter()

    hw_result = run_final_hardware_validation(
        problem,
        optimized_params=sim_result["optimized_params"],
        backend=real_backend,
        shots=4096,
    )

    hw_runtime = time.perf_counter() - phase_b_start

    print()
    print("=" * 70)
    print("Real Hardware Result")
    print("=" * 70)
    print()

    hw_decoded = decode_solution(hw_result["bitstring"], problem["pairs"], problem["matrix"])

    print("Bitstring   :", hw_result["bitstring"])
    print("Dot-Bracket :", hw_decoded["dot_bracket"])
    print()

    for key, value in hw_decoded["statistics"].items():
        print(f"{key:<20}: {value}")

    # --------------------------------------------------------
    # Feature 1 + 2 -- Simulator vs. Hardware comparison
    # --------------------------------------------------------

    sim_decoded = decode_solution(sim_result["bitstring"], problem["pairs"], problem["matrix"])

    sim_objective, hw_objective, energy_comparison = print_comparison_table(
        problem, sim_result, sim_decoded, sim_runtime,
        hw_result, hw_decoded, hw_runtime, real_backend
    )

    save_comparison_csv(
        sim_objective, sim_decoded, sim_runtime,
        hw_objective, hw_decoded, hw_runtime, real_backend
    )

    # --------------------------------------------------------
    # Feature 6 -- Visualization
    # --------------------------------------------------------

    plot_bitstring_histogram(
        hw_result["counts"],
        title=f"Bitstring Distribution ({real_backend.name})",
        save_path="figures/real_hardware_bitstring_histogram.png"
    )

    plot_rna_structure(
        sequence, hw_decoded["dot_bracket"],
        title=f"RNA Structure -- {real_backend.name}",
        save_path="figures/real_hardware_rna_structure.png"
    )


if __name__ == "__main__":
    main()