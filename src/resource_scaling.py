"""
resource_scaling.py

Scaling & Quantum Resource Analysis.

Challenge requirement
----------------------
Report how the quantum resource requirements grow with RNA length:

    RNA Length | Candidate Pairs | Variables | Logical Qubits |
    Circuit Depth | Runtime

interface.py's stages already report all of these numbers for the
ONE sequence you pass on the command line. What was missing was
the "scaling" part -- the same numbers, side by side, for several
different sequence lengths, so growth is visible.

This module runs a small resource PROBE (not a full solve/optimize)
at each length in `config.QUANTUM_SCALING_LENGTHS` and reports:

    length -> candidate pairs -> variables -> logical (physical)
    qubits -> transpiled circuit depth -> runtime

The probe deliberately uses a light, fixed QAOA configuration
(reps=1, ~10 optimizer iterations) purely to measure resource
requirements quickly across several lengths -- it is NOT trying to
find a good solution, so its "runtime" is not comparable to the
fully-converged runtime reported by interface.py's own Predict /
IBM Hardware Result stages for your actual sequence. Only the
*shape* of the growth (how variables/qubits/depth/runtime scale
with length) is the point here.

Only ever uses the free local noisy/fake simulator (get_small_test_
backend) -- never real IBM hardware -- so running this costs no QPU
time regardless of how many lengths are probed.
"""

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

import numpy as np

from candidate_pairs import find_candidate_pairs
from qaoa_solver import prepare_quantum_problem, QAOAConfig, run_qaoa, Timer
from hardware_solver import build_isa_ansatz, get_small_test_backend
from config import QUANTUM_SCALING_LENGTHS, SCALING_SEED


# Wall-clock budget for a single QAOA probe solve. Cross-platform
# (unlike signal.alarm, which doesn't exist on Windows). If a probe
# blows past this -- e.g. because PROBE_MAX_VARIABLES was raised
# back up on a Qiskit/Aer version combo that hits the slow circuit-
# synthesis path described above -- this raises TimeoutError instead
# of hanging indefinitely. The underlying thread may keep running in
# the background until it finishes on its own; Python threads can't
# be force-killed, but the sweep itself will move on / fail clearly.
PROBE_TIMEOUT_SECONDS = 90


def _run_qaoa_with_timeout(problem, config, params, seed, timeout=PROBE_TIMEOUT_SECONDS):
    """
    Run run_qaoa() with a wall-clock timeout so a single slow probe
    can't silently hang the whole scaling sweep. Raises TimeoutError
    if the solve doesn't finish within `timeout` seconds.
    """

    with ThreadPoolExecutor(max_workers=1) as executor:

        future = executor.submit(run_qaoa, problem, config, params, seed)

        try:
            return future.result(timeout=timeout)

        except FutureTimeoutError:
            raise TimeoutError(
                f"QAOA probe did not finish within {timeout}s "
                f"(variables={problem['num_variables']}). This usually "
                f"means the qubit count is hitting a slow circuit-"
                f"synthesis path -- try lowering PROBE_MAX_VARIABLES, "
                f"or check your qiskit/qiskit-aer/qiskit-algorithms "
                f"versions."
            )


# Fixed, deliberately light QAOA settings for the resource probe --
# see module docstring. Real solution quality is not the point here.
PROBE_PARAMS = {"reps": 1, "iterations": 10, "optimizer": "COBYLA"}

BASES = ["A", "U", "G", "C"]

# Hard ceiling on how many variables a single resource probe is
# allowed to use, independent of whatever `max_variables` the
# caller passes in. This project's RNA scoring tends to produce a
# DENSE interaction graph (most candidate pairs interact with most
# others), so the QAOA cost operator at 12+ variables can end up
# with a large number of two-qubit terms. On some Qiskit/Aer
# version combinations, synthesizing/binding that circuit inside
# the classical optimizer's loop has been observed to become
# dramatically slower than the qubit count alone would suggest --
# effectively hanging for tens of minutes on a single probe.
#
# Since this probe only needs to show the *shape* of resource
# growth (not solve anything well), capping it low keeps every
# probe fast and predictable. Raise this only after confirming
# your local Qiskit/qiskit-aer/qiskit-algorithms versions don't
# hit the slow path at the qubit count you want to test.
PROBE_MAX_VARIABLES = 8


# ==========================================================
# Synthetic Sequence Generation
# ==========================================================

def generate_scaling_sequence(length, seed):
    """
    Generate a reproducible pseudo-random RNA sequence of the given
    length. Seeded so repeated runs (and different lengths from the
    same seed) are reproducible -- there's no curated benchmark
    sequence on hand for every exact length, so this mirrors the
    approach already used by config.SCALING_LENGTHS elsewhere in
    this project.
    """

    rng = np.random.default_rng(seed + length)

    return "".join(rng.choice(BASES) for _ in range(length))


# ==========================================================
# Resource Probe (one length)
# ==========================================================

def measure_resources(sequence, max_variables=15, seed=42, label=None):
    """
    Measure candidate pairs, variables, logical/physical qubits,
    transpiled circuit depth, and probe runtime for one sequence.

    Returns
    -------
    dict : {
        label, sequence, length, candidate_pairs, variables,
        qubits, circuit_depth, runtime
    }
    """

    timer = Timer()
    timer.start()

    config = QAOAConfig(max_variables=max_variables)

    problem = prepare_quantum_problem(sequence, config)

    result, _ = _run_qaoa_with_timeout(problem, config, PROBE_PARAMS, seed=seed)

    timer.stop()

    variables = problem["num_variables"]

    backend = get_small_test_backend(num_qubits=variables + 2)

    print(f"Transpiling ({variables} variables -> "
          f"{variables + 2} qubits, optimization_level=1)...")

    transpile_timer = Timer()
    transpile_timer.start()

    # optimization_level=1, not the hardware_solver default of 3:
    # this is a quick resource PROBE, not a final circuit for
    # execution, and level-3's aggressive routing/synthesis can be
    # dramatically slower on a fully-connected 12+ qubit circuit
    # without meaningfully changing the depth/qubit-count story
    # this probe is trying to show.
    isa_ansatz = build_isa_ansatz(
        problem["operator"], PROBE_PARAMS["reps"], backend,
        optimization_level=1,
    )

    transpile_timer.stop()

    print(f"Transpile finished in {transpile_timer.elapsed:.1f}s")

    return {

        "label": label or f"{len(sequence)} nt",

        "sequence": sequence,

        "length": len(sequence),

        "candidate_pairs": len(find_candidate_pairs(sequence)),

        "variables": variables,

        "qubits": isa_ansatz.num_qubits,

        "circuit_depth": isa_ansatz.depth(),

        "runtime": round(timer.elapsed + transpile_timer.elapsed, 3),

    }


# ==========================================================
# Full Sweep
# ==========================================================

def run_scaling_sweep(current_row=None, lengths=None, max_variables=20,
                       seed=None):
    """
    Build the full scaling table: one row per length in `lengths`,
    plus (optionally) `current_row` -- the ACTUAL, already-measured
    numbers for the sequence interface.py was run on (reusing its
    real Predict / IBM Hardware Result stage output rather than
    re-probing it), inserted in length order.

    Parameters
    ----------
    current_row : dict or None
        Same shape as measure_resources()'s return value, built by
        interface.py from its own Predict + IBM Hardware Result
        stages -- see build_current_row() there. If its length
        already appears in `lengths`, the synthetic probe for that
        length is skipped in favor of this real data.

    lengths : list of int or None
        Defaults to config.QUANTUM_SCALING_LENGTHS.

    seed : int or None
        Defaults to config.SCALING_SEED.

    Returns
    -------
    list of dict, sorted by length.
    """

    if lengths is None:
        lengths = QUANTUM_SCALING_LENGTHS

    if seed is None:
        seed = SCALING_SEED

    current_length = current_row["length"] if current_row else None

    rows = [current_row] if current_row else []

    for length in lengths:

        if length == current_length:
            continue

        sequence = generate_scaling_sequence(length, seed)

        print(f"Probing resource usage at {length} nt ...")

        # Cap the PROBE's max_variables independent of whatever the
        # caller's real run used -- larger variable counts push both
        # the transpile step (see measure_resources) AND the QAOA
        # circuit synthesis/solve step into a much slower regime
        # (see PROBE_MAX_VARIABLES above), and this probe only needs
        # to show the growth trend, not match the real run's exact
        # reduction cap.
        probe_max_variables = min(max_variables, PROBE_MAX_VARIABLES)

        rows.append(measure_resources(
            sequence, max_variables=probe_max_variables, seed=seed
        ))

    rows.sort(key=lambda r: r["length"])

    return rows


# ==========================================================
# Reporting
# ==========================================================

def print_scaling_tree(rows):
    """
    Arrow/tree-style report, one block per length:

        12 nt
          |
          v
        4 variables
          |
          v
        6 qubits
          |
          v
        1.891 s
        ------------------------------
    """

    print()
    print("=" * 70)
    print("Scaling & Quantum Resource Analysis")
    print("=" * 70)
    print()

    for row in rows:

        tag = "  (this run)" if row.get("this_run") else ""

        print(f"{row['length']} nt{tag}")
        print("  |")
        print("  v")
        print(f"{row['candidate_pairs']} candidate pairs")
        print("  |")
        print("  v")
        print(f"{row['variables']} variables")
        print("  |")
        print("  v")
        print(f"{row['qubits']} qubits")
        print("  |")
        print("  v")
        print(f"{row['circuit_depth']} circuit depth")
        print("  |")
        print("  v")
        print(f"{row['runtime']} s")
        print("-" * 32)
        print()


def print_scaling_table(rows):
    """
    Compact table version of the same data, for a quick side-by-side
    read of how each metric scales with RNA length.
    """

    print("=" * 90)
    print(f"{'RNA Length':<14}{'Candidate Pairs':<18}{'Variables':<12}"
          f"{'Qubits':<10}{'Circuit Depth':<16}{'Runtime (s)'}")
    print("-" * 90)

    for row in rows:

        tag = " *" if row.get("this_run") else ""

        print(
            f"{str(row['length']) + tag:<14}"
            f"{row['candidate_pairs']:<18}"
            f"{row['variables']:<12}"
            f"{row['qubits']:<10}"
            f"{row['circuit_depth']:<16}"
            f"{row['runtime']}"
        )

    print("-" * 90)
    print("* = your actual sequence/run, reused from the Predict / IBM")
    print("    Hardware Result stages above (not re-probed).")
    print()
    print(
        "Note: probe rows (unmarked) use a fixed, light QAOA config "
        "(reps=1, ~10 iterations) purely to measure resource growth "
        "quickly across lengths -- their runtime is not directly "
        "comparable to your actual sequence's fully-converged runtime "
        "above."
    )
    print()


if __name__ == "__main__":

    rows = run_scaling_sweep()

    print_scaling_tree(rows)

    print_scaling_table(rows)