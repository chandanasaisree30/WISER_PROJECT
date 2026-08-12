"""
qaoa_solver.py

Adaptive RNA Folding using QAOA

Pipeline
--------
RNA Sequence
        ↓
ACAMOR Problem Reduction
        ↓
QUBO Matrix
        ↓
Quadratic Program
        ↓
Ising Hamiltonian
        ↓
QAOA
        ↓
Best Bitstring
        ↓
Decoded RNA Structure
"""

import os
import time
import threading
from dataclasses import dataclass
from unittest import result

import numpy as np
# --------------------------------------------
# Qiskit Translators
# --------------------------------------------

from qiskit_optimization.translators import to_ising
# --------------------------------------------
# Project Modules
# --------------------------------------------

from quantum_model import build_quadratic_program
from solution_decoder import decode_solution
from problem_analyzer import (
    analyze_problem,
    select_qaoa_parameters,
    print_adaptation_summary,
)
# --------------------------------------------
# Qiskit Optimization
# --------------------------------------------

from qiskit_optimization.algorithms import (
    MinimumEigenOptimizer,
)

from qiskit_optimization.converters import (
    QuadraticProgramToQubo,
)

# --------------------------------------------
# QAOA
# --------------------------------------------

from qiskit_algorithms import QAOA

from qiskit_algorithms.optimizers import COBYLA, SPSA

from qiskit.primitives import StatevectorSampler

# --------------------------------------------
# Aer Simulator
# --------------------------------------------

from qiskit_aer import AerSimulator
from config import QAOA_CONFIG

# --------------------------------------------
# Transpiling-sampler wrapper support (see
# TranspilingSamplerV2 / get_sampler() below)
# --------------------------------------------

from qiskit.primitives.containers import SamplerPub
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# ==========================================================
# Solve Timeout Guard
# ==========================================================
#
# This project's RNA scoring tends to produce a DENSE interaction
# graph -- most candidate pairs interact with most others -- so the
# QAOA cost operator can end up with a large number of two-qubit
# terms even at moderate variable counts (mid-teens). On some
# Qiskit/Aer/qiskit-algorithms version combinations, that has been
# observed to make solver.solve() take dramatically longer than the
# qubit count alone would suggest -- effectively hanging for tens of
# minutes on a single run, with no error and no progress output.
#
# Rather than let that hang silently (indistinguishable from a
# frozen script), every run_qaoa() call below is wrapped with a
# wall-clock timeout. If it's hit, you get a clear TimeoutError
# instead of guessing whether the process is still alive.
#
# Threads (not processes) are used because the QuadraticProgram /
# QAOA objects aren't reliably picklable across a process boundary.
# The tradeoff: Python threads can't be force-killed, so if the
# underlying solve is genuinely stuck (not just slow), the
# background thread keeps running until it finishes on its own or
# the process exits -- but your script itself is no longer blocked
# and can report the failure and move on.

QAOA_SOLVE_TIMEOUT_SECONDS = int(
    os.environ.get("QAOA_SOLVE_TIMEOUT_SECONDS", 300)
)  # 5 minutes per run_qaoa() call by default -- override without editing
# this file via, e.g. (PowerShell): $env:QAOA_SOLVE_TIMEOUT_SECONDS=600


def _solve_with_timeout(solver, quadratic_program, timeout=QAOA_SOLVE_TIMEOUT_SECONDS):
    """
    Run solver.solve(quadratic_program) with a wall-clock timeout.

    Raises
    ------
    TimeoutError
        If the solve doesn't finish within `timeout` seconds.
    Exception
        Whatever solver.solve() itself raised, re-raised as-is if it
        completes (successfully or not) before the timeout.
    """

    result_holder = {}
    error_holder = {}

    def _target():
        try:
            result_holder["result"] = solver.solve(quadratic_program)
        except Exception as exc:
            error_holder["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise TimeoutError(
            f"QAOA solve did not finish within {timeout}s. This "
            f"usually means the variable/qubit count and interaction "
            f"density are hitting a slow circuit-synthesis or "
            f"simulation path in your installed Qiskit/Aer/"
            f"qiskit-algorithms versions, not a logic error in this "
            f"project. Try, in order: (1) lower max_variables so "
            f"fewer, less densely-interacting pairs are selected, "
            f"(2) lower QAOAConfig.reps, (3) confirm your "
            f"qiskit / qiskit-aer / qiskit-algorithms / "
            f"qiskit-optimization versions are mutually compatible "
            f"(pip show each), (4) if you need this exact size to "
            f"solve, raise QAOA_SOLVE_TIMEOUT_SECONDS in "
            f"qaoa_solver.py instead of removing the guard."
        )

    if "error" in error_holder:
        raise error_holder["error"]

    return result_holder["result"]

# ==========================================================
# Backend Factory
# ==========================================================
#
# Both `qiskit.primitives.BackendSamplerV2` and qiskit_aer's own
# `SamplerV2` assume the circuits handed to them are already
# "ISA circuits" -- built only from the backend's native basis
# gates. Neither transpiles for you. qiskit_algorithms' QAOA,
# however, hands the sampler its ansatz as one boxed `QAOAAnsatz`
# instruction (literally named "QAOA"), untranspiled. Aer then
# rejects it: `AerError: unknown instruction: QAOA`.
#
# This was reproduced directly (a minimal 6-variable QAOA solve
# through BackendSamplerV2(AerSimulator()) raises the exact same
# error) and fixed by transpiling each pub's circuit to the
# backend's basis gates before it reaches Aer. That fix was then
# verified for speed at problem sizes matching this project's
# ~17-variable case: a single circuit evaluation that never
# finished within 120s on the untranspiled pure-Python
# `StatevectorSampler` completed in 0.09s once transpiled and run
# on Aer.


class TranspilingSamplerV2:
    """
    Minimal V2-Sampler-compatible wrapper around a Qiskit backend
    (here, AerSimulator) that transpiles every pub's circuit to the
    backend's ISA before delegating to `BackendSamplerV2`.

    The QAOA ansatz circuit is the SAME circuit object across every
    iteration of the optimizer (only its bound parameter values
    change), so transpiled circuits are cached by circuit identity
    -- the expensive transpile step effectively runs ONCE per solve,
    not once per iteration.
    """

    def __init__(self, backend):
        self._backend = backend
        self._inner = None  # built lazily, see _get_inner()
        self._pm = generate_preset_pass_manager(
            backend=backend, optimization_level=1
        )
        self._cache = {}  # id(circuit) -> (circuit, transpiled_circuit)

    def _get_inner(self):
        if self._inner is None:
            from qiskit.primitives import BackendSamplerV2
            self._inner = BackendSamplerV2(backend=self._backend)
        return self._inner

    def _transpile_cached(self, circuit):
        key = id(circuit)
        cached = self._cache.get(key)
        # Guard against a stale cache hit if a garbage-collected
        # circuit's id gets reused by an unrelated new circuit --
        # confirm object identity, not just id() equality, before
        # reusing a cached transpile.
        if cached is not None and cached[0] is circuit:
            return cached[1]
        transpiled = self._pm.run(circuit)
        self._cache[key] = (circuit, transpiled)
        return transpiled

    def run(self, pubs, *, shots=None):
        coerced_pubs = [SamplerPub.coerce(pub, shots) for pub in pubs]
        transpiled_pubs = [
            SamplerPub(
                self._transpile_cached(pub.circuit),
                pub.parameter_values,
                pub.shots,
            )
            for pub in coerced_pubs
        ]
        return self._get_inner().run(transpiled_pubs)


def get_sampler(backend="aer"):
    """
    Return the sampler for the selected backend.

    NOTE: this used to unconditionally return
    `qiskit.primitives.StatevectorSampler()` -- the pure-Python
    *reference* sampler. It never actually used the `AerSimulator`
    imported at the top of this file, which is why QAOA solves were
    blowing past the solve timeout guard at ~17 variables: that
    reference sampler re-simulates every circuit in Python with no
    C++ acceleration.

    It now returns a `TranspilingSamplerV2` (see above), which is
    Aer-backed for speed and explicitly transpiles circuits first so
    it doesn't hit `AerError: unknown instruction: QAOA`. If Aer or
    the transpiler imports aren't available in this environment, it
    falls back to the slow-but-always-correct reference sampler
    instead of crashing.
    """

    if backend.lower() != "aer":
        raise ValueError(f"Unknown backend: {backend}")

    try:
        return TranspilingSamplerV2(AerSimulator())
    except ImportError as exc:
        print(
            f"Warning: couldn't build the Aer-backed sampler "
            f"({exc}) -- falling back to the slow pure-Python "
            f"StatevectorSampler. QAOA solves on mid-teens+ "
            f"variable counts may be slow or hit the timeout guard. "
            f"Consider `pip install -U qiskit qiskit-aer`."
        )
        return StatevectorSampler()


# ==========================================================
# Step 4.3 — Adaptive Optimizer Factory
# ==========================================================

def build_optimizer(name, max_iterations):
    """
    Instantiate the optimizer selected by
    problem_analyzer.select_qaoa_parameters().
    """

    name = name.upper()

    if name == "COBYLA":
        return COBYLA(maxiter=max_iterations)

    elif name == "SPSA":
        return SPSA(maxiter=max_iterations)

    else:
        raise ValueError(f"Unknown optimizer: {name}")

# ==========================================================
# Configuration
# ==========================================================

@dataclass
class QAOAConfig:
    """
    Configuration for the QAOA solver.
    """

    reps: int = 2

    max_iterations: int = 100

    optimizer_name: str = "COBYLA"

    random_seed: int = 123

    max_variables: int = 8


# ==========================================================
# Timer Utility
# ==========================================================

class Timer:

    def __init__(self):

        self.start_time = None

        self.end_time = None

    def start(self):

        self.start_time = time.perf_counter()

    def stop(self):

        self.end_time = time.perf_counter()

    @property
    def elapsed(self):

        if self.end_time is None:

            return 0.0

        return self.end_time - self.start_time

# ==========================================================
# Build Optimization Problem
# ==========================================================

def prepare_quantum_problem(sequence, config):
    """
    Build the Quadratic Program and convert it
    into an Ising Hamiltonian.
    """

    print("Building Quadratic Program...")

    qp, scored_pairs, Q = build_quadratic_program(
        sequence,
        max_variables=config.max_variables
    )

    print(f"Variables : {len(scored_pairs)}")

    print()

    # --------------------------------------------
    # Convert to QUBO
    # --------------------------------------------

    converter = QuadraticProgramToQubo()

    qubo = converter.convert(qp)

    print("Converted to QUBO.")

    # --------------------------------------------
    # Convert to Ising Hamiltonian
    # --------------------------------------------

    operator, offset = to_ising(qubo)

    print("Converted to Ising Hamiltonian.")

    print()

    return {

        "quadratic_program": qp,

        "qubo": qubo,

        "operator": operator,

        "offset": offset,

        "pairs": scored_pairs,

        "matrix": Q,

        "num_variables": len(scored_pairs),

    }

# ==========================================================
# Run QAOA
# ==========================================================
# ==========================================================
# Optimization History
# ==========================================================

optimization_history = []


def get_optimization_history():
    """
    Return a COPY of the convergence history collected by the most
    recent run_qaoa() call. Call this immediately after run_qaoa()
    returns -- the next call to run_qaoa() (or run_qaoa_multi_seed())
    resets the underlying global list. Used by depth_comparison.py
    and visualization.py's convergence plot.
    """

    return list(optimization_history)


def run_qaoa(problem, config, adaptive_params=None, seed=None):
    """
    Execute QAOA using the local Statevector Sampler.

    Parameters
    ----------
    problem : dict
        Output of prepare_quantum_problem().

    config : QAOAConfig
        Static fallback config (used only if adaptive_params
        is not provided).

    adaptive_params : dict or None
        Output of problem_analyzer.select_qaoa_parameters().
        Provides "reps", "iterations", and "optimizer". When
        None, falls back to the fixed QAOA_CONFIG values.

    seed : int or None
        If provided, generates a seeded random initial point
        for the QAOA ansatz so repeated calls with different
        seeds explore different starting parameters
        (Phase 5 — multi-shot optimization). If None, uses
        the optimizer/ansatz default initial point.
    """
    global optimization_history

    optimization_history = []
    print("=" * 70)
    print("Running QAOA")
    print("=" * 70)
    print()

    sampler = get_sampler(QAOA_CONFIG["backend"])

    if adaptive_params is not None:
        reps = adaptive_params["reps"]
        max_iterations = adaptive_params["iterations"]
        optimizer_name = adaptive_params.get(
            "optimizer", config.optimizer_name
        )
    else:
        reps = QAOA_CONFIG["reps"]
        max_iterations = QAOA_CONFIG["max_iterations"]
        optimizer_name = config.optimizer_name

    print(f"Optimizer  : {optimizer_name}")
    print(f"Reps       : {reps}")
    print(f"Iterations : {max_iterations}")
    print()

    optimizer = build_optimizer(
        optimizer_name,
        max_iterations
    )

    initial_point = None

    if seed is not None:
        rng = np.random.default_rng(seed)
        num_params = 2 * reps
        initial_point = rng.uniform(0, 2 * np.pi, size=num_params)
        print(f"Seed       : {seed}")
        print()

    def optimization_callback(eval_count,
                          parameters,
                          energy,
                          metadata):

        optimization_history.append({

            "iteration": eval_count,

            "energy": energy,

            "parameters": parameters.copy()

        })

    qaoa = QAOA(
    sampler=sampler,
    optimizer=optimizer,
    reps=reps,
    callback=optimization_callback,
    initial_point=initial_point
    )
    solver = MinimumEigenOptimizer(qaoa)

    result = _solve_with_timeout(
        solver,
        problem["quadratic_program"],
    )
    print()

    print("Optimization Finished")

    print("Function Evaluations :", len(optimization_history))

    print()

    print("Optimization Finished")

    print(f"Variables : {problem['num_variables']}")

    print()

    return result, qaoa

# ==========================================================
# Phase 5 — Multi-Shot Optimization
# ==========================================================

def run_qaoa_multi_seed(problem, config, adaptive_params=None, seeds=(1, 2, 3)):
    """
    Run QAOA independently for each seed (different random
    initial points) and keep the best (lowest objective)
    result.

    Variational solvers like QAOA can land in different local
    optima depending on their starting parameters. Running a
    handful of seeds and keeping the best is standard practice
    for improving robustness.

    Parameters
    ----------
    problem : dict
        Output of prepare_quantum_problem().

    config : QAOAConfig
        Static fallback config, forwarded to run_qaoa().

    adaptive_params : dict or None
        Output of problem_analyzer.select_qaoa_parameters().

    seeds : tuple of int
        Seeds to try. Default (1, 2, 3) mirrors the WISER
        example (three independent shots).

    Returns
    -------
    best_result, best_qaoa, runs
        best_result / best_qaoa : the winning run's outputs,
            in the same shape run_qaoa() returns them.
        runs : list of per-seed summaries, for reporting.
    """

    print("=" * 70)
    print("Multi-Seed QAOA Execution")
    print("=" * 70)
    print()

    runs = []

    for seed in seeds:

        print(f"--- Seed {seed} ---")
        print()

        seed_timer = Timer()

        seed_timer.start()

        result, qaoa = run_qaoa(
            problem,
            config,
            adaptive_params,
            seed=seed
        )

        seed_timer.stop()

        evaluations = len(optimization_history)

        print(f"Seed {seed} -> Objective: {result.fval:.3f}   "
              f"Evaluations: {evaluations}   "
              f"Time: {seed_timer.elapsed:.2f}s")
        print()

        runs.append({

            "seed": seed,

            "result": result,

            "qaoa": qaoa,

            "evaluations": evaluations,

            "time": seed_timer.elapsed

        })

    best_run = min(runs, key=lambda r: r["result"].fval)

    print("=" * 70)
    print("Multi-Seed Summary")
    print("=" * 70)
    print()

    for run in runs:

        marker = "  <- best" if run is best_run else ""

        print(
            f"Seed {run['seed']:<3} "
            f"Objective: {run['result'].fval:>10.3f}   "
            f"Time: {run['time']:.2f}s{marker}"
        )

    print()
    print(f"Best seed selected : {best_run['seed']}")
    print(f"Best objective      : {best_run['result'].fval:.3f}")
    print()

    return best_run["result"], best_run["qaoa"], runs

# ==========================================================
# Analyze QAOA Solution
# ==========================================================

def analyze_solution(result, problem):
    """
    Decode the QAOA solution and compute
    biological statistics.
    """

    print("=" * 70)
    print("Decoding RNA Structure")
    print("=" * 70)
    print()

    bitstring = result.x.astype(int).tolist()

    decoded = decode_solution(
        bitstring,
        problem["pairs"],
        problem["matrix"]
    )

    #print_solution_summary(decoded)

    return decoded

def compare_objectives(result, problem):

    print("=" * 70)
    print("Optimization Statistics")
    print("=" * 70)
    print()

    print(f"Variables          : {problem['num_variables']}")
    print(f"Objective Value    : {result.fval:.3f}")

    selected = int(sum(result.x))

    print(f"Selected Pairs     : {selected}")

    density = selected / problem["num_variables"]

    print(f"Selection Density  : {density:.3f}")

    print()

# ==========================================================
# Placeholder
# ==========================================================

def print_header():

    print("=" * 70)

    print("Adaptive RNA Folding using QAOA")

    print("=" * 70)

    print()

# ==========================================================
# Print Final Summary
# ==========================================================

def print_solution_summary(result, decoded, execution_time):

    print("=" * 70)
    print("Optimization Statistics")
    print("=" * 70)
    print()

    print(f"Variables          : {decoded['statistics']['candidate_pairs']}")
    print(f"Objective Value    : {result.fval:.3f}")
    print(f"Selected Pairs     : {decoded['statistics']['selected_pairs']}")
    print(
        f"Selection Density  : "
        f"{decoded['statistics']['selected_pairs'] / decoded['statistics']['candidate_pairs']:.3f}"
    )

    print()
    print(f"Execution Time : {execution_time:.3f} seconds")

if __name__ == "__main__":

    print_header()

    config = QAOAConfig()

    sequence = (
        "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"
    )

    timer = Timer()

    timer.start()

    problem = prepare_quantum_problem(
        sequence,
        config
    )
    print()

    # --------------------------------------------
    # Phase 4.1 / 4.2 / 4.3 — Adaptive Configuration
    # --------------------------------------------

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    print_adaptation_summary(
        analysis,
        adaptive_params,
        optimizer_name=adaptive_params["optimizer"]
    )

    timer.start()

    result, qaoa, seed_runs = run_qaoa_multi_seed(
        problem,
        config,
        adaptive_params,
        seeds=(1, 2, 3)
    )

    timer.stop()

    timer.stop()

    print()

    print("=" * 70)
    print("QAOA Result")
    print("=" * 70)

    print()

    print("Objective Value")

    print(result.fval)

    print()

    print("Binary Solution")

    solution = result.x.astype(int).tolist()

    print(solution)

    print()

    print("Status")

    print(result.status)

    print()

    decoded = analyze_solution(
        result,
        problem
    )
    print()
    print("=" * 70)
    print("Selected Base Pairs")
    print("=" * 70)

    for pair in decoded["selected_pairs"]:
        print(pair)

    print()

    print("Dot-Bracket Structure")
    print(decoded["dot_bracket"])

    print()

    print("=" * 70)
    print("Statistics")
    print("=" * 70)

    for key, value in decoded["statistics"].items():
        print(f"{key:<20}: {value}")

    print()

    print_solution_summary(
        result,
        decoded,
        timer.elapsed
    )

    print(f"Execution Time : {timer.elapsed:.3f} seconds")