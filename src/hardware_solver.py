"""
hardware_solver.py

QAOA execution against IBM backends: noise-realistic local
simulators (free, unlimited) and real IBM Quantum hardware
(limited free minutes -- see notes below).

Why this is a separate path from qaoa_solver.py
-------------------------------------------------
qaoa_solver.py uses qiskit.primitives.StatevectorSampler and the
high-level qiskit_algorithms.QAOA / MinimumEigenOptimizer classes.
That sampler simulates exactly and accepts any circuit, so no
transpilation step is needed.

Real IBM backends (and their noisy local simulators) only accept
circuits already transpiled to their native gate set and qubit
layout ("ISA circuits"). qiskit_algorithms.QAOA does not perform
this transpilation internally -- it assumes an idealized sampler.
So this module builds the QAOA ansatz manually, transpiles it once
for the target backend, and drives the classical optimizer by hand
against an EstimatorV2 cost function. This mirrors IBM's own
tutorials for hardware-facing QAOA.

Pipeline
--------
Ising Operator (from qaoa_solver.prepare_quantum_problem)
        |
QAOAAnsatz
        |
Transpile to backend ISA  (generate_preset_pass_manager)
        |
Classical optimization loop (COBYLA / SPSA)
    -> EstimatorV2 evaluates <cost operator> each iteration
        |
Final sampling at optimized parameters (SamplerV2)
        |
Best bitstring -> solution_decoder.decode_solution()

Usage notes
-----------
* Noisy simulator (get_noisy_backend): fully offline, no IBM
  account or credentials needed. Safe to run as many times as
  you like.

* Real hardware (get_real_backend): requires an IBM account
  already saved locally via QiskitRuntimeService.save_account(...)
  (run that ONCE, outside of any shared code/notebook -- never put
  your token in a file you might commit or share). IBM's free Open
  Plan gives ~10 minutes of QPU runtime per 28-day window, so avoid
  running the full optimization loop against real hardware. The
  recommended pattern (see run_final_hardware_validation below) is:
  optimize on the noisy simulator, then spend your real-hardware
  minutes only on a short final sampling run at the converged
  parameters.
"""

import json
import os
import time
from datetime import datetime, timezone

import numpy as np

from qiskit.circuit.library import QAOAAnsatz
from qiskit.circuit import ParameterVector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit.providers.fake_provider import GenericBackendV2

from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
from qiskit_ibm_runtime import SamplerV2, EstimatorV2
from qiskit_ibm_runtime.api.exceptions import RequestsApiError

from requests.exceptions import ConnectionError as RequestsConnectionError
from urllib3.exceptions import MaxRetryError

from qiskit_algorithms.optimizers import COBYLA, SPSA


# ==========================================================
# Backend Factories
# ==========================================================

FAKE_BACKENDS = {
    "fake_sherbrooke": FakeSherbrooke,
}

# Default Aer simulation method for noisy backends.
#
# AerSimulator.from_backend() defaults to the "density_matrix"
# method, whose memory scales as 4^n in the number of *physical*
# qubits touched by the transpiled circuit. FakeSherbrooke is a
# 127-qubit device -- once your logical qubits get routed onto its
# heavy-hex coupling map, that can easily exceed max_memory_mb and
# fail with "a circuit requires more memory than max_memory_mb"
# (which then surfaces downstream as a broadcast/shape error when
# get_counts() tries to read an empty result).
#
# "matrix_product_state" carries the same noise model but scales
# with circuit entanglement rather than qubit count, so it comfortably
# handles small-to-medium problems routed onto large fake backends.
NOISY_SIM_METHOD = "matrix_product_state"

# Upper bound on the number of PHYSICAL qubits (post-transpilation)
# that this project's noisy-backend QAOA path (run_qaoa_hardware,
# used by hardware_comparison.py, vienna_comparison.py, and
# resource_scaling.py's measure_quantum_resources()) is considered
# safe to run at. Even with NOISY_SIM_METHOD="matrix_product_state"
# (chosen specifically to avoid the 4^n memory blowup of Aer's
# default "density_matrix" method), circuit depth and entanglement
# still grow with problem size, so very large qubit counts can
# still become slow/memory-hungry on a typical laptop. Callers
# (e.g. resource_scaling.measure_quantum_resources) check this cap
# up front and report a "skipped" row instead of hanging.
MAX_SAFE_PHYSICAL_QUBITS = 24


def get_noisy_backend(fake_backend_name="fake_sherbrooke",
                       method=NOISY_SIM_METHOD):
    """
    Build a local AerSimulator that mimics a real IBM device's
    noise profile, coupling map, and basis gates. No account or
    internet connection required -- safe to run freely.

    Parameters
    ----------
    fake_backend_name : str
        Key into FAKE_BACKENDS.

    method : str
        Aer simulation method. Defaults to "matrix_product_state"
        to avoid the 4^n memory blowup of the default
        "density_matrix" method when routing small problems onto
        large fake backends (e.g. FakeSherbrooke's 127 qubits).
    """

    if fake_backend_name not in FAKE_BACKENDS:
        raise ValueError(
            f"Unknown fake backend '{fake_backend_name}'. "
            f"Available: {list(FAKE_BACKENDS.keys())}. "
            f"Check `dir(qiskit_ibm_runtime.fake_provider)` "
            f"locally for more options."
        )

    fake_backend = FAKE_BACKENDS[fake_backend_name]()

    return AerSimulator.from_backend(fake_backend, method=method)


def get_small_test_backend(num_qubits=12, seed=42, method=NOISY_SIM_METHOD):
    """
    Build a small, densely-connected fake backend for fast local
    iteration (fully connected -- no SWAP-induced routing overhead).
    Use while developing/debugging the QAOA loop itself; move to
    get_noisy_backend("fake_sherbrooke") or real hardware only once
    the loop is verified correct.

    Parameters
    ----------
    method : str
        Aer simulation method. Defaults to "matrix_product_state"
        for the same reason get_noisy_backend() does (see
        NOISY_SIM_METHOD above): AerSimulator's default noisy-sim
        method is "density_matrix", whose memory/runtime scales as
        4^n in the number of *physical* qubits. That's fine at
        4-12 qubits but becomes intractable once a longer sequence
        pushes this backend's qubit count into the high teens+ --
        it will silently hang/thrash rather than error out.
    """

    backend_v2 = GenericBackendV2(num_qubits=num_qubits, seed=seed)

    return AerSimulator.from_backend(backend_v2, method=method)


def get_real_backend(service, backend_name=None):
    """
    Connect to a real IBM QPU via Qiskit Runtime.

    Parameters
    ----------
    service : QiskitRuntimeService
        An already-initialized service. Build this from your own
        saved credentials, e.g.:

            from qiskit_ibm_runtime import QiskitRuntimeService
            service = QiskitRuntimeService()

        (assumes you already ran save_account() once, locally,
        outside of shared code).

    backend_name : str or None
        Specific backend to target. If None, picks the least busy
        operational QPU.
    """

    if backend_name:
        return service.backend(backend_name)

    return service.least_busy(operational=True, simulator=False)


# ==========================================================
# ISA Transpilation
# ==========================================================

def _rename_ansatz_parameters(ansatz):
    """
    QAOAAnsatz names its parameters using unicode Greek letters
    (beta / gamma, rendered as the actual characters "β" / "γ").
    Qiskit Runtime's submission path serializes circuits through
    OpenQASM3 before they reach the backend, and OpenQASM3's
    grammar only allows ASCII identifiers -- those unicode
    parameter names then fail to parse SERVER-SIDE with errors like
    "Invalid qasm ... Unexpected 'β' ... Unexpected 'γ'". This has
    nothing to do with the problem/sequence being solved; it's
    purely a naming issue in the ansatz itself.

    Fix: swap in a plain ASCII ParameterVector before transpiling.
    assign_parameters() accepts a Parameter -> Parameter mapping
    (not just Parameter -> value), so this renames symbols without
    binding any numeric values -- the circuit stays fully
    parameterized. Renaming preserves order (zip over
    ansatz.parameters), so any code that later binds a plain
    positional array (e.g. estimator.run([(circuit, obs, params)]))
    keeps working exactly as before.
    """

    old_params = list(ansatz.parameters)

    new_params = ParameterVector("theta", length=len(old_params))

    return ansatz.assign_parameters(dict(zip(old_params, new_params)))


def build_isa_ansatz(operator, reps, backend, optimization_level=3, measure=False):
    """
    Build the QAOA ansatz for the given cost operator and
    transpile it into the backend's native instruction set.

    Parameters
    ----------
    measure : bool
        If True, adds measure_all() to the LOGICAL ansatz before
        transpiling. This matters: transpiling first and adding
        measurement afterward measures the ansatz's *physical*
        (post-routing) qubit count, which is generally larger than
        your logical qubit count and both wastes memory and can
        scramble which classical bit maps to which original
        variable. Measuring first lets the transpiler carry the
        logical-to-physical mapping through correctly.
    """

    ansatz = QAOAAnsatz(cost_operator=operator, reps=reps)

    # ASCII-rename beta/gamma parameters -- see
    # _rename_ansatz_parameters()'s docstring. Must happen before
    # transpiling so the ISA circuit carries the ASCII names too.
    ansatz = _rename_ansatz_parameters(ansatz)

    if measure:
        ansatz.measure_all()

    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=optimization_level
    )

    return pm.run(ansatz)


# ==========================================================
# Manual QAOA Loop (works for noisy sim OR real hardware)
# ==========================================================

def run_qaoa_hardware(problem, backend, reps, max_iterations,
                       optimizer_name="COBYLA", shots=1024, seed=42):
    """
    Run QAOA against a (noisy or real) IBM backend.

    Parameters
    ----------
    problem : dict
        Output of qaoa_solver.prepare_quantum_problem(). Uses
        problem["operator"] (Ising Hamiltonian) and
        problem["offset"].

    backend : Backend
        A fake or real IBM backend (from get_noisy_backend() or
        get_real_backend()).

    reps, max_iterations, optimizer_name :
        Same meaning as problem_analyzer.select_qaoa_parameters()
        output -- pass that dict's values straight through.

    shots : int
        Shots per circuit evaluation.

    seed : int
        Seeds the random initial point.

    Returns
    -------
    dict with keys:
        bitstring, objective, raw_energy, offset,
        optimized_params, evaluations, counts,
        circuit_depth, num_physical_qubits
    """

    operator = problem["operator"]
    offset = problem["offset"]

    print(f"Backend    : {backend}")
    print(f"Optimizer  : {optimizer_name}")
    print(f"Reps       : {reps}")
    print(f"Iterations : {max_iterations}")
    print(f"Shots      : {shots}")
    print()

    print("Building and transpiling ISA ansatz...")

    isa_ansatz = build_isa_ansatz(operator, reps, backend)

    isa_operator = operator.apply_layout(isa_ansatz.layout)

    circuit_depth = isa_ansatz.depth()
    num_physical_qubits = isa_ansatz.num_qubits

    print(f"Transpiled circuit depth : {circuit_depth}")
    print(f"Physical qubits used     : {num_physical_qubits}")
    print()

    # --------------------------------------------
    # Classical optimization loop
    # --------------------------------------------

    estimator = EstimatorV2(mode=backend)
    estimator.options.default_shots = shots

    evaluations = {"count": 0}

    # Progress printing -- each evaluation below is a full noisy-sim
    # job (shots x noise channels), which gets slower as qubit count
    # / circuit depth grow. Without this, a run at ~11+ physical
    # qubits can go several minutes between prints and look hung
    # even though it's progressing normally. Print the first
    # evaluation immediately (proves the loop started) and then
    # every `progress_every` evaluations after that.
    progress_every = max(1, max_iterations // 10)

    def cost_function(params):

        evaluations["count"] += 1

        eval_start = time.perf_counter()

        job = estimator.run([(isa_ansatz, isa_operator, params)])

        energy = float(job.result()[0].data.evs)

        eval_time = time.perf_counter() - eval_start

        if evaluations["count"] == 1 or evaluations["count"] % progress_every == 0:
            print(
                f"  eval {evaluations['count']:>4} / ~{max_iterations}   "
                f"energy={energy:.4f}   ({eval_time:.1f}s/eval)"
            )

        return energy

    rng = np.random.default_rng(seed)

    initial_point = rng.uniform(
        0, 2 * np.pi, size=isa_ansatz.num_parameters
    )

    if optimizer_name.upper() == "COBYLA":
        optimizer = COBYLA(maxiter=max_iterations)
    elif optimizer_name.upper() == "SPSA":
        optimizer = SPSA(maxiter=max_iterations)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    print("Running optimization loop (this drives real circuit "
          "evaluations -- each one is a job on the backend)...")
    print()

    result = optimizer.minimize(fun=cost_function, x0=initial_point)

    print(f"Optimization finished. Evaluations: {evaluations['count']}")
    print()

    # --------------------------------------------
    # Final sampling at optimized parameters
    # --------------------------------------------
    #
    # IMPORTANT: build a fresh ISA ansatz with measure=True so the
    # logical ansatz is measured BEFORE transpiling. Reusing
    # isa_ansatz (built unmeasured, for the estimator above) and
    # calling measure_all() on it afterward would measure the
    # *physical*, post-routing qubits -- on a small/fully-connected
    # backend this looks fine, but on a real or large device it
    # returns bitstrings sized to the physical qubit count with no
    # clean mapping back to your logical variables. See
    # build_isa_ansatz()'s docstring for the same warning.

    sampling_ansatz = build_isa_ansatz(
        operator, reps, backend, measure=True
    )

    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = shots

    job = sampler.run([(sampling_ansatz, result.x)])

    counts = job.result()[0].data.meas.get_counts()

    best_bitstring_str = max(counts, key=counts.get)

    # Qiskit bitstrings are little-endian: rightmost char = qubit 0
    bitstring = [int(b) for b in reversed(best_bitstring_str)]

    objective = result.fun + offset

    return {

        "bitstring": bitstring,

        "objective": objective,

        "raw_energy": result.fun,

        "offset": offset,

        "optimized_params": result.x,

        "evaluations": evaluations["count"],

        "counts": counts,

        "circuit_depth": circuit_depth,

        "num_physical_qubits": num_physical_qubits,

    }


# ==========================================================
# Job-ID Persistence + Retry-Safe Result Fetching
# ==========================================================
#
# A real-hardware job can sit in IBM's queue for a long time (the
# "Pending" state can easily run 30 minutes to a few hours on the
# free Open Plan) before it ever starts running. Any transient local
# network hiccup -- Wi-Fi drop, VPN blip, laptop sleep/wake, DNS
# resolver failure -- during that long wait crashes job.result()
# with a raw ConnectionError/RequestsApiError, even though the job
# itself is completely unaffected and keeps running/finishing on
# IBM's servers. Without the job ID surviving that crash, recovering
# the result means re-running the ENTIRE optimization loop that
# preceded it (which is exactly what happened here: 20+ minutes of
# real circuit evaluations, thrown away by a DNS blip after the job
# had already queued for 2+ hours and completed).
#
# Fixes below:
#   1. Every real-hardware job's ID is persisted to a local log file
#      the moment it's submitted -- before we ever call .result() --
#      so it's recoverable even if the process crashes immediately
#      after submission.
#   2. job.result() is wrapped with retries against exactly the
#      network-layer exceptions seen in this traceback, so a brief
#      connectivity blip doesn't kill the whole process.
#   3. fetch_job_result() lets you reattach to a previously submitted
#      job by ID and fetch its result directly, without repeating any
#      of the optimization work that came before it.

JOB_LOG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hardware_job_log.jsonl"
)


def _log_job_submission(job_id, backend_name, shots, purpose="validation"):
    """
    Append a line recording a just-submitted real-hardware job to a
    local log file, so its ID survives even if the process crashes
    immediately afterward (e.g. the network failure this fixes).
    """

    entry = {
        "job_id": job_id,
        "backend": backend_name,
        "shots": shots,
        "purpose": purpose,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        with open(JOB_LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        # Logging failure should never take down the actual run --
        # the job ID has already been printed to stdout as a fallback.
        print(f"(Warning: couldn't write to job log: {exc})")

    print(f"Job ID: {job_id}")
    print(f"(Logged to {JOB_LOG_PATH} -- recoverable via "
          f"fetch_job_result('{job_id}') if the connection drops.)")


# Network-layer exceptions worth retrying: DNS failures, dropped
# connections, and IBM Runtime's own wrapper around them. Deliberately
# NOT catching things like auth errors (403) or "job not found" (404)
# here -- those won't fix themselves by waiting and retrying.
_TRANSIENT_NETWORK_ERRORS = (
    RequestsApiError,
    RequestsConnectionError,
    MaxRetryError,
    OSError,  # covers socket.gaierror (DNS failures like this one)
)


def _wait_for_result(job, max_retries=8, initial_delay=10, max_delay=180):
    """
    Call job.result(), retrying with exponential backoff if a
    transient network error interrupts the wait. The job itself
    keeps running/queuing on IBM's servers regardless of whether our
    local connection can reach it at any given moment -- so as long
    as the error is network-layer (not e.g. an actual job failure),
    retrying just means re-polling, not resubmitting anything.
    """

    delay = initial_delay

    for attempt in range(1, max_retries + 1):
        try:
            return job.result()
        except _TRANSIENT_NETWORK_ERRORS as exc:
            if attempt == max_retries:
                print(
                    f"Still can't reach IBM after {max_retries} attempts "
                    f"({exc}). Giving up for now -- the job itself is "
                    f"unaffected on IBM's side. Recover it later with:\n"
                    f"    from hardware_solver import fetch_job_result\n"
                    f"    fetch_job_result('{job.job_id()}')"
                )
                raise

            print(
                f"Network error while waiting on job {job.job_id()} "
                f"({exc}). Retrying in {delay}s... "
                f"(attempt {attempt}/{max_retries})"
            )
            time.sleep(delay)
            delay = min(delay * 2, max_delay)


def fetch_job_result(job_id, service=None):
    """
    Reattach to a previously submitted real-hardware job by ID and
    fetch its result -- without re-running any of the optimization
    work that preceded submission. Use this to recover a job whose
    result-fetch step crashed (e.g. a local network drop) but whose
    Job ID survived (printed to stdout and/or logged to
    hardware_job_log.jsonl by _log_job_submission()).

    Parameters
    ----------
    job_id : str
        E.g. "d9t9j00pdb6s73e6u1t0" -- shown when the job was
        originally submitted, and in the IBM Quantum Platform
        dashboard under "All workloads".

    service : QiskitRuntimeService or None
        Reuses an existing service if you have one; otherwise builds
        one from your locally saved account.

    Returns
    -------
    dict with keys: bitstring, counts
    """

    if service is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()

    print(f"Reattaching to job {job_id}...")

    job = service.job(job_id)

    print(f"Status: {job.status()}")

    result = _wait_for_result(job)

    counts = result[0].data.meas.get_counts()

    best_bitstring_str = max(counts, key=counts.get)

    bitstring = [int(b) for b in reversed(best_bitstring_str)]

    return {

        "bitstring": bitstring,

        "counts": counts,

    }


def run_final_hardware_validation(problem, optimized_params, backend, shots=4096):
    """
    Spend real QPU time wisely: given parameters already optimized
    on the noisy simulator (or exact StatevectorSampler), do ONE
    short sampling run on real hardware to see how the converged
    solution holds up under real noise. Does NOT re-run the
    classical optimization loop on hardware.

    Parameters
    ----------
    problem : dict
        Output of prepare_quantum_problem(). Needs "operator".

    optimized_params : array-like
        Parameters already converged elsewhere (simulator or
        run_qaoa_hardware's result["optimized_params"]).

    backend : Backend
        A REAL backend from get_real_backend(). Using a fake
        backend here works too but defeats the purpose.

    shots : int
        Higher shot count since this is a single job, not part
        of an iterative loop.

    Returns
    -------
    dict with keys: bitstring, counts
    """

    operator = problem["operator"]

    reps = len(optimized_params) // 2

    print(f"Submitting ONE validation job to: {backend}")
    print(f"Shots: {shots}")
    print()

    # Measure BEFORE transpiling (measure=True) so classical bits stay
    # pinned to logical qubit indices (your 8 variables) regardless of
    # how the transpiler routes/permutes physical qubits on the real
    # device. Measuring after transpiling -- the old behavior -- returns
    # a bitstring sized to the device's physical qubit count instead,
    # which is what produced a 156-bit result with 0 selected pairs.
    isa_ansatz = build_isa_ansatz(operator, reps, backend, measure=True)

    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = shots

    job = sampler.run([(isa_ansatz, optimized_params)])

    # Persist the Job ID BEFORE ever calling .result() -- if the
    # wait for a long-queued job gets interrupted by a network drop,
    # this is what lets you recover the result afterward via
    # fetch_job_result(job_id) instead of resubmitting.
    _log_job_submission(job.job_id(), backend.name, shots, purpose="validation")

    result = _wait_for_result(job)

    counts = result[0].data.meas.get_counts()

    best_bitstring_str = max(counts, key=counts.get)

    bitstring = [int(b) for b in reversed(best_bitstring_str)]

    return {

        "bitstring": bitstring,

        "counts": counts,

    }


# ==========================================================
# Standalone test -- noisy simulator only, safe to run freely
# ==========================================================

if __name__ == "__main__":

    from qaoa_solver import prepare_quantum_problem, QAOAConfig
    from problem_analyzer import analyze_problem, select_qaoa_parameters, print_adaptation_summary
    from solution_decoder import decode_solution

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    config = QAOAConfig()

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    print_adaptation_summary(
        analysis,
        adaptive_params,
        optimizer_name=adaptive_params["optimizer"]
    )

    print("=" * 70)
    print("Running QAOA on a small, fully-connected fake backend")
    print("=" * 70)
    print()
    print("(Use get_noisy_backend('fake_sherbrooke') instead once this")
    print(" loop is verified -- routing onto its sparse 127-qubit")
    print(" topology is slower and produces much deeper circuits.)")
    print()

    backend = get_small_test_backend(num_qubits=problem["num_variables"] + 2)

    result = run_qaoa_hardware(
        problem,
        backend,
        reps=adaptive_params["reps"],
        max_iterations=adaptive_params["iterations"],
        optimizer_name=adaptive_params["optimizer"]
    )

    print("=" * 70)
    print("Result")
    print("=" * 70)
    print()

    print("Objective  :", result["objective"])
    print("Bitstring  :", result["bitstring"])
    print("Evaluations:", result["evaluations"])
    print()

    decoded = decode_solution(result["bitstring"], problem["pairs"])

    print("Dot-Bracket:", decoded["dot_bracket"])
    print()

    for key, value in decoded["statistics"].items():
        print(f"{key:<20}: {value}")