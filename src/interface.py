"""
interface.py

Simple end-to-end pipeline interface tying every stage together:

    RNA Sequence
        |
    Predict            (QAOA simulator)
        |
    Dot-Bracket
        |
    Energy             (E = x^T Q x, see qubo_energy.py)
        |
    IBM Hardware Result
        |
    ViennaRNA Result
        |
    Comparison
        |
    Real Energy Evaluation (fc.eval_structure(), see
                             vienna_comparison.evaluate_structure_energy)

Usage
-----
    # Interactive -- prompts for a sequence
    python interface.py

    # Non-interactive
    python interface.py AUGCGCUAGCUA

    # Validate against REAL IBM hardware instead of the free noisy
    # local simulator (spends real QPU minutes -- asks to confirm,
    # same guard as real_hardware_run.py)
    python interface.py AUGCGCUAGCUA --real

Every stage is also usable on its own -- see run_pipeline() below --
if you want to call this from another script instead of the CLI.
"""

import argparse
import sys
import time

from qaoa_solver import prepare_quantum_problem, QAOAConfig, run_qaoa, Timer
from problem_analyzer import analyze_problem, select_qaoa_parameters
from solution_decoder import decode_solution
from qubo_energy import compute_qubo_energy, compare_energies, print_energy_comparison
from hardware_solver import get_small_test_backend, run_qaoa_hardware
from vienna_comparison import evaluate_structure_energy
from resource_scaling import run_scaling_sweep, print_scaling_tree, print_scaling_table
from candidate_pairs import find_candidate_pairs

import warnings
from scipy.sparse import SparseEfficiencyWarning

warnings.filterwarnings(
    "ignore",
    category=SparseEfficiencyWarning
)
# ==========================================================
# Pretty Stage Printer
# ==========================================================

def _stage(title):

    print()
    print("     |")
    print("     v")
    print("-" * 70)
    print(title)
    print("-" * 70)


# ==========================================================
# Stage 1 -- Predict (QAOA Simulator)
# ==========================================================

def predict(sequence, max_variables=20, seed=42):
    """
    Build the QUBO and solve it on the exact statevector simulator.

    Returns
    -------
    dict : {problem, bitstring, dot_bracket, decoded, runtime}
    """

    config = QAOAConfig(max_variables=max_variables)

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    timer = Timer()
    timer.start()

    result, _ = run_qaoa(problem, config, adaptive_params, seed=seed)

    timer.stop()

    bitstring = result.x.astype(int).tolist()

    decoded = decode_solution(bitstring, problem["pairs"], problem["matrix"])

    return {

        "problem": problem,

        "bitstring": bitstring,

        "dot_bracket": decoded["dot_bracket"],

        "decoded": decoded,

        "runtime": round(timer.elapsed, 3),

    }


# ==========================================================
# Stage 2 -- Energy
# ==========================================================

def compute_energy(problem, bitstring):
    """
    E = x^T Q x for the predicted bitstring.
    """

    return compute_qubo_energy(bitstring, problem["matrix"])


# ==========================================================
# Stage 3 -- IBM Hardware Result
# ==========================================================

def run_hardware(problem, use_real=False, real_backend=None, shots=4096, seed=42):
    """
    Sample the same problem on hardware.

    Parameters
    ----------
    use_real : bool
        If True, requires `real_backend` (build via
        hardware_solver.get_real_backend(service) -- see
        real_hardware_run.py). Follows the SAME budget-conscious,
        two-phase pattern as real_hardware_run.py: the full
        COBYLA/SPSA optimization loop (30+ circuit evaluations) runs
        on a free local noisy simulator first, and only ONE final
        sampling job is submitted to real hardware, at those
        converged parameters. Running the full loop directly against
        real hardware -- the previous behavior -- means 30+ separate
        queued jobs, which both burns through IBM's free ~10
        min/28-day QPU budget fast and can look like the script has
        hung while each job waits in queue.

        Asks for confirmation before the real-hardware job, since it
        spends real QPU minutes. If False (default), uses a free
        local noisy simulator for everything (no confirmation needed).

    Returns
    -------
    dict : {backend_label, bitstring, dot_bracket, decoded, runtime, counts}
    """

    from hardware_solver import run_final_hardware_validation

    # --------------------------------------------------------
    # Phase A -- converge parameters on the free noisy simulator,
    # regardless of whether we'll validate on real hardware after.
    # --------------------------------------------------------

    sim_backend = get_small_test_backend(
        num_qubits=problem["num_variables"] + 2
    )

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    timer = Timer()
    timer.start()

    sim_run = run_qaoa_hardware(
        problem, sim_backend,
        reps=adaptive_params["reps"],
        max_iterations=adaptive_params["iterations"],
        optimizer_name=adaptive_params["optimizer"],
        shots=1024, seed=seed,
    )

    if not use_real:

        timer.stop()

        decoded = decode_solution(sim_run["bitstring"], problem["pairs"], problem["matrix"])

        return {

            "backend_label": "Noisy Local Simulator",

            "bitstring": sim_run["bitstring"],

            "dot_bracket": decoded["dot_bracket"],

            "decoded": decoded,

            "runtime": round(timer.elapsed, 3),

            "counts": sim_run["counts"],

            "circuit_depth": sim_run["circuit_depth"],

            "num_physical_qubits": sim_run["num_physical_qubits"],

        }

    # --------------------------------------------------------
    # Phase B -- ONE validation job on real hardware, at the
    # parameters converged in Phase A.
    # --------------------------------------------------------

    if real_backend is None:
        raise ValueError(
            "use_real=True requires a real_backend "
            "(hardware_solver.get_real_backend(service))."
        )

    confirm = input(
        f"About to submit ONE sampling job (shots={shots}) to "
        f"'{real_backend.name}'. This spends real QPU minutes. "
        f"Continue? [y/N] "
    )

    if confirm.strip().lower() != "y":

        timer.stop()

        print("Skipped -- no job submitted. Using Phase A noisy-simulator result instead.")

        decoded = decode_solution(sim_run["bitstring"], problem["pairs"], problem["matrix"])

        return {

            "backend_label": "Noisy Local Simulator",

            "bitstring": sim_run["bitstring"],

            "dot_bracket": decoded["dot_bracket"],

            "decoded": decoded,

            "runtime": round(timer.elapsed, 3),

            "counts": sim_run["counts"],

            "circuit_depth": sim_run["circuit_depth"],

            "num_physical_qubits": sim_run["num_physical_qubits"],

        }

    hw_run = run_final_hardware_validation(
        problem,
        optimized_params=sim_run["optimized_params"],
        backend=real_backend,
        shots=shots,
    )

    timer.stop()

    decoded = decode_solution(hw_run["bitstring"], problem["pairs"], problem["matrix"])

    return {

        "backend_label": real_backend.name,

        "bitstring": hw_run["bitstring"],

        "dot_bracket": decoded["dot_bracket"],

        "decoded": decoded,

        "runtime": round(timer.elapsed, 3),

        "counts": hw_run["counts"],

        "circuit_depth": sim_run["circuit_depth"],

        "num_physical_qubits": sim_run["num_physical_qubits"],

    }


# ==========================================================
# Stage 4 -- ViennaRNA Result
# ==========================================================

def run_vienna(sequence):
    """
    Fold with ViennaRNA's classical MFE algorithm. Requires the
    `RNA` package.
    """

    import RNA

    structure, mfe = RNA.fold(sequence)

    return {

        "dot_bracket": structure,

        "energy": round(mfe, 3),

    }


# ==========================================================
# Stage 5 -- Comparison
# ==========================================================

def print_comparison(sequence, sim, sim_energy, hw, vienna):

    print()
    print("=" * 90)
    print("Comparison")
    print("=" * 90)
    print(f"Sequence: {sequence}")
    print()

    print(f"{'Method':<24}{'Dot-Bracket':<30}{'Energy':<12}{'Runtime (s)'}")
    print("-" * 90)

    print(f"{'QAOA Simulator':<24}{sim['dot_bracket']:<30}{sim_energy:<12.3f}{sim['runtime']}")
    print(f"{hw['backend_label']:<24}{hw['dot_bracket']:<30}"
          f"{compute_qubo_energy(hw['bitstring'], sim['problem']['matrix']):<12.3f}{hw['runtime']}")
    print(f"{'ViennaRNA':<24}{vienna['dot_bracket']:<30}{vienna['energy']:<12.3f}{'--'}")

    print("-" * 90)
    print()

    energy_comparison = compare_energies(
        "Simulator", sim["bitstring"],
        "Hardware", hw["bitstring"],
        sim["problem"]["matrix"]
    )

    print_energy_comparison(energy_comparison)

    print(
        "Note: ViennaRNA's energy is a real kcal/mol MFE; the QAOA/hardware "
        "energy is this project's QUBO proxy score (see qubo_energy.py and "
        "vienna_comparison.py's docstring) -- treat the two as different "
        "scales, not directly interchangeable units. For a real, directly "
        "comparable kcal/mol evaluation of each predicted STRUCTURE (not "
        "the QUBO objective), see the table below."
    )
    print()

    # --------------------------------------------------------
    # Real ViennaRNA energy evaluation of each predicted
    # structure, via RNA.fold_compound(sequence).eval_structure().
    # This is what actually answers "how good is the QAOA/hardware
    # structure, in real kcal/mol, compared to the true MFE".
    # --------------------------------------------------------

    structure_evaluation = build_structure_evaluation(sequence, sim, hw, vienna)

    print_structure_evaluation(structure_evaluation, sequence)

    return structure_evaluation


def build_structure_evaluation(sequence, sim, hw, vienna):
    """
    Evaluate every predicted structure (QAOA simulator, hardware,
    and ViennaRNA's own MFE structure) with ViennaRNA's real energy
    model via fc.eval_structure(), and compute each one's gap
    against the true MFE energy -- all in real kcal/mol.

    Returns
    -------
    list of dict : one per method, each with
        method, dot_bracket, eval_structure_energy, valid, error,
        gap_to_mfe
    """

    mfe_energy = vienna["energy"]

    candidates = [
        ("QAOA Simulator", sim["dot_bracket"]),
        (hw["backend_label"], hw["dot_bracket"]),
        ("ViennaRNA (MFE)", vienna["dot_bracket"]),
    ]

    rows = []

    for label, structure in candidates:

        result = evaluate_structure_energy(sequence, structure)

        gap = (
            round(result["energy"] - mfe_energy, 3)
            if result["valid"] else None
        )

        rows.append({

            "method": label,

            "dot_bracket": structure,

            "eval_structure_energy": result["energy"],

            "valid": result["valid"],

            "error": result["error"],

            "gap_to_mfe": gap,

        })

    return rows


def print_structure_evaluation(rows, sequence):
    """
    Pretty-print the fc.eval_structure() report built by
    build_structure_evaluation() -- one row per method, its
    predicted structure, the REAL kcal/mol energy of that exact
    structure, and its gap vs. ViennaRNA's true MFE.
    """

    print()
    print("=" * 90)
    print("Real ViennaRNA Energy Evaluation -- fc.eval_structure()")
    print("=" * 90)
    print(f"Sequence: {sequence}")
    print()
    print(
        "Each row below is RNA.fold_compound(sequence).eval_structure(structure) "
        "for that method's predicted dot-bracket structure -- the real "
        "thermodynamic free energy of that exact structure, all on the "
        "same kcal/mol scale (unlike the QUBO-proxy energies above)."
    )
    print()

    print(f"{'Method':<24}{'Structure':<40}{'Energy (kcal/mol)':<20}{'Gap to MFE'}")
    print("-" * 90)

    for row in rows:

        energy_display = (
            f"{row['eval_structure_energy']:.2f}" if row["valid"] else "invalid"
        )

        gap_display = (
            f"{row['gap_to_mfe']:+.2f}" if row["gap_to_mfe"] is not None else "--"
        )

        print(
            f"{row['method']:<24}"
            f"{row['dot_bracket']:<40}"
            f"{energy_display:<20}"
            f"{gap_display}"
        )

        if not row["valid"]:
            print(f"    -> {row['error']}")

    print("-" * 90)
    print()
    print(
        "Gap to MFE = eval_structure(predicted) - eval_structure(MFE), "
        "both computed by ViennaRNA's own energy model. 0.00 means the "
        "predicted structure IS the minimum-free-energy structure; a "
        "positive gap is a real, valid structure that's simply less "
        "stable than the true optimum, in actual kcal/mol."
    )
    print()


# ==========================================================
# Full Pipeline
# ==========================================================

def run_pipeline(sequence, use_real_hardware=False, real_backend=None,
                  max_variables=20, shots=4096, seed=42, skip_vienna=False,
                  skip_scaling=False, scaling_lengths=None):
    """
    Run every stage in order and print progress as it goes. Returns
    a dict with every intermediate result, in case you want to
    inspect or re-report it programmatically.
    """

    sequence = sequence.strip().upper()

    print("=" * 70)
    print("RNA Sequence")
    print("=" * 70)
    print(sequence, f"({len(sequence)} nt)")

    _stage("Predict (QAOA Simulator)")
    sim = predict(sequence, max_variables=max_variables, seed=seed)
    print(f"Bitstring : {sim['bitstring']}")

    _stage("Dot-Bracket")
    print(sim["dot_bracket"])

    _stage("Energy")
    sim_energy = compute_energy(sim["problem"], sim["bitstring"])
    print(f"E = x^T Q x = {sim_energy:.4f}")

    _stage("IBM Hardware Result")
    hw = run_hardware(
        sim["problem"], use_real=use_real_hardware, real_backend=real_backend,
        shots=shots, seed=seed
    )
    print(f"Backend     : {hw['backend_label']}")
    print(f"Bitstring   : {hw['bitstring']}")
    print(f"Dot-Bracket : {hw['dot_bracket']}")

    vienna = None

    if not skip_vienna:

        _stage("ViennaRNA Result")

        try:
            vienna = run_vienna(sequence)
            print(f"Dot-Bracket : {vienna['dot_bracket']}")
            print(f"Energy      : {vienna['energy']} kcal/mol")

        except ImportError:
            print("ViennaRNA (`RNA` package) not installed -- skipping this stage.")
            print("Install with: pip install ViennaRNA")

    structure_evaluation = None

    if vienna is not None:

        structure_evaluation = print_comparison(sequence, sim, sim_energy, hw, vienna)

    scaling_rows = None

    if not skip_scaling:

        _stage("Scaling & Quantum Resource Analysis")

        current_row = {

            "label": f"{len(sequence)} nt (this run)",

            "sequence": sequence,

            "length": len(sequence),

            "candidate_pairs": len(find_candidate_pairs(sequence)),

            "variables": sim["problem"]["num_variables"],

            "qubits": hw["num_physical_qubits"],

            "circuit_depth": hw["circuit_depth"],

            "runtime": sim["runtime"],

            "this_run": True,

        }

        scaling_rows = run_scaling_sweep(
            current_row=current_row,
            lengths=scaling_lengths,
            max_variables=max_variables,
        )

        print_scaling_tree(scaling_rows)

        print_scaling_table(scaling_rows)

    return {

        "sequence": sequence,

        "simulator": sim,

        "simulator_energy": sim_energy,

        "hardware": hw,

        "vienna": vienna,

        "structure_evaluation": structure_evaluation,

        "scaling": scaling_rows,

    }


# ==========================================================
# CLI
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="RNA Sequence -> Predict -> Dot-Bracket -> Energy -> "
                    "IBM Hardware Result -> ViennaRNA Result -> Comparison -> "
                    "Real Energy Evaluation (fc.eval_structure)"
    )

    parser.add_argument(
        "sequence", nargs="?", default=None,
        help="RNA sequence (A/U/G/C). Prompts interactively if omitted."
    )
    parser.add_argument(
        "--real", action="store_true",
        help="Validate on REAL IBM hardware instead of the free noisy "
             "local simulator (requires a saved IBM account -- see "
             "real_hardware_run.py -- and spends real QPU minutes)."
    )
    parser.add_argument(
        "--fetch-job", type=str, default=None, metavar="JOB_ID",
        help="Skip straight to fetching the result of a previously "
             "submitted real-hardware job (e.g. one whose result-fetch "
             "step crashed from a local network drop -- the Job ID is "
             "printed at submission time and logged to "
             "hardware_job_log.jsonl). Does NOT re-run the QAOA "
             "optimization loop; only rebuilds the problem definition "
             "needed to decode the recovered bitstring, then reports "
             "the result. Requires the SAME sequence that produced "
             "the original job."
    )
    parser.add_argument("--max-variables", type=int, default=20)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-vienna", action="store_true",
        help="Skip the ViennaRNA stage (e.g. if the `RNA` package isn't installed)."
    )
    parser.add_argument(
        "--skip-scaling", action="store_true",
        help="Skip the Scaling & Quantum Resource Analysis stage."
    )
    parser.add_argument(
        "--scaling-lengths", type=int, nargs="+", default=None,
        help="RNA lengths to probe for the scaling analysis "
             "(default: config.QUANTUM_SCALING_LENGTHS, i.e. 10 20 30 40)."
    )

    args = parser.parse_args()

    sequence = args.sequence

    if not sequence:
        sequence = input("Enter an RNA sequence (A/U/G/C): ")

    sequence = sequence.strip().upper()

    if not sequence or any(base not in "AUGC" for base in sequence):
        print("Error: sequence must contain only A, U, G, C.")
        sys.exit(1)

    if args.fetch_job:

        from hardware_solver import fetch_job_result

        _stage(f"Recovering IBM Hardware Result (job {args.fetch_job})")

        # Only need the classical problem definition (pairs/matrix)
        # to decode the recovered bitstring -- NOT a QAOA solve, so
        # this is fast and free regardless of --real.
        config = QAOAConfig(max_variables=args.max_variables)
        problem = prepare_quantum_problem(sequence, config)

        hw_run = fetch_job_result(args.fetch_job)

        decoded = decode_solution(
            hw_run["bitstring"], problem["pairs"], problem["matrix"]
        )

        print()
        print(f"Bitstring  : {hw_run['bitstring']}")
        print(f"Dot-Bracket: {decoded['dot_bracket']}")
        print()
        for key, value in decoded["statistics"].items():
            print(f"{key:<20}: {value}")

        return

    real_backend = None

    if args.real:

        from qiskit_ibm_runtime import QiskitRuntimeService
        from hardware_solver import get_real_backend

        service = QiskitRuntimeService()

        real_backend = get_real_backend(service)

        print(f"Selected real backend: {real_backend.name}")

    run_pipeline(
        sequence,
        use_real_hardware=args.real,
        real_backend=real_backend,
        max_variables=args.max_variables,
        shots=args.shots,
        seed=args.seed,
        skip_vienna=args.skip_vienna,
        skip_scaling=args.skip_scaling,
        scaling_lengths=args.scaling_lengths,
    )


if __name__ == "__main__":
    main()