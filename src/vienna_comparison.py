"""
vienna_comparison.py

Feature 3 -- ViennaRNA Comparison.

The challenge asks participants to benchmark against ViennaRNA's
classical MFE (minimum free energy) folding. This script folds the
same sequence with ViennaRNA (RNA.fold, exactly as used in
benchmark.py / test.py) and lines it up against the QAOA
simulator and hardware results.

IMPORTANT UNIT CAVEAT
----------------------
ViennaRNA's energy is a real thermodynamic MFE in kcal/mol. This
project's QUBO objective (E = x^T Q x, see qubo_energy.py) is a
*proxy* score built from config.SCORING / config.INTERACTION
weights -- it is NOT calibrated to kcal/mol. The "Gap" column in
the first table below is therefore each method's own objective
minus ViennaRNA's MFE, on whatever scale that method reports --
useful for seeing which method's structure is "furthest" from
ViennaRNA's ranking in relative terms, but not a literal
energy-unit comparison.

REAL ENERGY EVALUATION (fc.eval_structure)
-------------------------------------------
To get a directly comparable, real kcal/mol number, this script
also evaluates every predicted structure (QAOA simulator, hardware,
and ViennaRNA's own MFE structure) with ViennaRNA's own energy
model, via:

    RNA.fold_compound(sequence).eval_structure(candidate_structure)

This scores each candidate DOT-BRACKET STRING under ViennaRNA's
nearest-neighbor thermodynamic model, regardless of which method
produced it. Comparing that number to ViennaRNA's own MFE energy
(the true minimum) gives an honest, apples-to-apples "how good is
this structure really" energy gap -- see evaluate_structure_energy()
and print_energy_evaluation_table() below.

Requires the `RNA` (ViennaRNA) package and, for the QAOA rows,
Qiskit + this project's qaoa_solver.py -- neither is installed in
this sandbox, so this script has not been executed here.
"""

import csv
import os

import RNA

from qaoa_solver import prepare_quantum_problem, QAOAConfig, run_qaoa, Timer
from problem_analyzer import analyze_problem, select_qaoa_parameters
from hardware_solver import get_small_test_backend, run_qaoa_hardware
from solution_decoder import decode_solution
from qubo_energy import compute_qubo_energy


# ==========================================================
# ViennaRNA Baseline
# ==========================================================

def fold_with_vienna(sequence):
    """
    Fold with ViennaRNA's classical MFE algorithm.

    Returns
    -------
    dict : {"method": str, "dot_bracket": str, "energy": float}
    """

    structure, mfe = RNA.fold(sequence)

    return {

        "method": "ViennaRNA",

        "dot_bracket": structure,

        "energy": round(mfe, 3),

    }


# ==========================================================
# Real Energy Evaluation -- fc.eval_structure()
# ==========================================================

def evaluate_structure_energy(sequence, dot_bracket):
    """
    Evaluate the REAL ViennaRNA thermodynamic free energy of a
    given (predicted) dot-bracket structure, using:

        RNA.fold_compound(sequence).eval_structure(dot_bracket)

    Unlike RNA.fold() (which searches for the minimum-free-energy
    structure), eval_structure() scores a SPECIFIC structure you
    hand it -- exactly what's needed to ask "how good, in real
    kcal/mol, is the structure QAOA/hardware actually predicted?"

    A QAOA/hardware bitstring can, in principle, decode into a
    dot-bracket string ViennaRNA's notation can't represent (e.g.
    crossing/pseudoknotted pairs, since plain dot-bracket notation
    is nested-only, or two pairs sharing a nucleotide if the
    conflict penalty didn't fully rule that out). Rather than let
    ViennaRNA raise an opaque error in that case, this function
    checks for those cases up front and reports them as an
    explicit "invalid" result instead of crashing.

    Parameters
    ----------
    sequence : str
    dot_bracket : str
        Same length as `sequence`.

    Returns
    -------
    dict
        {
            "dot_bracket": str,
            "energy": float or None,   # kcal/mol; None if invalid
            "valid": bool,
            "error": str or None,
        }
    """

    if len(dot_bracket) != len(sequence):

        return {

            "dot_bracket": dot_bracket,

            "energy": None,

            "valid": False,

            "error": (
                f"Length mismatch: structure has {len(dot_bracket)} "
                f"characters, sequence has {len(sequence)}."
            ),

        }

    if dot_bracket.count("(") != dot_bracket.count(")"):

        return {

            "dot_bracket": dot_bracket,

            "energy": None,

            "valid": False,

            "error": (
                "Unbalanced brackets -- this usually means the QUBO "
                "solution selected crossing (pseudoknotted) or "
                "conflicting pairs that plain dot-bracket notation "
                "can't represent. ViennaRNA's eval_structure() only "
                "accepts well-formed, nested structures."
            ),

        }

    try:

        fc = RNA.fold_compound(sequence)

        energy = fc.eval_structure(dot_bracket)

        return {

            "dot_bracket": dot_bracket,

            "energy": round(energy, 3),

            "valid": True,

            "error": None,

        }

    except Exception as exc:

        return {

            "dot_bracket": dot_bracket,

            "energy": None,

            "valid": False,

            "error": str(exc),

        }


def add_energy_evaluation(rows, sequence, mfe_energy):
    """
    Mutates `rows` in place, adding, to every row:
        "eval_structure_energy" : real kcal/mol energy of that
                                    row's dot_bracket (or None)
        "eval_structure_valid"  : bool
        "eval_structure_error"  : str or None
        "gap_to_mfe"            : eval_structure_energy - mfe_energy
                                    (real kcal/mol, or None if
                                    the structure was invalid)

    This is what makes `fc.eval_structure(candidate_structure)`
    actually show up in the report, per-method, alongside the gap
    against ViennaRNA's true MFE.
    """

    for row in rows:

        result = evaluate_structure_energy(sequence, row["dot_bracket"])

        row["eval_structure_energy"] = result["energy"]

        row["eval_structure_valid"] = result["valid"]

        row["eval_structure_error"] = result["error"]

        if result["valid"]:
            row["gap_to_mfe"] = round(result["energy"] - mfe_energy, 3)
        else:
            row["gap_to_mfe"] = None

    return rows


# ==========================================================
# QAOA Rows (Simulator + Hardware)
# ==========================================================

def fold_with_qaoa(sequence, hardware_backend=None, shots=4096, seed=42):
    """
    Fold with this project's QAOA pipeline, both on the exact
    simulator and on a noisy backend. Mirrors hardware_comparison.py.

    Returns
    -------
    list of dict : [simulator_row, hardware_row]
    """

    config = QAOAConfig()

    problem = prepare_quantum_problem(sequence, config)

    analysis = analyze_problem(problem)

    adaptive_params = select_qaoa_parameters(analysis)

    Q = problem["matrix"]

    # --- Simulator ---

    sim_result, _ = run_qaoa(problem, config, adaptive_params, seed=seed)

    sim_bitstring = sim_result.x.astype(int).tolist()

    sim_decoded = decode_solution(sim_bitstring, problem["pairs"], Q)

    simulator_row = {

        "method": "QAOA Simulator",

        "dot_bracket": sim_decoded["dot_bracket"],

        "energy": round(compute_qubo_energy(sim_bitstring, Q), 3),

    }

    # --- Hardware ---

    if hardware_backend is None:
        hardware_backend = get_small_test_backend(
            num_qubits=problem["num_variables"] + 2
        )

    hw_run = run_qaoa_hardware(
        problem, hardware_backend,
        reps=adaptive_params["reps"],
        max_iterations=adaptive_params["iterations"],
        optimizer_name=adaptive_params["optimizer"],
        shots=shots, seed=seed,
    )

    hw_decoded = decode_solution(hw_run["bitstring"], problem["pairs"], Q)

    hardware_row = {

        "method": "IBM Hardware",

        "dot_bracket": hw_decoded["dot_bracket"],

        "energy": round(compute_qubo_energy(hw_run["bitstring"], Q), 3),

    }

    return [simulator_row, hardware_row]


# ==========================================================
# Build Comparison Table
# ==========================================================

def build_comparison(sequence, hardware_backend=None):

    vienna_row = fold_with_vienna(sequence)

    qaoa_rows = fold_with_qaoa(sequence, hardware_backend)

    rows = [vienna_row] + qaoa_rows

    reference_energy = vienna_row["energy"]

    for row in rows:
        row["gap"] = round(abs(row["energy"] - reference_energy), 3)

    # Real, directly-comparable kcal/mol evaluation of every
    # candidate structure via ViennaRNA's own energy model
    # (fc.eval_structure) -- see the module docstring above.
    add_energy_evaluation(rows, sequence, mfe_energy=vienna_row["energy"])

    return rows


def print_comparison_table(rows, sequence):

    print()
    print("=" * 80)
    print("ViennaRNA Comparison (QUBO-scale objectives)")
    print("=" * 80)
    print(f"Sequence: {sequence}")
    print()

    print(f"{'Method':<20}{'Energy':<12}{'Gap':<10}{'Dot-Bracket'}")
    print("-" * 80)

    for row in rows:
        print(
            f"{row['method']:<20}"
            f"{row['energy']:<12.2f}"
            f"{row['gap']:<10.2f}"
            f"{row['dot_bracket']}"
        )

    print("-" * 80)
    print()
    print("Note: energies here are on each method's own scale -- see the")
    print("unit caveat in this file's module docstring before treating")
    print("'Gap' as a literal kcal/mol difference. For a real, directly")
    print("comparable kcal/mol evaluation, see the table below.")
    print()


def print_energy_evaluation_table(rows, sequence):
    """
    The actual `fc.eval_structure(candidate_structure)` report:
    for every method's predicted dot-bracket structure, the real
    ViennaRNA free energy of THAT structure, and its gap against
    the true MFE -- all in real kcal/mol, directly comparable
    across rows.
    """

    print()
    print("=" * 90)
    print("Real ViennaRNA Energy Evaluation -- fc.eval_structure()")
    print("=" * 90)
    print(f"Sequence: {sequence}")
    print()
    print(
        "Every number below comes from "
        "RNA.fold_compound(sequence).eval_structure(structure) -- "
        "the real thermodynamic free energy of each method's "
        "predicted structure, all on the same kcal/mol scale."
    )
    print()

    print(f"{'Method':<20}{'Structure':<50}{'Energy (kcal/mol)':<20}{'Gap to MFE'}")
    print("-" * 90)

    for row in rows:

        energy_display = (
            f"{row['eval_structure_energy']:.2f}"
            if row["eval_structure_valid"] else "invalid"
        )

        gap_display = (
            f"{row['gap_to_mfe']:+.2f}"
            if row["gap_to_mfe"] is not None else "--"
        )

        print(
            f"{row['method']:<20}"
            f"{row['dot_bracket']:<50}"
            f"{energy_display:<20}"
            f"{gap_display}"
        )

        if not row["eval_structure_valid"]:
            print(f"    -> {row['eval_structure_error']}")

    print("-" * 90)
    print()
    print(
        "Gap to MFE = eval_structure(predicted structure) - "
        "eval_structure(ViennaRNA's MFE structure). 0.00 means the "
        "predicted structure IS the true minimum-free-energy "
        "structure; a positive gap is a real, valid structure that's "
        "just thermodynamically less stable than the true optimum, "
        "measured in actual kcal/mol -- unlike the QUBO-scale 'Gap' "
        "in the table above."
    )
    print()


def print_structure_energy_blocks(rows, sequence):
    """
    Per-structure block report of the exact
    fc.eval_structure(candidate_structure) call and its gap to
    ViennaRNA's MFE, one block per method -- e.g.:

        QAOA Simulator Structure
        ((((....))))

        ViennaRNA eval_structure()
        -0.80 kcal/mol

        Energy Gap (vs. MFE)
        +0.50 kcal/mol

    This is a more scannable companion to
    print_energy_evaluation_table() (same underlying numbers,
    computed by evaluate_structure_energy(), just laid out as
    blocks instead of table rows).
    """

    print()
    print("=" * 60)
    print("Structure Energy Evaluation (fc.eval_structure)")
    print("=" * 60)
    print(f"Sequence: {sequence}")
    print()

    for row in rows:

        print(f"{row['method']} Structure")
        print(row["dot_bracket"])
        print()

        print("ViennaRNA eval_structure()")

        if row["eval_structure_valid"]:
            print(f"{row['eval_structure_energy']:.2f} kcal/mol")
        else:
            print(f"invalid -- {row['eval_structure_error']}")

        print()

        print("Energy Gap (vs. MFE)")

        if row["gap_to_mfe"] is not None:
            print(f"{row['gap_to_mfe']:+.2f} kcal/mol")
        else:
            print("--")

        print()
        print("-" * 60)
        print()


def save_comparison_csv(rows, sequence, path="results/vienna_comparison.csv"):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["sequence", sequence])
        writer.writerow([
            "method", "dot_bracket",
            "qubo_scale_energy", "qubo_scale_gap",
            "eval_structure_energy_kcal_mol", "gap_to_mfe_kcal_mol",
            "eval_structure_valid", "eval_structure_error",
        ])

        for row in rows:
            writer.writerow([
                row["method"],
                row["dot_bracket"],
                row["energy"],
                row["gap"],
                row["eval_structure_energy"],
                row["gap_to_mfe"],
                row["eval_structure_valid"],
                row["eval_structure_error"] or "",
            ])

    print(f"Saved: {path}")


if __name__ == "__main__":

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    rows = build_comparison(sequence)

    print_comparison_table(rows, sequence)

    print_energy_evaluation_table(rows, sequence)

    print_structure_energy_blocks(rows, sequence)

    save_comparison_csv(rows, sequence)