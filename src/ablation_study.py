"""
ablation_study.py

Feature 8 -- Ablation Study.

Disables one QUBO scoring/interaction component at a time and
shows how the predicted RNA structure changes:

    Without GC bonus            -> zero SCORING["gc_bonus_weight"]
    Without loop reward         -> zero SCORING["long_pair_weight"]
                                    (the long_pair_bonus term)
    Without pseudoknot penalty  -> zero INTERACTION["pseudoknot_penalty"]

Each ablation is solved EXACTLY via brute-force enumeration rather
than QAOA/classical-eigensolver, so this script has no Qiskit
dependency and stays fast for small candidate-pair counts. This
keeps the ablation comparison free of solver noise -- any
difference between runs is attributable to the scoring change
itself, not to optimizer variance.

Use a short sequence (a handful of nucleotides) so the candidate
pair count -- and therefore 2^n brute-force enumeration -- stays
small. For longer sequences, either pre-reduce with
problem_reducer.reduce_problem() and brute-force the reduced set,
or swap brute_force_solve() for quantum_solver.solve_classically().
"""

import numpy as np

from config import ABLATIONS
from qubo_builder import build_qubo
from qubo_energy import compute_qubo_energy
from solution_decoder import decode_solution


# ==========================================================
# Exact Brute-Force Solver
# ==========================================================

def brute_force_solve(Q, max_variables=20):
    """
    Exactly minimize E(x) = x^T Q x over all 2^n binary vectors.

    Vectorized with numpy so it comfortably handles the variable
    counts produced by short RNA sequences (n <= ~20).

    Returns
    -------
    best_bitstring : list of int
    best_energy : float
    """

    n = Q.shape[0]

    if n > max_variables:
        raise ValueError(
            f"brute_force_solve: {n} variables exceeds max_variables="
            f"{max_variables}. Use a shorter sequence, pre-reduce the "
            f"candidate pairs, or use a QAOA/classical eigensolver "
            f"instead (see quantum_solver.solve_classically)."
        )

    if n == 0:
        return [], 0.0

    # All 2^n bitstrings as rows of a (2^n, n) matrix.
    all_bits = ((np.arange(2 ** n)[:, None] & (1 << np.arange(n))) > 0).astype(float)

    # Batched x^T Q x for every row at once.
    energies = np.einsum("bi,ij,bj->b", all_bits, Q, all_bits)

    best_idx = int(np.argmin(energies))

    best_bitstring = all_bits[best_idx].astype(int).tolist()

    best_energy = float(energies[best_idx])

    return best_bitstring, best_energy


# ==========================================================
# Run One Ablation
# ==========================================================

def run_ablation(sequence, ablation_key):
    """
    Build the QUBO for one ablation configuration, solve it
    exactly, and decode the resulting structure.
    """

    ablation = ABLATIONS[ablation_key]

    from config import SCORING, INTERACTION

    scoring_weights = {**SCORING, **ablation["scoring_overrides"]}
    interaction_weights = {**INTERACTION, **ablation["interaction_overrides"]}

    Q, scored_pairs = build_qubo(
        sequence,
        scoring_weights=scoring_weights,
        interaction_weights=interaction_weights
    )

    bitstring, energy = brute_force_solve(Q)

    decoded = decode_solution(bitstring, scored_pairs, Q)

    return {

        "key": ablation_key,

        "label": ablation["label"],

        "bitstring": bitstring,

        "energy": round(energy, 4),

        "decoded": decoded,

    }


# ==========================================================
# Run Full Study
# ==========================================================

def run_ablation_study(sequence, ablation_keys=None):
    """
    Run every configured ablation (baseline plus each single-term
    removal) against the same sequence.

    Returns
    -------
    list of dict, one per ablation (see run_ablation()).
    """

    if ablation_keys is None:
        ablation_keys = list(ABLATIONS.keys())

    results = []

    for key in ablation_keys:

        print(f"Running ablation: {ABLATIONS[key]['label']} ...")

        results.append(run_ablation(sequence, key))

    return results


# ==========================================================
# Reporting
# ==========================================================

def print_ablation_table(results):

    baseline = next((r for r in results if r["key"] == "baseline"), results[0])

    print()
    print("=" * 100)
    print("Ablation Study")
    print("=" * 100)
    print()

    header = (
        f"{'Configuration':<38}"
        f"{'Energy':<12}"
        f"{'Selected':<10}"
        f"{'GC':<6}"
        f"{'AU':<6}"
        f"{'GU':<6}"
        f"{'Dot-Bracket'}"
    )

    print(header)
    print("-" * 100)

    for r in results:

        stats = r["decoded"]["statistics"]

        print(
            f"{r['label']:<38}"
            f"{r['energy']:<12.3f}"
            f"{stats['selected_pairs']:<10}"
            f"{stats['gc_pairs']:<6}"
            f"{stats['au_pairs']:<6}"
            f"{stats['gu_pairs']:<6}"
            f"{r['decoded']['dot_bracket']}"
        )

    print("-" * 100)
    print()

    print("Interpretation")
    print("-" * 100)

    for r in results:

        if r["key"] == "baseline":
            continue

        delta_energy = r["energy"] - baseline["energy"]

        delta_pairs = (
            r["decoded"]["statistics"]["selected_pairs"]
            - baseline["decoded"]["statistics"]["selected_pairs"]
        )

        print(
            f"{r['label']}: "
            f"energy shifted by {delta_energy:+.3f} vs baseline, "
            f"{delta_pairs:+d} selected pairs "
            f"({baseline['decoded']['statistics']['selected_pairs']} -> "
            f"{r['decoded']['statistics']['selected_pairs']})."
        )

    print()


def explain_component(key):
    """
    Short, fixed explanation of what removing this term should do
    biologically/structurally -- printed alongside the numeric
    table so the ablation table's story is spelled out explicitly.
    """

    explanations = {
        "no_gc_bonus": (
            "Removing the GC bonus takes away the extra reward GC/CG "
            "pairs get on top of their (already favorable) pairing "
            "energy. Expect fewer GC pairs to be selected relative to "
            "AU/GU pairs, and a less GC-dominated stem composition."
        ),
        "no_loop_reward": (
            "Removing the loop reward (long_pair_bonus) stops rewarding "
            "pairs that span a larger loop. Expect the solver to favor "
            "shorter-range, tighter hairpins over long-range pairs, "
            "since long-range pairs lose their main incentive."
        ),
        "no_pseudoknot_penalty": (
            "Removing the pseudoknot penalty lets crossing base pairs "
            "coexist without an energy cost. Expect more crossing pairs "
            "to survive optimization -- i.e. structures that a standard "
            "nested (pseudoknot-free) folding model would consider "
            "invalid."
        ),
    }

    return explanations.get(key, "")


if __name__ == "__main__":

    # Short sequence -- keeps candidate-pair count small enough for
    # exact brute-force enumeration (see brute_force_solve()).
    sequence = "GUCAAAGAUAAC"

    print(f"Sequence: {sequence} ({len(sequence)} nt)")
    print()

    results = run_ablation_study(sequence)

    print_ablation_table(results)

    print("=" * 100)
    print("Component Explanations")
    print("=" * 100)
    print()

    for r in results:

        if r["key"] == "baseline":
            continue

        print(f"[{r['label']}]")
        print(explain_component(r["key"]))
        print()