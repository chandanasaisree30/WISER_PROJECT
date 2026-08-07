"""
solution_decoder.py

Decode a binary QUBO solution into
RNA base pairs, dot-bracket notation,
and basic statistics.
"""

import numpy as np
from scoring import score_all_pairs
from qubo_energy import compute_energy_breakdown
from config import INTERACTION as _DEFAULT_INTERACTION


# ==========================================================
# Pseudoknot Reporting
# ==========================================================
#
# interaction_graph.classify_interaction() already labels every
# pair of candidate pairs as STEM, CONFLICT, PSEUDOKNOT, or
# INDEPENDENT. What it doesn't say is what that label actually
# MEANS for the final structure -- whether crossing (pseudoknotted)
# pairs can never appear at all, or whether they're just made less
# attractive and can still show up if the QUBO math favors them.
# The two functions below answer that, for the report.

def detect_pseudoknots(selected_pairs):
    """
    Find every crossing pair among the SELECTED base pairs in a
    decoded solution -- i.e. actual pseudoknots present in the
    final structure, using the same crossing definition
    interaction_graph.classify_interaction() uses:

        (i1 < i2 < j1 < j2) or (i2 < i1 < j2 < j1)

    This matters because plain dot-bracket notation is nesting-only
    and silently can't represent crossing pairs -- decode_solution()
    still writes "(" / ")" at every selected position regardless, so
    a pseudoknotted solution's dot-bracket string looks "valid" at a
    glance even though it isn't really representing the structure
    correctly. This is the only reliable way to see whether any
    pseudoknots actually made it into the solution.

    Parameters
    ----------
    selected_pairs : list of (i, j) tuples
        The pairs a solution actually selected (bit == 1).

    Returns
    -------
    list of ((i1, j1), (i2, j2)) tuples, one per crossing pair found.
    Empty list if the structure is fully nested (no pseudoknots).
    """

    crossing = []

    for idx1 in range(len(selected_pairs)):

        for idx2 in range(idx1 + 1, len(selected_pairs)):

            i1, j1 = selected_pairs[idx1]
            i2, j2 = selected_pairs[idx2]

            if (i1 < i2 < j1 < j2) or (i2 < i1 < j2 < j1):

                crossing.append((selected_pairs[idx1], selected_pairs[idx2]))

    return crossing


def explain_pseudoknot_policy(interaction_weights=None):
    """
    Explain, in plain language, how the current QUBO weights treat
    crossing (pseudoknotted) base pairs: effectively EXCLUDED (the
    penalty is large enough that they're never worth selecting in
    practice) or merely PENALIZED (a soft cost that discourages but
    does not forbid them).

    Nothing in this pipeline is a true hard constraint -- CONFLICT
    (shared-nucleotide) pairs and PSEUDOKNOT (crossing) pairs are
    BOTH just off-diagonal QUBO weights (see
    interaction_graph.classify_interaction()). The difference is
    only in how large those weights are relative to each other and
    to the scoring terms: conflict_penalty is set high enough to be
    a de facto exclusion (two pairs sharing a nucleotide is
    physically impossible, so it should never be worth violating),
    while pseudoknot_penalty is deliberately smaller -- crossing
    pairs are biologically real (just unusual, and unsupported by
    plain dot-bracket notation), so the model only discourages them.

    Parameters
    ----------
    interaction_weights : dict or None
        Override for config.INTERACTION (e.g. from an ablation run
        like ablation_study.py's "no_pseudoknot_penalty"). Falls
        back to config.INTERACTION when None.

    Returns
    -------
    dict : {
        "policy": "excluded" | "penalized" | "unpenalized",
        "pseudoknot_penalty": float,
        "conflict_penalty": float,
        "explanation": str,
    }
    """

    weights = (
        interaction_weights
        if interaction_weights is not None
        else _DEFAULT_INTERACTION
    )

    penalty = weights.get("pseudoknot_penalty", 0.0)
    conflict = weights.get("conflict_penalty", 0.0)

    if penalty <= 0.0:

        policy = "unpenalized"

        explanation = (
            f"pseudoknot_penalty is {penalty}, so crossing base pairs "
            f"cost nothing extra in the QUBO. They are neither excluded "
            f"nor penalized -- treated exactly like two pairs that don't "
            f"interact at all."
        )

    elif conflict > 0 and penalty >= conflict:

        policy = "excluded"

        explanation = (
            f"pseudoknot_penalty ({penalty}) is as large as or larger "
            f"than conflict_penalty ({conflict}) -- the weight used to "
            f"keep physically impossible, shared-nucleotide pairs out of "
            f"the solution. At that weight, crossing pairs are "
            f"effectively excluded in practice: it is essentially never "
            f"worth the QUBO cost to select them, even though nothing in "
            f"the model forbids them outright."
        )

    else:

        policy = "penalized"

        explanation = (
            f"pseudoknot_penalty ({penalty}) adds a soft cost to the "
            f"QUBO for every pair of crossing base pairs -- discouraging "
            f"but not forbidding them. This is softer than CONFLICT "
            f"(shared-nucleotide) pairs, which use a much larger "
            f"conflict_penalty ({conflict}) and are effectively excluded. "
            f"A pseudoknot can still appear in the final structure if its "
            f"biological score outweighs this penalty."
        )

    return {

        "policy": policy,

        "pseudoknot_penalty": penalty,

        "conflict_penalty": conflict,

        "explanation": explanation,

    }


def decode_solution(binary_solution, scored_pairs, Q=None, interaction_weights=None):
    """
    Decode a binary solution into RNA structure information.

    Parameters
    ----------
    binary_solution : list of 0/1
    scored_pairs : list
        Output of scoring.score_all_pairs() (or a reduced subset).
    Q : ndarray or None
        The QUBO matrix used to build this solution's problem. When
        provided, the returned dict also includes "qubo_energy",
        "linear_energy", and "quadratic_energy" (E = x^T Q x),
        computed directly from the bitstring rather than relying
        on a solver's reported objective. When None, those three
        keys are set to None -- callers that need them (e.g.
        report_generator.print_report) should pass Q.
    interaction_weights : dict or None
        Override for config.INTERACTION, forwarded to
        explain_pseudoknot_policy() so the pseudoknot explanation in
        the report matches whatever weights actually built this
        solution's QUBO (e.g. an ablation_study.py run with
        pseudoknot_penalty zeroed out). Falls back to
        config.INTERACTION when None.
    """

    x = np.array(binary_solution, dtype=float)

    # ----------------------------------------------------
    # Determine RNA sequence length
    # ----------------------------------------------------

    sequence_length = 0

    for pair in scored_pairs:
        i, j = pair["pair"]
        sequence_length = max(sequence_length, i, j)

    sequence_length += 1

    # ----------------------------------------------------
    # Decode selected pairs
    # ----------------------------------------------------

    selected_pairs = []

    dot = ["."] * sequence_length

    pair_details = []

    gc = 0
    au = 0
    gu = 0

    total_distance = 0
    total_loop = 0

    for bit, pair in zip(binary_solution, scored_pairs):

        if bit != 1:
            continue

        i, j = pair["pair"]

        dot[i] = "("
        dot[j] = ")"

        selected_pairs.append(pair["pair"])

        pair_details.append(pair)

        total_distance += pair["distance"]
        total_loop += pair["loop_size"]

        if pair["is_gc"]:
            gc += 1

        elif pair["is_au"]:
            au += 1

        elif pair["is_wobble"]:
            gu += 1

    n_selected = max(len(selected_pairs), 1)

    # ----------------------------------------------------
    # Statistics
    # ----------------------------------------------------

    statistics = {

        "sequence_length": sequence_length,

        "candidate_pairs": len(scored_pairs),

        "selected_pairs": len(selected_pairs),

        "gc_pairs": gc,

        "au_pairs": au,

        "gu_pairs": gu,

        "average_distance":
            round(total_distance / n_selected, 2),

        "average_loop":
            round(total_loop / n_selected, 2)

    }

    # ----------------------------------------------------
    # QUBO Energy (Feature 2: E = x^T Q x)
    # ----------------------------------------------------

    if Q is not None:

        energy_breakdown = compute_energy_breakdown(binary_solution, Q)

    else:

        energy_breakdown = {
            "linear_energy": None,
            "quadratic_energy": None,
            "total_energy": None,
        }

    # ----------------------------------------------------
    # Pseudoknots: what the model does, and what actually happened
    # ----------------------------------------------------

    pseudoknot_policy = explain_pseudoknot_policy(interaction_weights)

    pseudoknots_found = detect_pseudoknots(selected_pairs)

    pseudoknot_report = {

        **pseudoknot_policy,

        "count": len(pseudoknots_found),

        "pairs": pseudoknots_found,

    }

    # ----------------------------------------------------
    # Return decoded solution
    # ----------------------------------------------------

    return {

        "sequence_length": sequence_length,

        "dot_bracket": "".join(dot),

        "selected_pairs": selected_pairs,

        "statistics": statistics,

        "pair_details": pair_details,

        "qubo_energy": energy_breakdown["total_energy"],

        "linear_energy": energy_breakdown["linear_energy"],

        "quadratic_energy": energy_breakdown["quadratic_energy"],

        "pseudoknots": pseudoknot_report,

    }


def print_pseudoknot_report(decoded):
    """
    Pretty-print the "pseudoknots" section of a decode_solution()
    result: whether the model excludes or merely penalizes them,
    and whether any actually made it into this particular solution.
    """

    report = decoded["pseudoknots"]

    print("Pseudoknot Handling")
    print("-" * 60)
    print(f"Policy  : {report['policy'].upper()}")
    print(report["explanation"])
    print()

    if report["count"] == 0:

        print("This solution contains no pseudoknots -- all selected "
              "pairs are properly nested.")

    else:

        print(f"This solution DOES contain {report['count']} crossing "
              f"pair(s) -- i.e. real pseudoknots survived optimization "
              f"despite the penalty. Note the dot-bracket string above "
              f"still shows them as plain '(' / ')' characters, since "
              f"that notation can't represent crossings; the actual "
              f"crossing pairs are:")

        for pair_a, pair_b in report["pairs"]:
            print(f"  {pair_a}  x  {pair_b}")

    print()


# ==========================================================
# Example
# ==========================================================

if __name__ == "__main__":

    from qubo_builder import build_qubo

    sequence = "AUGCGCUA"

    Q, scored = build_qubo(sequence)

    sample_solution = [

        1 if i % 2 == 0 else 0

        for i in range(len(scored))

    ]

    result = decode_solution(

        sample_solution,

        scored,

        Q

    )

    print("\nDecoded Solution\n")

    print("Sequence Length:")
    print(result["sequence_length"])

    print()

    print("Selected Pairs:")
    print(result["selected_pairs"])

    print()

    print("Dot-Bracket:")
    print(result["dot_bracket"])

    print()

    print("Statistics")

    for k, v in result["statistics"].items():
        print(f"{k:20}: {v}")

    print()

    print("QUBO Energy:", result["qubo_energy"])
    print("Linear Energy:", result["linear_energy"])
    print("Quadratic Energy:", result["quadratic_energy"])

    print()

    print_pseudoknot_report(result)