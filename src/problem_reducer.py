"""
problem_reducer.py

Adaptive Conflict-Aware Multi-Objective Reducer (ACAMOR)

This module reduces the RNA folding optimization problem
before constructing the QUBO.

The reducer simultaneously considers

• Biological score
• Conflict degree
• Stem support
• Pseudoknot penalty

Unlike a simple Top-K ranking,
priorities are recomputed after every selected variable.

This produces a much cleaner optimization problem
for QAOA.
"""

from scoring import score_all_pairs
from interaction_graph import build_interaction_graph
# -------------------------------------------------
# Beam Search Parameters
# -------------------------------------------------

BEAM_WIDTH = 3

# ----------------------------------------------------
# Multi-objective weights
# ----------------------------------------------------

OBJECTIVE_WEIGHTS = {

    "score": 0.40,

    "stem": 0.25,

    "conflict": 0.20,

    "pseudoknot": 0.15

}


# ----------------------------------------------------
# Compute interaction metrics
# ----------------------------------------------------

def compute_metrics(pair, adjacency):

    """
    Compute graph metrics for one candidate pair.
    """

    conflict_degree = 0

    pseudoknot_degree = 0

    stem_support = 0

    for edge in adjacency.get(pair["pair"], []):

        if edge["pair1"] != pair["pair"] \
           and edge["pair2"] != pair["pair"]:

            continue

        relation = edge["relation"]

        if relation == "CONFLICT":

            conflict_degree += 1

        elif relation == "PSEUDOKNOT":

            pseudoknot_degree += 1

        elif relation == "STEM":

            stem_support += 1

    return {

        "conflict_degree": conflict_degree,

        "pseudoknot_degree": pseudoknot_degree,

        "stem_support": stem_support

    }


# ----------------------------------------------------
# Normalize any metric into [0,1]
# ----------------------------------------------------

def normalize(values):

    """
    Min-Max normalization.
    """

    if len(values) == 0:

        return []

    minimum = min(values)

    maximum = max(values)

    if maximum == minimum:

        return [1.0 for _ in values]

    return [

        (v - minimum) / (maximum - minimum)

        for v in values

    ]
# ----------------------------------------------------
# Compute normalized priorities
# ----------------------------------------------------

def assign_priorities(candidates):
    """
    Assign a normalized multi-objective priority
    to every candidate pair.

    Objectives
    ----------
    ↑ Biological score
    ↑ Stem support

    ↓ Conflict degree
    ↓ Pseudoknot degree
    """

    # -----------------------------
    # Collect raw values
    # -----------------------------

    scores = [p["score"] for p in candidates]

    stems = [p["stem_support"] for p in candidates]

    conflicts = [p["conflict_degree"] for p in candidates]

    pseudoknots = [p["pseudoknot_degree"] for p in candidates]

    # -----------------------------
    # Normalize
    # -----------------------------

    score_norm = normalize(scores)

    stem_norm = normalize(stems)

    conflict_norm = normalize(conflicts)

    pseudo_norm = normalize(pseudoknots)

    # -----------------------------
    # Compute priority
    # -----------------------------

    for i, pair in enumerate(candidates):

        priority = (
            OBJECTIVE_WEIGHTS["score"] * score_norm[i]
            + OBJECTIVE_WEIGHTS["stem"] * stem_norm[i]
            - OBJECTIVE_WEIGHTS["conflict"] * conflict_norm[i]
            - OBJECTIVE_WEIGHTS["pseudoknot"] * pseudo_norm[i]
        )

        # Small biological bonuses

        # -----------------------------------------
# Small biological bonuses
# -----------------------------------------

        gc_bonus = 0.02 * pair["stem_support"]

        if pair["is_gc"]:
            priority += 0.05 + gc_bonus

        elif pair["is_au"]:
            priority += 0.03

        elif pair["is_wobble"]:
            priority += 0.01

# Longer pairs slightly preferred

        priority += 0.002 * pair["distance"]

# -----------------------------------------
# Effective Priority (Look-ahead)
#
# Candidates that conflict with many others
# become less attractive.
# -----------------------------------------

        effective_priority = priority / (
            1.0 + 0.08 * pair["conflict_degree"]
        )

        pair["raw_priority"] = round(priority, 4)
        pair["priority"] = round(effective_priority, 4)

    return candidates


# ----------------------------------------------------
# Recompute metrics dynamically
# ----------------------------------------------------
def recompute_metrics(candidates, adjacency):
    """
    Recompute graph metrics after each greedy selection.
    """

    remaining_pairs = {
        pair["pair"]
        for pair in candidates
    }

    for pair in candidates:

        conflict_degree = 0
        pseudoknot_degree = 0
        stem_support = 0

        for edge in adjacency.get(pair["pair"], []):

            other = (
                edge["pair2"]
                if edge["pair1"] == pair["pair"]
                else edge["pair1"]
            )

            # Ignore neighbours already removed
            if other not in remaining_pairs:
                continue

            relation = edge["relation"]

            if relation == "CONFLICT":
                conflict_degree += 1

            elif relation == "PSEUDOKNOT":
                pseudoknot_degree += 1

            elif relation == "STEM":
                stem_support += 1

        pair["conflict_degree"] = conflict_degree
        pair["pseudoknot_degree"] = pseudoknot_degree
        pair["stem_support"] = stem_support

    return assign_priorities(candidates)
# ----------------------------------------------------
# Remove conflicting candidates
# ----------------------------------------------------

def remove_conflicting_pair(selected_pair,
                            candidates,
                            interactions):
    """
    Remove all candidates that conflict with
    the selected base pair.
    """

    conflicts = set()

    for edge in interactions:

        if edge["relation"] != "CONFLICT":
            continue

        if edge["pair1"] == selected_pair:
            conflicts.add(edge["pair2"])

        elif edge["pair2"] == selected_pair:
            conflicts.add(edge["pair1"])

    remaining = []

    for pair in candidates:

        if pair["pair"] == selected_pair:
            continue

        if pair["pair"] in conflicts:
            continue

        remaining.append(pair)

    return remaining

def build_adjacency(interactions):
    """
    Build an adjacency dictionary for fast graph lookup.
    """

    adjacency = {}

    for edge in interactions:

        adjacency.setdefault(edge["pair1"], []).append(edge)
        adjacency.setdefault(edge["pair2"], []).append(edge)

    return adjacency

# ----------------------------------------------------
# Stem Extension Bonus
# ----------------------------------------------------

def compute_stem_extension_bonus(candidate, selected):
    """
    Reward candidates that extend an already
    selected RNA stem.

    If (i,j) is selected, then

        (i+1,j-1)
        (i-1,j+1)

    receive a bonus.
    """

    if not selected:
        return 0

    i, j = candidate["pair"]

    bonus = 0

    for pair in selected:

        a, b = pair["pair"]

        if abs(i - a) == 1 and abs(j - b) == 1:
            bonus += 1

    return bonus

def simulate_future_score(
    candidate,
    candidates,
    interactions
):
    """
    Simulate selecting one candidate.

    Higher score means a better
    future search space.
    """

    remaining = remove_conflicting_pair(
        candidate["pair"],
        candidates,
        interactions
    )

    if not remaining:
        return 0

    future_score = 0

    for pair in remaining:

        future_score += pair.get("priority", 0)

        future_score += 0.03 * pair.get("stem_support", 0)

        future_score -= 0.01 * pair.get("conflict_degree", 0)

        future_score -= 0.005 * pair.get("pseudoknot_count", 0)

    return future_score
# ----------------------------------------------------
# Adaptive Conflict-Aware Multi-Objective Reduction
# ----------------------------------------------------
def reduce_problem(sequence,
                   max_variables=20):
    """
    Adaptive Conflict-Aware Multi-Objective
    Greedy Reduction (ACAMOR).

    Dynamic version:
    After every selected variable we
    rebuild the interaction graph and
    recompute all graph statistics.
    """

    # -------------------------------------------------
    # Initial candidates
    # -------------------------------------------------

    candidates = score_all_pairs(sequence)

    selected = []

    iteration = 1

    # -------------------------------------------------
    # Dynamic greedy reduction
    # -------------------------------------------------

    while candidates and len(selected) < max_variables:

        # ---------------------------------------------
        # Build graph for CURRENT candidates
        # ---------------------------------------------

        interactions = build_interaction_graph(candidates)
        adjacency = build_adjacency(interactions)

        # ---------------------------------------------
        # Recompute metrics
        # ---------------------------------------------

        for pair in candidates:

            metrics = compute_metrics(
                pair,
                adjacency
            )

            pair.update(metrics)

        # ---------------------------------------------
        # Recompute priorities
        # ---------------------------------------------

        candidates = assign_priorities(candidates)

        # ---------------------------------------------
        # Stem-extension bonus
        # ---------------------------------------------

        for pair in candidates:

            bonus = compute_stem_extension_bonus(
                pair,
                selected
            )

            pair["priority"] += 0.03 * bonus

        # ---------------------------------------------
        # Sort candidates
        # ---------------------------------------------

        # ---------------------------------------------
# Beam Search Selection
# ---------------------------------------------

        candidates.sort(
            key=lambda x: x["priority"],
            reverse=True
        )

        beam = candidates[:BEAM_WIDTH]

        best = None
        best_future = float("-inf")

        for candidate in beam:

            future = simulate_future_score(
                candidate,
                candidates,
                interactions
            )

            score = (
                candidate["priority"]
                + 0.20 * future
            )

            if score > best_future:

                best_future = score
                best = candidate

        best["selection_order"] = iteration

        selected.append(best)

        iteration += 1

        # ---------------------------------------------
        # Remove conflicting candidates
        # ---------------------------------------------

        candidates = remove_conflicting_pair(
            best["pair"],
            candidates,
            interactions
        )

    return selected
# ----------------------------------------------------
# Pretty Reduction Report
# ----------------------------------------------------

def print_reduction_summary(reduced, total_candidates):

    print("=" * 110)
    print("Adaptive Conflict-Aware Multi-Objective Reduction (ACAMOR)")
    print("=" * 110)
    print()

    print(f"Original Candidates : {total_candidates}")
    print(f"Reduced Variables   : {len(reduced)}")

    reduction = 100 * (1 - len(reduced) / total_candidates)

    print(f"Reduction Ratio     : {reduction:.2f}%")

    print()

    # ------------------------------------------------

    avg_priority = sum(
        p["priority"] for p in reduced
    ) / len(reduced)

    avg_score = sum(
        p["score"] for p in reduced
    ) / len(reduced)

    avg_conflict = sum(
        p["conflict_degree"] for p in reduced
    ) / len(reduced)

    avg_pseudo = sum(
        p["pseudoknot_degree"] for p in reduced
    ) / len(reduced)

    avg_stem = sum(
        p["stem_support"] for p in reduced
    ) / len(reduced)

    print(f"Average Score            : {avg_score:.2f}")
    print(f"Average Priority         : {avg_priority:.3f}")
    print(f"Average Conflict Degree  : {avg_conflict:.2f}")
    print(f"Average Pseudoknots      : {avg_pseudo:.2f}")
    print(f"Average Stem Support     : {avg_stem:.2f}")

    print()

    print("-" * 110)

    print(
        f"{'Var':<5}"
        f"{'Pair':<12}"
        f"{'Type':<6}"
        f"{'Score':<8}"
        f"{'Priority':<10}"
        f"{'Conflict':<10}"
        f"{'Pseudo':<9}"
        f"{'Stem':<8}"
        f"{'Order':<7}"
    )

    print("-" * 110)

    for i, pair in enumerate(reduced):

        print(

            f"x{i:<4}"

            f"{str(pair['pair']):<12}"

            f"{pair['pair_type']:<6}"

            f"{pair['score']:<8.2f}"

            f"{pair['priority']:<10.3f}"

            f"{pair['conflict_degree']:<10}"

            f"{pair['pseudoknot_degree']:<9}"

            f"{pair['stem_support']:<8}"

            f"{pair['selection_order']:<7}"

        )

    print("-" * 110)
# ----------------------------------------------------
# Main
# ----------------------------------------------------

if __name__ == "__main__":

    sequence = (
        "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"
    )

    # ---------------------------------------------
    # Original candidate count
    # ---------------------------------------------

    original_candidates = score_all_pairs(sequence)

    total_candidates = len(original_candidates)

    # ---------------------------------------------
    # Reduce problem
    # ---------------------------------------------

    reduced = reduce_problem(
        sequence,
        max_variables=20
    )

    # ---------------------------------------------
    # Print report
    # ---------------------------------------------

    print_reduction_summary(
        reduced,
        total_candidates
    )

    print()

    print("=" * 110)
    print("Selected Candidate Pairs")
    print("=" * 110)

    for i, pair in enumerate(reduced):

        print(
            f"x{i:<3}"
            f"{pair['pair']}"
            f"   "
            f"{pair['pair_type']}"
        )

    print("=" * 110)