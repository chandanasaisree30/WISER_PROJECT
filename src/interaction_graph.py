"""
interaction_graph.py

Build pair-pair interactions for the adaptive RNA QUBO.
"""

from config import INTERACTION
from scoring import score_all_pairs


def classify_interaction(pair1, pair2, interaction_weights=None):
    """
    Classify the relationship between two candidate pairs.

    Parameters
    ----------
    interaction_weights : dict or None
        Override for config.INTERACTION. Used by ablation_study.py
        (e.g. to zero out "pseudoknot_penalty"). Falls back to
        config.INTERACTION when None.

    Returns
    -------
    dict
    {
        relation,
        weight,
        reason
    }
    """

    weights = interaction_weights if interaction_weights is not None else INTERACTION

    i1, j1 = pair1
    i2, j2 = pair2

    # -----------------------------
    # Conflict
    # -----------------------------

    if len({i1, j1, i2, j2}) < 4:

        return {
            "relation": "CONFLICT",
            "weight": weights["conflict_penalty"],
            "reason": "Shared nucleotide"
        }

    # -----------------------------
    # Stem continuation
    # -----------------------------

    if abs(i1 - i2) == 1 and abs(j1 - j2) == 1:

        return {
            "relation": "STEM",
            "weight":   weights["stem_reward"],
            "reason": "Adjacent stem pair"
        }

    # -----------------------------
    # Pseudoknot
    # -----------------------------

    if (i1 < i2 < j1 < j2) or (i2 < i1 < j2 < j1):

        return {
            "relation": "PSEUDOKNOT",
            "weight": weights["pseudoknot_penalty"],
            "reason": "Crossing base pairs"
        }

    # -----------------------------
    # Independent
    # -----------------------------

    return {
        "relation": "INDEPENDENT",
        "weight": weights["independent_weight"],
        "reason": "No interaction"
    }


def build_interaction_graph(scored_pairs, interaction_weights=None):
    """
    Build interaction graph from the scored candidate pairs.

    Parameters
    ----------
    scored_pairs : list
        Output of score_all_pairs()

    interaction_weights : dict or None
        Override for config.INTERACTION, forwarded to
        classify_interaction(). See ablation_study.py.

    Returns
    -------
    list
        Pair-pair interaction edges.
    """

    interactions = []

    for idx1 in range(len(scored_pairs)):

        for idx2 in range(idx1 + 1, len(scored_pairs)):

            p1 = scored_pairs[idx1]["pair"]
            p2 = scored_pairs[idx2]["pair"]

            interaction = classify_interaction(p1, p2, interaction_weights)

            interactions.append({
                "pair1": p1,
                "pair2": p2,
                **interaction
            })

    return interactions


if __name__ == "__main__":

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    scored_pairs = score_all_pairs(sequence)

    graph = build_interaction_graph(scored_pairs)

    print("\nInteraction Graph\n")

    for edge in graph:
        print(edge)