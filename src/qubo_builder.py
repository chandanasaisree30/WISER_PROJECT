"""
qubo_builder.py

Build the Adaptive Multi-Objective QUBO matrix.
"""

import numpy as np

from scoring import score_all_pairs
from interaction_graph import build_interaction_graph


def build_qubo(sequence, reduced_pairs=None, scoring_weights=None, interaction_weights=None):
    """
    Parameters
    ----------
    scoring_weights, interaction_weights : dict or None
        Overrides for config.SCORING / config.INTERACTION, used
        by ablation_study.py to switch individual QUBO terms
        on/off. Only applied when scoring pairs fresh (i.e. when
        reduced_pairs is None) since already-scored/reduced pairs
        carry their own baked-in scores.
    """

    # Use reduced candidate pairs if provided
    if reduced_pairs is None:
        scored_pairs = score_all_pairs(sequence, scoring_weights)
    else:
        scored_pairs = reduced_pairs

    interactions = build_interaction_graph(scored_pairs, interaction_weights)
    n = len(scored_pairs)

    Q = np.zeros((n, n))

    # ---------------------------------
    # Map pair -> variable index
    # ---------------------------------

    pair_to_index = {}

    for idx, pair in enumerate(scored_pairs):

        pair_to_index[pair["pair"]] = idx

    # ---------------------------------
    # Diagonal
    # ---------------------------------

    for pair in scored_pairs:

        idx = pair_to_index[pair["pair"]]

        # Negative because we minimize the objective
        Q[idx, idx] = -pair["score"]

    # ---------------------------------
    # Off diagonal
    # ---------------------------------

    for edge in interactions:

        i = pair_to_index[edge["pair1"]]

        j = pair_to_index[edge["pair2"]]

        Q[i, j] = edge["weight"]

        Q[j, i] = edge["weight"]

    return Q, scored_pairs


if __name__ == "__main__":

    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"

    Q, pairs = build_qubo(sequence, reduced_pairs=None)

    print("\nVariables\n")

    for i, pair in enumerate(pairs):

        print(f"x{i} -> {pair['pair']}")

    print("\nQUBO Matrix\n")

    np.set_printoptions(linewidth=200)

    print(Q)