"""
scoring.py

Compute biological scores for RNA candidate pairs.
These scores will later become QUBO coefficients.
"""

from pair_features import extract_pair_features


# -----------------------------
# Tunable research parameters
# -----------------------------
from config import SCORING

def compute_pair_score(feature, scoring_weights=None):
    """
    Compute an adaptive score for one candidate pair.

    Parameters
    ----------
    feature : dict
        Output of pair_features.extract_pair_features().

    scoring_weights : dict or None
        Override for config.SCORING. Used by ablation_study.py
        to switch individual scoring terms on/off without
        touching config.py. Falls back to config.SCORING when
        None, so existing call sites are unaffected.
    """

    weights = scoring_weights if scoring_weights is not None else SCORING

    # Base energy
    energy_score = weights["energy_weight"] * abs(feature["energy"])

    stem_reward = weights["stem_weight"] * feature["distance"]

    long_pair_bonus = weights["long_pair_weight"] * feature["loop_size"]

    loop_penalty = 0

    if feature["loop_size"] < 4:
        loop_penalty = (
        weights["loop_penalty_weight"]
        * (4 - feature["loop_size"])
    )

    # Explicit GC bonus (separated out so it can be ablated
    # independently of the energy term, which already implicitly
    # favors GC via a lower PAIR_ENERGY value).
    gc_bonus = 0

    if feature["is_gc"]:
        gc_bonus = weights.get("gc_bonus_weight", 0.0)

    total_score = (
        energy_score
        + stem_reward
        + long_pair_bonus
        + gc_bonus
        - loop_penalty
    )

    return {

        **feature,

        "energy_score": energy_score,

        "stem_reward": stem_reward,

        "long_pair_bonus": long_pair_bonus,

        "gc_bonus": gc_bonus,

        "loop_penalty": loop_penalty,

        "score": round(total_score, 3)

    }


def score_all_pairs(sequence, scoring_weights=None):

    features = extract_pair_features(sequence)

    return [compute_pair_score(f, scoring_weights) for f in features]


if __name__ == "__main__":

    sequence = "AUGCGCUA"

    scored_pairs = score_all_pairs(sequence)

    print("\nAdaptive Pair Scores\n")

    for pair in scored_pairs:

        print(pair)