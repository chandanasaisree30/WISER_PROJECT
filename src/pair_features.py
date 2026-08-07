"""
pair_features.py

Extract biologically meaningful features
for every candidate RNA base pair.
"""

from candidate_pairs import find_candidate_pairs


# Relative stability (simplified)
from config import PAIR_ENERGY

def extract_pair_features(sequence):

    pairs = find_candidate_pairs(sequence)

    features = []

    for i, j in pairs:

        pair_type = sequence[i] + sequence[j]

        energy = PAIR_ENERGY.get(pair_type, 0)

        features.append({

            "pair": (i, j),

            "pair_type": pair_type,

            "energy": energy,

            "distance": j - i,

            "loop_size": j - i - 1,

            "is_gc": pair_type in ["GC", "CG"],

            "is_au": pair_type in ["AU", "UA"],

            "is_wobble": pair_type in ["GU", "UG"]

        })

    return features


if __name__ == "__main__":

    sequence = "AUGCGCUA"

    pair_features = extract_pair_features(sequence)

    print("\nCandidate Pair Features\n")

    for feature in pair_features:

        print(feature)