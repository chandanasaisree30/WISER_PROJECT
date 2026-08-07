"""
candidate_pairs.py

Generate all biologically valid candidate base pairs
for an RNA sequence.
"""

# Canonical RNA base pairs
VALID_PAIRS = {
    ("A", "U"),
    ("U", "A"),
    ("G", "C"),
    ("C", "G")
}


def find_candidate_pairs(sequence, min_loop_length=3):
    """
    Returns all possible valid RNA base pairs.

    Parameters
    ----------
    sequence : str
        RNA sequence

    min_loop_length : int
        Minimum number of nucleotides between paired bases.
        (Avoid unrealistically tiny hairpin loops.)

    Returns
    -------
    list
        [(i, j), ...]
    """

    sequence = sequence.upper()

    candidate_pairs = []

    n = len(sequence)

    for i in range(n):

        for j in range(i + min_loop_length + 1, n):

            if (sequence[i], sequence[j]) in VALID_PAIRS:

                candidate_pairs.append((i, j))

    return candidate_pairs


if __name__ == "__main__":

    seq = "AUGCGCUA"

    pairs = find_candidate_pairs(seq)

    print("RNA Sequence:")
    print(seq)

    print("\nCandidate Base Pairs:")

    for pair in pairs:

        print(pair)