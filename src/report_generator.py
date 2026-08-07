from solution_decoder import decode_solution
from scoring import score_all_pairs


def print_report(result):

    print("=" * 60)

    print("Adaptive RNA QUBO Report")

    print("=" * 60)

    s = result["statistics"]

    print()

    print("Sequence Length :", s["sequence_length"])

    print("Candidate Pairs :", s["candidate_pairs"])

    print("Selected Pairs  :", s["selected_pairs"])

    print()

    print("Dot-Bracket")

    print(result["dot_bracket"])

    print()

    print("QUBO Energy")

    print(result["qubo_energy"])

    print()

    print("Linear Contribution")

    print(result["linear_energy"])

    print()

    print("Quadratic Contribution")

    print(result["quadratic_energy"])

    print()

    print("Pair Statistics")

    print("--------------------")

    print("GC :", s["gc_pairs"])

    print("AU :", s["au_pairs"])

    print("GU :", s["gu_pairs"])

    print()

    print("Average Pair Distance :", s["average_distance"])

    print("Average Loop Size     :", s["average_loop"])

    print()

    print("Selected Base Pairs")

    print("--------------------")

    for pair in result["pair_details"]:

        print()

        print(pair["pair"])

        print("Type :", pair["pair_type"])

        print("Score :", round(pair["score"], 2))

        print("Energy :", pair["energy"])

        print("Stem Reward :", round(pair["stem_reward"], 2))

        print("Loop Bonus :", round(pair["long_pair_bonus"], 2))

        print("Loop Penalty :", pair["loop_penalty"])


if __name__ == "__main__":

    sequence = "AUGCGCUA"

    scored = score_all_pairs(sequence)

    solution = [

        1 if i % 2 == 0 else 0

        for i in range(len(scored))

    ]

    report = decode_solution(

        sequence,

        solution

    )

    print_report(report)