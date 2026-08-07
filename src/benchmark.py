import RNA
import csv

# Short RNA sequences for benchmarking
sequences = [
    "AUGCGCUA",
    "GGGAAAUCC",
    "GCGCGCAAUU",
    "AUGCUAGCUAGC",
    "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"
]

print("=" * 80)
print("RNA Folding Benchmark")
print("=" * 80)

# Save results to CSV
with open("results/benchmark_results.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Sequence",
        "Length",
        "Dot-Bracket Structure",
        "MFE Energy"
    ])

    for seq in sequences:

        structure, mfe = RNA.fold(seq)

        print(f"\nSequence ({len(seq)} nt):")
        print(seq)
        print("Structure :", structure)
        print(f"Energy    : {mfe:.2f} kcal/mol")

        writer.writerow([
            seq,
            len(seq),
            structure,
            round(mfe, 2)
        ])

print("\nBenchmark successfully saved to:")
print("results/benchmark_results.csv")