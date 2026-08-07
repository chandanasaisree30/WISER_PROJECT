"""
qubo_energy.py

Compute QUBO objective values directly from a bitstring and the
Q matrix, without needing a Qiskit result object.

    E(x) = x^T Q x
         = sum_i Q[i,i] * x_i                      (linear part)
         + sum_{i<j} (Q[i,j] + Q[j,i]) * x_i * x_j  (quadratic part)

Used to:
  * score a hardware bitstring directly (hardware_solver only
    returns a bitstring, not an objective value tied to the
    ORIGINAL Q -- the Ising conversion carries its own offset/sign
    conventions), and
  * compare two solutions (e.g. simulator vs. hardware) on a common,
    interpretable scale.
"""

import numpy as np


def compute_qubo_energy(bitstring, Q):
    """
    Evaluate E(x) = x^T Q x for a binary vector x.

    Parameters
    ----------
    bitstring : sequence of 0/1
        Length must match Q's dimension.

    Q : ndarray, shape (n, n)

    Returns
    -------
    float
    """

    x = np.array(bitstring, dtype=float)

    Q = np.asarray(Q, dtype=float)

    if x.shape[0] != Q.shape[0]:
        raise ValueError(
            f"Bitstring length ({x.shape[0]}) does not match "
            f"Q dimension ({Q.shape[0]})"
        )

    return float(x @ Q @ x)


def compute_energy_breakdown(bitstring, Q):
    """
    Same as compute_qubo_energy(), but split into the linear
    (diagonal) and quadratic (off-diagonal) contributions.

    Returns
    -------
    dict
        {
            "linear_energy": float,
            "quadratic_energy": float,
            "total_energy": float,
        }
    """

    x = np.array(bitstring, dtype=float)

    Q = np.asarray(Q, dtype=float)

    n = len(x)

    linear_energy = float(sum(Q[i, i] * x[i] for i in range(n)))

    quadratic_energy = 0.0

    for i in range(n):

        for j in range(i + 1, n):

            quadratic_energy += (Q[i, j] + Q[j, i]) * x[i] * x[j]

    total_energy = linear_energy + quadratic_energy

    return {

        "linear_energy": round(linear_energy, 4),

        "quadratic_energy": round(quadratic_energy, 4),

        "total_energy": round(total_energy, 4),

    }


def compare_energies(label_a, bitstring_a, label_b, bitstring_b, Q):
    """
    Compare two solutions' QUBO objectives on the same Q matrix.

    Returns
    -------
    dict
        {
            label_a: energy_a,
            label_b: energy_b,
            "difference": energy_b - energy_a,
            "pct_difference": percent, relative to |energy_a|,
            "summary": human-readable sentence,
        }
    """

    energy_a = compute_qubo_energy(bitstring_a, Q)

    energy_b = compute_qubo_energy(bitstring_b, Q)

    difference = energy_b - energy_a

    if abs(energy_a) > 1e-9:
        pct_difference = 100.0 * abs(difference) / abs(energy_a)
    else:
        pct_difference = 0.0

    if difference > 0:
        relation = "worse than"
    elif difference < 0:
        relation = "better than"
    else:
        relation = "identical to"

    summary = (
        f"{label_b} objective ({energy_b:.3f}) is "
        f"{pct_difference:.1f}% {relation} {label_a} "
        f"({energy_a:.3f})"
    )

    return {

        label_a: round(energy_a, 4),

        label_b: round(energy_b, 4),

        "difference": round(difference, 4),

        "pct_difference": round(pct_difference, 2),

        "summary": summary,

    }


def print_energy_comparison(comparison):
    """
    Pretty-print the output of compare_energies().
    """

    print("=" * 60)
    print("QUBO Objective Comparison")
    print("=" * 60)
    print()

    keys = [k for k in comparison.keys() if k not in
            ("difference", "pct_difference", "summary")]

    for key in keys:
        print(f"{key:<25}: {comparison[key]:.4f}")

    print(f"{'Difference':<25}: {comparison['difference']:.4f}")
    print(f"{'% Difference':<25}: {comparison['pct_difference']:.2f}%")

    print()
    print(comparison["summary"])
    print()


if __name__ == "__main__":

    # Small worked example
    Q = np.array([
        [-2.0, 15.0, 0.0],
        [15.0, -3.0, -3.0],
        [0.0, -3.0, -1.5],
    ])

    sim_bitstring = [1, 0, 1]
    hw_bitstring = [0, 1, 1]

    print("Simulator breakdown:", compute_energy_breakdown(sim_bitstring, Q))
    print("Hardware breakdown  :", compute_energy_breakdown(hw_bitstring, Q))
    print()

    comparison = compare_energies(
        "Simulator", sim_bitstring,
        "Hardware", hw_bitstring,
        Q
    )

    print_energy_comparison(comparison)