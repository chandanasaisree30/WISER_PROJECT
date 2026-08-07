"""
visualization.py

Feature 6 -- Visualization.

Three figures:
  1. plot_convergence()     -- QAOA objective vs. iteration
  2. plot_bitstring_histogram() -- measured bitstring counts
  3. plot_rna_structure()   -- arc diagram of the folded structure
     (paired bases connected by an arc, instead of raw dot-bracket
     text). Tries ViennaRNA's own plotting utility first (if the
     `RNA` package is installed) and falls back to a hand-drawn
     matplotlib arc diagram otherwise, so this works even in
     environments without ViennaRNA.

All functions save a PNG to `figures/` (created if missing) and
return the saved path.
"""

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


FIGURES_DIR = "figures"


def _ensure_dir(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


# ==========================================================
# 1. QAOA Convergence
# ==========================================================

def plot_convergence(history, title="QAOA Convergence",
                      save_path=None, labels=None):
    """
    Plot objective value vs. iteration.

    Parameters
    ----------
    history : list of dict, or list of (list of dict)
        Each dict needs "iteration" and "energy" keys (the shape
        produced by qaoa_solver's optimization_callback /
        get_optimization_history()). Pass a list of such lists
        (with `labels`) to overlay multiple runs -- e.g. different
        QAOA depths (Feature 7) or different seeds.

    labels : list of str or None
        One label per run, when `history` is a list of lists.
    """

    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "qaoa_convergence.png")

    _ensure_dir(save_path)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Normalize input to a list of runs.
    if history and isinstance(history[0], dict):
        runs = [history]
        labels = labels or ["QAOA"]
    else:
        runs = history
        labels = labels or [f"Run {i + 1}" for i in range(len(runs))]

    for run, label in zip(runs, labels):

        if not run:
            continue

        iterations = [h["iteration"] for h in run]
        energies = [h["energy"] for h in run]

        ax.plot(iterations, energies, marker="o", markersize=3,
                linewidth=1.5, label=label)

    ax.set_xlabel("Function Evaluations")
    ax.set_ylabel("Objective (Energy)")
    ax.set_title(title)
    ax.grid(alpha=0.3)

    if len(runs) > 1:
        ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {save_path}")

    return save_path


# ==========================================================
# 2. Bitstring Histogram
# ==========================================================

def plot_bitstring_histogram(counts, title="Measured Bitstring Distribution",
                              save_path=None, top_n=10):
    """
    Bar chart of the most frequently measured bitstrings.

    Parameters
    ----------
    counts : dict
        {bitstring_str: shot_count}, as returned by
        hardware_solver.run_qaoa_hardware()["counts"] or
        run_final_hardware_validation()["counts"].
    """

    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "bitstring_histogram.png")

    _ensure_dir(save_path)

    sorted_items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:top_n]

    bitstrings = [k for k, _ in sorted_items]
    frequencies = [v for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(max(6, len(bitstrings) * 0.8), 5))

    bars = ax.bar(range(len(bitstrings)), frequencies, color="#4C72B0")

    ax.set_xticks(range(len(bitstrings)))
    ax.set_xticklabels(bitstrings, rotation=60, ha="right", family="monospace")

    ax.set_xlabel("Bitstring")
    ax.set_ylabel("Shot Count")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    total = sum(counts.values())

    for bar, freq in zip(bars, frequencies):
        pct = 100 * freq / total if total else 0
        ax.annotate(f"{pct:.1f}%", (bar.get_x() + bar.get_width() / 2, freq),
                    ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {save_path}")

    return save_path


# ==========================================================
# 3. RNA Secondary Structure
# ==========================================================

def plot_rna_structure(sequence, dot_bracket, title="RNA Secondary Structure",
                        save_path=None, use_vienna_if_available=True):
    """
    Draw the folded structure. Tries ViennaRNA's own layout/plot
    (RNA.svg_rna_plot) first for a publication-quality figure, and
    falls back to a simple matplotlib arc diagram (bases along a
    line, arcs connecting paired positions) when ViennaRNA isn't
    installed.
    """

    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "rna_structure.png")

    _ensure_dir(save_path)

    if use_vienna_if_available:

        try:

            import RNA

            svg_path = save_path.rsplit(".", 1)[0] + ".svg"

            RNA.svg_rna_plot(sequence, dot_bracket, svg_path)

            print(f"Saved (ViennaRNA): {svg_path}")

            return svg_path

        except ImportError:

            pass  # fall through to matplotlib arc diagram

    return _plot_arc_diagram(sequence, dot_bracket, title, save_path)


def _pairs_from_dot_bracket(dot_bracket):
    """
    Parse a (nested, non-pseudoknot) dot-bracket string into a list
    of (i, j) index pairs using a stack. Unmatched '(' / ')' are
    ignored defensively (e.g. leftover pseudoknot markers).
    """

    stack = []
    pairs = []

    for idx, char in enumerate(dot_bracket):

        if char == "(":
            stack.append(idx)

        elif char == ")":
            if stack:
                i = stack.pop()
                pairs.append((i, idx))

    return pairs


def _plot_arc_diagram(sequence, dot_bracket, title, save_path):

    n = len(sequence)

    pairs = _pairs_from_dot_bracket(dot_bracket)

    fig, ax = plt.subplots(figsize=(max(8, n * 0.35), 4))

    x = np.arange(n)
    y = np.zeros(n)

    # Backbone
    ax.plot(x, y, color="#999999", linewidth=1.5, zorder=1)

    # Bases
    base_colors = {"A": "#4C72B0", "U": "#DD8452", "G": "#55A868", "C": "#C44E52"}

    for i, base in enumerate(sequence):
        ax.scatter(i, 0, s=220, color=base_colors.get(base, "#888888"),
                   zorder=3, edgecolor="black", linewidth=0.5)
        ax.text(i, 0, base, ha="center", va="center", fontsize=8,
                color="white", fontweight="bold", zorder=4)

    # Arcs for each base pair
    for i, j in pairs:

        width = j - i
        center = (i + j) / 2.0

        # Semicircle above the backbone; height scales mildly with span
        arc = patches.Arc(
            (center, 0), width=width, height=width * 0.9,
            theta1=0, theta2=180, color="#333333", linewidth=1.6, zorder=2
        )

        ax.add_patch(arc)

    ax.set_xlim(-1, n)
    ax.set_ylim(-1, max(6.0, n * 0.45))
    ax.set_yticks([])
    ax.set_xlabel("Sequence Position")
    ax.set_title(f"{title}\n{dot_bracket}", family="monospace", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {save_path}")

    return save_path


if __name__ == "__main__":

    # ---- Convergence (synthetic example) ----
    fake_history = [
        {"iteration": i, "energy": -5 - 0.3 * i + np.random.normal(0, 0.15)}
        for i in range(30)
    ]
    plot_convergence(fake_history)

    # ---- Overlay of multiple depths (Feature 7 pairing) ----
    fake_history_p2 = [
        {"iteration": i, "energy": -6 - 0.35 * i + np.random.normal(0, 0.2)}
        for i in range(30)
    ]
    plot_convergence(
        [fake_history, fake_history_p2],
        labels=["p=1", "p=2"],
        title="QAOA Convergence by Depth",
        save_path=os.path.join(FIGURES_DIR, "qaoa_convergence_by_depth.png")
    )

    # ---- Bitstring histogram (synthetic example) ----
    fake_counts = {
        "01111001": 1820, "00111001": 940, "01110001": 610,
        "01111000": 340, "00110001": 210, "11111001": 76,
    }
    plot_bitstring_histogram(fake_counts)

    # ---- RNA structure ----
    sequence = "GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG"
    dot_bracket = "((((....))))...((((.....))))...((((...))))"
    plot_rna_structure(sequence, dot_bracket)