"""Render docs/training.png from a training history (train_tictactoe.py output).

    python docs/plot_training.py [pretrained/tictactoe_training.json]
"""
import json
import sys

import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_xlabel("self-play games (thousands)", color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def line(ax, x, y, color, label):
    ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", label=label)


def legend(ax, loc):
    leg = ax.legend(loc=loc, frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "pretrained/tictactoe_training.json"
    rows = [r for r in json.load(open(path)) if "losses" in r]
    x = [r["games"] / 1000 for r in rows]

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), facecolor="white")
    style(a, "Share of moves the minimax solver rates optimal", "% optimal")
    line(a, x, [100 * r["opt_reach"] for r in rows], BLUE, "MCTS, positions it can reach")
    line(a, x, [100 * r["opt_all"] for r in rows], ORANGE, "MCTS, all 4520 positions")
    line(a, x, [100 * r["raw_opt_all"] for r in rows], AQUA, "Network only, all positions")
    a.set_ylim(60, 101)
    legend(a, "lower right")

    style(b, "Losing lines against every possible opponent (as X + as O)", "losing lines")
    line(b, x, [r["losses"] for r in rows], BLUE, "50 simulations")
    line(b, x, [r["deep_losses"] for r in rows], ORANGE, "200 simulations")
    b.set_yscale("symlog", linthresh=10)
    b.set_ylim(0, 400)
    ticks = [0, 1, 2, 5, 10, 20, 50, 100, 200]
    b.set_yticks(ticks, [str(t) for t in ticks])
    b.minorticks_off()
    legend(b, "upper right")

    for ax in (a, b):
        ax.set_xlim(0, x[-1] * 1.02)
    fig.tight_layout(w_pad=4)
    fig.savefig("docs/training.png", dpi=150)
    print("wrote docs/training.png")


if __name__ == "__main__":
    main()
