"""Plot a run's train/val loss and learning rate from runs/<run>/log.csv -> runs/<run>/loss.png."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TRAIN, VAL = "#257de0", "#f47230"  # categorical slots 1 and 2

run = sys.argv[1] if len(sys.argv) > 1 else "gpt_6L_384"
rows = list(csv.reader(open(Path("runs") / run / "log.csv")))
tokens = [int(r[1]) / 1e6 for r in rows]
train, val, lr = ([float(r[i]) for r in rows] for i in (2, 3, 4))

fig, (ax, ax_lr) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
for a in (ax, ax_lr):
    a.grid(True, color=GRID, linewidth=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(GRID)
    a.tick_params(colors=INK2, labelsize=9)

ax.plot(tokens, train, color=TRAIN, linewidth=2, label="train")
ax.plot(tokens, val, color=VAL, linewidth=2, label="val")
ax.set_ylim(min(val) - 0.1, min(4.5, max(val)))  # skip the near-8.3 start so the useful part is readable
for name, ys, c, dy in (("val", val, VAL, 8), ("train", train, TRAIN, -12)):
    ax.annotate(f"{name} {ys[-1]:.3f}", (tokens[-1], ys[-1]), xytext=(4, dy), textcoords="offset points",
                color=INK, fontsize=9)
for ref, label in ((3.568, "bigram 3.568"), (2.066, "4-block C=128 GPT 2.066")):
    ax.axhline(ref, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(tokens[len(tokens) // 2], ref + 0.02, label, color=INK2, fontsize=8, va="bottom")  # clear of the steep start
ax.set_ylabel("cross-entropy loss (nats)", color=INK2, fontsize=9)
ax.set_title(f"{run}: loss vs tokens seen", color=INK, fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")

ax_lr.plot(tokens, lr, color=INK2, linewidth=2)
ax_lr.set_ylabel("learning rate", color=INK2, fontsize=9)
ax_lr.set_xlabel("tokens seen (millions)", color=INK2, fontsize=9)

out = Path("runs") / run / "loss.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", out)
