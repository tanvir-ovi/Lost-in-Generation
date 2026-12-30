"""Draw the result figure of the paper from the tables in results/.

    python analysis/plot_results.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from paper_numbers import DRAWS, STRATEGIES, interval, score

OUT = Path(__file__).resolve().parents[1] / "assets"
COLOURS = dict(zip(STRATEGIES, ("#3E74B5", "#C98B12", "#4C8B49")))
BARS = [("correct EEG", "clip_top1", "correct EEG: shown image", 1.0, None), ("wrong EEG", "clip_top1", "wrong EEG: shown image", .25, None),
        ("wrong EEG", "clip_top1_source", "wrong EEG: image of that EEG", .6, "////")]
DASHES = (0, (4, 3))

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": .2})

for k, strategy in enumerate(STRATEGIES):
    colour, x = COLOURS[strategy], 3 * k + np.arange(3)
    values = np.stack([score(strategy, f"{name}_top1") for name in ("eeg", "vector", "clip")])
    a.plot(x, values, color=colour, lw=.8, alpha=.33, zorder=1)
    a.plot(x, values.mean(1), color=colour, lw=2.2, marker="o", ms=5.5, zorder=3)
    a.text(3 * k + 1, 47.5, strategy, ha="center", color=colour, fontweight="bold")
    for n, value in enumerate(values.mean(1)):
        if strategy == "Direct" and n == 1:
            continue
        beside = n < 2 or strategy == "Direct"
        height = (value + (2.4, 7, -1.2)[n]) if beside else 1.4
        a.text(x[n] + (.1, .1, .16)[n] * beside, height, f"{value + 1e-9:.2f}", ha="left" if beside else "center", va="bottom", color=colour, fontweight="bold",
               bbox=dict(fc="white", ec="none", pad=.4, alpha=.75), zorder=4)
a.axhline(.5, color="k", lw=.9, ls=DASHES, zorder=0)
a.set_xticks(range(9), ["EEG", "vector", "picture"] * 3, rotation=30, ha="right", rotation_mode="anchor")
a.set(xlim=(-.45, 8.5), ylim=(0, 46), ylabel="Top-1 (%)")

for k, strategy in enumerate(STRATEGIES):
    for n, (source, column, _, alpha, hatch) in enumerate(BARS):
        values, x = score(strategy, column, source), k + .28 * (n - 1)
        low, high = interval(values[DRAWS].mean(1))
        b.bar(x, values.mean(), .26, color=to_rgba(COLOURS[strategy], alpha), edgecolor=COLOURS[strategy], lw=.8, hatch=hatch)
        b.plot([x, x], [low, high], color="k", lw=.9)
        b.text(x, high + .35, f"{values.mean() + 1e-9:.2f}", ha="center", va="bottom", color=COLOURS[strategy], fontweight="bold", fontsize=8)
b.axhline(.5, color="k", lw=.9, ls=DASHES, zorder=0)
b.set_xticks(range(3), STRATEGIES)
b.set(ylim=(0, 16.5), ylabel="Picture Top-1 (%)")
b.legend(handles=[Patch(fc=to_rgba("#555555", alpha), ec="#555555", hatch=hatch, label=label) for _, _, label, alpha, hatch in BARS],
         frameon=False, loc="lower center", bbox_to_anchor=(.5, .96), fontsize=8, handlelength=1.3, labelspacing=.2)

fig.subplots_adjust(left=.06, right=.995, top=.83, bottom=.16)
for axis, letter in ((a, "a"), (b, "b")):
    box = axis.get_position()
    fig.text(box.x0 - .05, .96, letter, fontweight="bold", fontsize=11, va="center")
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "results.png", dpi=300)
