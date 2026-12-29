"""Draw Fig. 2 of the paper from the tables in results/.

    python analysis/plot_results.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_numbers import STRATEGIES, picture, vector

OUT = Path(__file__).resolve().parents[1] / "assets"
COLOURS = {"Direct": "#3E74B5", "Diffusion prior": "#666666", "Retrieval": "#4C8B49"}
SCORES = [("CLIP Top-1", "clip_top1"), ("DINOv2 Top-1", "dinov2_top1"), ("DINOv2 cosine", "dinov2_cosine"), ("CLIP cosine", "clip_cosine"), ("FID", "fid")]
GAP, STEP = 2.15, 1.02

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.75), gridspec_kw={"width_ratios": [1.1, 1], "wspace": .42})

for k, strategy in enumerate(STRATEGIES):
    colour, prior = COLOURS[strategy], strategy == "Diffusion prior"
    x0, x1 = k * GAP, k * GAP + STEP
    before, after = vector(strategy) * 100, picture(strategy) * 100
    for subject in before.index:
        a.plot([x0, x1], [before[subject], after[subject]], color=colour, lw=.8, alpha=.35, zorder=1)
    a.plot([x0, x1], [before.mean(), after.mean()], color=colour, lw=2.2, marker="o", ms=6, zorder=3)
    style = dict(va="center", color=colour, fontweight="bold")
    a.text(x0 - (0 if prior else .1), before.mean() + (4.4 if prior else 0), f"{before.mean():.2f}", ha="center" if prior else "right", **style)
    a.text(x1 + (0 if prior else .1), after.mean() + (3.4 if prior else .9 if strategy == "Direct" else 0), f"{after.mean():.2f}", ha="center" if prior else "left", **style)
    a.text((x0 + x1) / 2, 34.3, strategy, ha="center", color=colour, fontweight="bold")
a.axhline(.5, color="k", lw=.9, ls=(0, (4, 3)), zorder=0)
a.set_xticks([p for k in range(3) for p in (k * GAP, k * GAP + STEP)], ["vector", "picture"] * 3)
a.set_xlim(-.95, 2 * GAP + 1.85)
a.set_ylim(0, 33)
a.set_ylabel("Top-1 (%)")

kept = {s: [100 * picture(s, c, "shuffled").mean() / picture(s, c).mean() for _, c in SCORES] for s in ("Direct", "Retrieval")}
for j, (strategy, values) in enumerate(kept.items()):
    b.barh(np.arange(len(SCORES)) + (j - .5) * .38, values, .34, color=COLOURS[strategy], label=strategy)
    for i, value in enumerate(values):
        longest = max(v[i] for v in kept.values())
        b.text(longest + 2 + j * (15 if longest >= 99.5 else 11 if longest >= 9.5 else 7), i, f"{value:.0f}", va="center", color=COLOURS[strategy], fontweight="bold")
b.set_yticks(range(len(SCORES)), [name for name, _ in SCORES])
b.invert_yaxis()
b.set_xlim(0, 134)
b.set_xticks([0, 25, 50, 75, 100])
b.set_xlabel("Shuffled-EEG score (% of paired-EEG score)")
b.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.04, 1.04), handlelength=1)

fig.subplots_adjust(left=.065, right=.99, top=.87, bottom=.17)
for axis, letter, shift in ((a, "a", .06), (b, "b", .155)):
    box = axis.get_position()
    fig.text(box.x0 - shift, .955, letter, fontweight="bold", fontsize=11, va="center")
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "results.png", dpi=300)
