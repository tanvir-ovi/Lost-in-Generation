"""Print every number of the paper from the tables in results/.

    python analysis/paper_numbers.py
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RESULTS = Path(__file__).resolve().parents[1] / "results"
CHANCE = 1 / 200
SPACES = ["CLIP", "DINOv2"]
ENCODERS = ["MLP-Cos", "XAttn-NCE", "MLP-NCE", "TSConv"]
STRATEGIES = ["Direct", "Diffusion prior", "Retrieval"]

encoders = pd.read_csv(RESULTS / "encoders.csv")
vectors = pd.read_csv(RESULTS / "vectors.csv")
pictures = pd.read_csv(RESULTS / "pictures.csv")


def encoder(space, name, column):
    """One value per subject, averaged over the three seeds."""
    rows = encoders[(encoders.space == space) & (encoders.encoder == name)]
    return rows.groupby("subject")[column].mean()


def vector(strategy, column="top1"):
    return vectors[vectors.strategy == strategy].set_index("subject")[column].sort_index()


def picture(strategy, column="clip_top1", condition="paired"):
    rows = pictures[(pictures.strategy == strategy) & (pictures.input == condition)]
    return rows.set_index("subject")[column].sort_index()


def wilcoxon(a, b):
    """Two-sided exact Wilcoxon signed-rank test. Zeros are dropped and ties share their rank."""
    d = (np.asarray(a) - np.asarray(b)).round(5)
    d = d[d != 0]
    if not len(d):
        return 1.0
    rank = rankdata(abs(d))
    sums = np.array(list(product([0, 1], repeat=len(d)))) @ rank
    centre = rank.sum() / 2
    return float((abs(sums - centre) >= abs(rank[d > 0].sum() - centre) - 1e-9).mean())


def holm(p):
    p = np.asarray(p)
    out, largest = np.empty(len(p)), 0.0
    for step, i in enumerate(np.argsort(p)):
        largest = max(largest, (len(p) - step) * p[i])
        out[i] = min(1.0, largest)
    return out


def share(after, before):
    """Share of the identification that survives the generator, corrected for chance."""
    return (after - CHANCE) / (before - CHANCE)


def resample(rng, n=10, times=10000):
    return rng.integers(0, n, (times, n))


def table_1():
    rng, rows = np.random.default_rng(20260701), []
    for space in SPACES:
        for name in ENCODERS:
            top1, top5 = encoder(space, name, "top1") * 100, encoder(space, name, "top5") * 100
            low, high = np.percentile(top1.values[resample(rng)].mean(1), [2.5, 97.5])
            rows.append([space, name, f"{top1.mean():.2f} ± {top1.std():.2f}", f"{low:.2f} to {high:.2f}", f"{top5.mean():.2f} ± {top5.std():.2f}",
                         f"{encoder(space, name, 'shuffled_top1').mean() * 100:.2f}", f"{encoder(space, name, 'cosine').mean():.3f}"])
    print("Table 1. Identification of the shown image from the EEG vector (%)")
    print(pd.DataFrame(rows, columns=["space", "encoder", "Top-1", "95% CI", "Top-5", "shuffled Top-1", "cosine"]).to_string(index=False))
    keys = list(product(SPACES, ENCODERS))
    p = holm([wilcoxon(encoder(*k, "top1"), encoder(*k, "shuffled_top1")) for k in keys])
    print(f"paired against shuffled EEG, 8 tests: p_H from {p.min():.3f} to {p.max():.3f}")
    p = holm([wilcoxon(encoder("CLIP", n, "top1"), encoder("DINOv2", n, "top1")) for n in ENCODERS])
    print("CLIP against DINOv2, 4 tests:", ", ".join(f"{n} {q:.3f}" for n, q in zip(ENCODERS, p)))
    pairs = [(s, a, b) for s in SPACES for i, a in enumerate(ENCODERS) for b in ENCODERS[i + 1:]]
    p = dict(zip(pairs, holm([wilcoxon(encoder(s, a, "top1"), encoder(s, b, "top1")) for s, a, b in pairs])))
    print(f"MLP-NCE against TSConv in the CLIP space, 12 tests: p_H = {p['CLIP', 'MLP-NCE', 'TSConv']:.3f}\n")


def table_2():
    rows = []
    for strategy in STRATEGIES:
        for condition in ("paired", "shuffled", "random"):
            row = [strategy, condition, f"{vector(strategy).mean() * 100:.2f} ± {vector(strategy).std() * 100:.2f}" if condition == "paired" else ""]
            for column in ("clip_top1", "clip_top5", "dinov2_top1"):
                x = picture(strategy, column, condition) * 100
                row.append(f"{x.mean():.2f} ± {x.std():.2f}")
            row += [f"{picture(strategy, c, condition).mean():.3f}" for c in ("clip_cosine", "dinov2_cosine")]
            x = picture(strategy, "fid", condition)
            rows.append(row + [f"{x.mean():.2f} ± {x.std():.2f}"])
    print("Table 2. Scores of the generated pictures")
    print(pd.DataFrame(rows, columns=["strategy", "input", "vector Top-1", "CLIP Top-1", "CLIP Top-5", "DINOv2 Top-1", "CLIP cosine", "DINOv2 cosine", "FID"]).to_string(index=False))
    x = vector("Corrected prior") * 100
    print(f"Corrected prior, before the generator: Top-1 {x.mean():.2f} ± {x.std():.2f}, cosine {vector('Corrected prior', 'cosine').mean():.3f}\n")


def surviving_share():
    print("Share of the identification that survives the generator")
    rng, per_subject = np.random.default_rng(20260701), {}
    for strategy in ("Direct", "Retrieval"):
        before, after = vector(strategy), picture(strategy)
        index = resample(rng)
        low, high = np.percentile(share(after.values[index].mean(1), before.values[index].mean(1)), [2.5, 97.5])
        per_subject[strategy] = share(after, before)
        print(f"{strategy:10s} {before.mean():.2%} to {after.mean():.2%}, R = {share(after.mean(), before.mean()):.1%} (CI {low:.1%} to {high:.1%})")
    larger = (per_subject["Retrieval"] > per_subject["Direct"]).sum()
    print(f"Retrieval keeps the larger share in {larger} of 10 subjects, p = {wilcoxon(per_subject['Retrieval'], per_subject['Direct']):.3f}")
    p = holm([wilcoxon(vector(s), picture(s)) for s in STRATEGIES])
    print("vector against picture, 3 tests:", ", ".join(f"{s} {q:.3f}" for s, q in zip(STRATEGIES, p)))
    p = holm([wilcoxon(picture("Retrieval", c), picture("Direct", c)) for c in ("clip_top1", "dinov2_cosine")])
    print(f"pictures of Retrieval against Direct, CLIP Top-1: p_H = {p[0]:.3f}\n")


def wrong_eeg():
    print("Score with shuffled EEG as a percentage of the score with paired EEG, and p_H of each comparison")
    for column in ("clip_top1", "dinov2_top1", "dinov2_cosine", "clip_cosine", "fid"):
        kept = {s: 100 * picture(s, column, "shuffled").mean() / picture(s, column).mean() for s in ("Direct", "Retrieval")}
        line = f"{column:14s} Direct {kept['Direct']:5.1f}  Retrieval {kept['Retrieval']:5.1f}"
        for condition in ("shuffled", "random"):
            p = holm([wilcoxon(picture(s, column), picture(s, column, condition)) for s in STRATEGIES])
            line += f"  | {condition}: " + ", ".join(f"{s} {q:.3f}" for s, q in zip(STRATEGIES, p))
        print(line)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    table_1()
    table_2()
    surviving_share()
    wrong_eeg()
