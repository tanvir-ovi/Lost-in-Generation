"""Print every number of the paper from the tables in results/.

    python analysis/paper_numbers.py
"""
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RESULTS = Path(__file__).resolve().parents[1] / "results"
CHANCE = 0.5
SPACES, ENCODERS = ["CLIP", "DINOv2"], ["MLP-Cos", "XAttn-NCE", "MLP-NCE", "TSConv"]
STRATEGIES = ["Direct", "Diffusion prior", "Retrieval"]

encoders = pd.read_csv(RESULTS / "encoders.csv")
runs = pd.read_csv(RESULTS / "runs.csv")
photograph = pd.read_csv(RESULTS / "nearest_photograph.csv").set_index("subject")
SUBJECTS = sorted(runs.subject.unique())
DRAWS = np.random.default_rng(20260701).integers(0, len(SUBJECTS), (10000, len(SUBJECTS)))


def encoder(space, name, column):
    """One value for each subject, averaged over the three seeds."""
    rows = encoders[(encoders.space == space) & (encoders.encoder == name)]
    return rows.groupby("subject")[column].mean().to_numpy() * (1 if column == "cosine" else 100)


def score(strategy, column, source="correct EEG", generator="SD1.5", network="TSConv", noise=42):
    """One value for each subject. Accuracies are percentages."""
    if source == "no EEG":
        network = "none"
    rows = runs[(runs.generator == generator) & (runs.encoder == network) & (runs.strategy == strategy) & (runs.input == source) & (runs.noise_seed == noise)]
    values = rows.set_index("subject")[column].reindex(SUBJECTS).to_numpy()
    return values * 100 if "top" in column else values


def exists(strategy, **setting):
    return not np.isnan(score(strategy, "clip_top1", **setting)).any()


def wilcoxon(a, b):
    """Two-sided exact Wilcoxon signed-rank test. Zeros are dropped and ties share their rank."""
    d = (np.asarray(a) - np.asarray(b)).round(6)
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


def interval(values):
    """95% bootstrap interval over the subjects."""
    return np.percentile(values, [2.5, 97.5])


def mean_sd(x, digits=2):
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}"


def share(after, before):
    """Share of the accuracy above chance that remains between two points."""
    kept = lambda a, b: 100 * (a - CHANCE) / (b - CHANCE)
    low, high = interval(kept(after[DRAWS].mean(1), before[DRAWS].mean(1)))
    return f"{kept(after.mean(), before.mean()):.0f}% (CI {low:.0f} to {high:.0f})"


def table_1():
    rng, rows = np.random.default_rng(20260701), []
    for space, name in product(SPACES, ENCODERS):
        top1 = encoder(space, name, "top1")
        low, high = interval(top1[rng.integers(0, len(SUBJECTS), DRAWS.shape)].mean(1))
        rows.append([space, name, mean_sd(top1), f"{low:.2f} to {high:.2f}", mean_sd(encoder(space, name, "top5")),
                     f"{encoder(space, name, 'shuffled_top1').mean():.2f}", f"{encoder(space, name, 'cosine').mean():.3f}"])
    print("Table I. Identification of the shown image from the EEG vector (%)")
    print(pd.DataFrame(rows, columns=["space", "encoder", "Top-1", "95% CI", "Top-5", "shuffled Top-1", "cosine"]).to_string(index=False))
    p = holm([wilcoxon(encoder(s, n, "top1"), encoder(s, n, "shuffled_top1")) for s, n in product(SPACES, ENCODERS)])
    print(f"correct against shuffled EEG, 8 tests: p_H from {p.min():.3f} to {p.max():.3f}")
    p = holm([wilcoxon(encoder("CLIP", n, "top1"), encoder("DINOv2", n, "top1")) for n in ENCODERS])
    print("CLIP against DINOv2, 4 tests:", ", ".join(f"{n} {q:.3f}" for n, q in zip(ENCODERS, p)))
    pairs = [(s, a, b) for s in SPACES for a, b in combinations(ENCODERS, 2)]
    p = dict(zip(pairs, holm([wilcoxon(encoder(s, a, "top1"), encoder(s, b, "top1")) for s, a, b in pairs])))
    print(f"MLP-NCE against TSConv in the CLIP space, 12 tests: p_H = {p['CLIP', 'MLP-NCE', 'TSConv']:.3f}\n")


def table_2(generator="SD1.5"):
    rows = []
    cases = [("True image vector", "no EEG"), ("Text prompt only", "no EEG"), *product(STRATEGIES, ("correct EEG", "wrong EEG"))]
    for strategy, source in cases:
        get = lambda column: score(strategy, column, source, generator)
        vector = get("vector_top1")
        rows.append([strategy, source, "" if np.isnan(vector).any() else mean_sd(vector), *(mean_sd(get(c)) for c in ("clip_top1", "clip_top5", "dinov2_top1")),
                     *(f"{get(c).mean():.3f}" for c in ("clip_cosine", "dinov2_cosine")), mean_sd(get("fid"))])
    print(f"{'Table II' if generator == 'SD1.5' else 'Same scores'}. Pictures of {generator} with TSConv")
    print(pd.DataFrame(rows, columns=["strategy", "input", "vector Top-1", "CLIP Top-1", "CLIP Top-5", "DINOv2 Top-1", "CLIP cosine", "DINOv2 cosine", "FID"]).to_string(index=False), "\n")


def table_3():
    settings = {"Main setting": {}, "Second noise sample": {"noise": 7}, "Third noise sample": {"noise": 123}, "SDXL-Turbo": {"generator": "SDXL-Turbo"}, "MLP-NCE encoder": {"network": "MLP-NCE"}}
    rows = [[name, *(mean_sd(score(s, "clip_top1", **k)) if exists(s, **k) else "--" for s in STRATEGIES)] for name, k in settings.items()]
    print("Table III. Picture Top-1 accuracy in other settings (%)")
    print(pd.DataFrame(rows, columns=["setting", *STRATEGIES]).to_string(index=False), "\n")


def same_images(setting):
    """Images identified from the EEG vector, from the picture and from both, for each subject."""
    t = pictures[pictures.setting == setting]
    before, after = t.eeg_rank == 0, t.clip_rank == 0
    return [x.groupby(t.subject).sum().reindex(SUBJECTS).to_numpy() for x in (before, after, before & after)]


def what_survives(generator="SD1.5"):
    print(f"What survives, {generator}")
    for strategy, short in zip(STRATEGIES, ("direct", "prior", "retrieval")):
        z, c, u = (score(strategy, f"{k}_top1", generator=generator) for k in ("eeg", "vector", "clip"))
        before, after, both = same_images(f"{generator}_TSConv_{short}_correct_noise42")
        low, high = interval(100 * both[DRAWS].sum(1) / before[DRAWS].sum(1))
        print(f"{strategy:16s} EEG {z.mean():.2f}, driving vector {c.mean():.2f}, picture {u.mean():.2f} | EEG to picture {share(u, z)} | driving vector to picture {share(u, c)} | "
              f"K = {100 * both.sum() / before.sum():.0f}% (CI {low:.0f} to {high:.0f}), {both.sum()} of {before.sum()} images, {after.sum()} identified from the pictures")
    pairs = list(combinations(STRATEGIES, 2))
    raw = [wilcoxon(score(a, "clip_top1", generator=generator), score(b, "clip_top1", generator=generator)) for a, b in pairs]
    print("picture Top-1, 3 tests:", ", ".join(f"{a} against {b} p = {p:.3f}, p_H = {q:.3f}" for (a, b), p, q in zip(pairs, raw, holm(raw))))
    for name, column in (("CLIP", "clip_top1"), ("DINOv2", "dinov2_top1")):
        near = photograph[column].reindex(SUBJECTS).to_numpy() * 100
        p = holm([wilcoxon(score(s, column, generator=generator), near) for s in STRATEGIES[1:]])
        print(f"closest training photograph, {name} Top-1 {mean_sd(near)}, 2 tests:", ", ".join(f"{s} p_H = {q:.3f}" for s, q in zip(STRATEGIES[1:], p)))
    print()


def wrong_eeg(generator="SD1.5"):
    print(f"Wrong EEG, {generator}: share of the correct-EEG score that is kept, and p_H over the three strategies")
    for column in ("clip_top1", "dinov2_top1", "clip_cosine", "dinov2_cosine", "ssim", "pixel_correlation", "fid", "kid"):
        a, b = ([score(s, column, source, generator) for s in STRATEGIES] for source in ("correct EEG", "wrong EEG"))
        p = holm([wilcoxon(x, y) for x, y in zip(a, b)])
        print(f"{column:18s}" + "  ".join(f"{s} {100 * y.mean() / x.mean():.0f}% ({q:.3f})" for s, x, y, q in zip(STRATEGIES, a, b, p)))
    print("image that the EEG came from, CLIP Top-1:", ", ".join(f"{s} {score(s, 'clip_top1_source', 'wrong EEG', generator).mean():.2f}" for s in STRATEGIES))
    prompt = score("Text prompt only", "clip_cosine", "no EEG", generator)
    a = [score(s, "clip_cosine", generator=generator) for s in STRATEGIES]
    p = holm([wilcoxon(x, prompt) for x in a])
    print(f"CLIP cosine against text prompt only ({prompt.mean():.3f}), 3 tests:", ", ".join(f"{s} {x.mean():.3f} p_H = {q:.3f}" for s, x, q in zip(STRATEGIES, a, p)), "\n")


def encoders_after_generator():
    print("TSConv minus MLP-NCE, Top-1 in percentage points")
    print(f"EEG vector         {(score('Direct', 'eeg_top1') - score('Direct', 'eeg_top1', network='MLP-NCE')).mean():+.2f}")
    a, b = ([score(s, "clip_top1", network=n) for s in ("Direct", "Retrieval")] for n in ("TSConv", "MLP-NCE"))
    p = holm([wilcoxon(x, y) for x, y in zip(a, b)])
    for s, x, y, q in zip(("Direct", "Retrieval"), a, b, p):
        print(f"{'picture, ' + s:19s}{(x - y).mean():+.2f}, p_H = {q:.3f}")
    print("cosine between the driving vector and the shown image:", ", ".join(f"{s} {score(s, 'vector_cosine').mean():.2f}" for s in STRATEGIES))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pictures = pd.read_csv(RESULTS / "pictures.csv.gz")
    table_1()
    table_2()
    table_3()
    what_survives()
    wrong_eeg()
    table_2("SDXL-Turbo")
    what_survives("SDXL-Turbo")
    wrong_eeg("SDXL-Turbo")
    encoders_after_generator()
