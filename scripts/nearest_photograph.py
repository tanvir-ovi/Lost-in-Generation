"""Identify the shown image from the training photograph closest to the EEG vector, without a generator.

    python scripts/nearest_photograph.py    # downloads about 0.16 GB and writes results/nearest_photograph.csv
"""
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pretrained

images = {space: pretrained.image_vectors(space) for space in ("CLIP", "DINOv2")}
concepts = pd.read_csv(ROOT / "splits" / "concept_split.csv").sort_values("concept_id")
train = torch.tensor((concepts.partition == "train").tolist()).repeat_interleave(10)  # ten images for each concept
encoders = pd.read_csv(ROOT / "results" / "encoders.csv").query("space == 'CLIP' and encoder == 'TSConv'")
seeds = encoders.loc[encoders.groupby("subject").validation_score.idxmin()].set_index("subject").seed
eeg, own, rows = pretrained.test_vectors("CLIP", "TSConv"), torch.arange(200), []

for subject, seed in seeds.items():
    nearest = (eeg[f"{subject}_seed{seed}"].float() @ images["CLIP"]["train"][train].float().T).argmax(1)
    row = {"subject": subject, "seed": seed}
    for space, vectors in images.items():
        similarity = vectors["train"][train][nearest].float() @ vectors["test"].float().T
        row[f"{space.lower()}_top1"] = (similarity[own, own] >= similarity.max(1).values).float().mean().item()
        row[f"{space.lower()}_cosine"] = similarity[own, own].mean().item()
    rows.append(row)

table = pd.DataFrame(rows)
table.to_csv(ROOT / "results" / "nearest_photograph.csv", index=False, float_format="%.6g", lineterminator="\n")
print(table.to_string(index=False))
print(f"mean Top-1: CLIP {100 * table.clip_top1.mean():.2f}%, DINOv2 {100 * table.dinov2_top1.mean():.2f}%")
average = F.normalize(images["CLIP"]["train"][train].float().mean(0), dim=0)
print(f"CLIP cosine between the average training vector and the test images: {(images['CLIP']['test'].float() @ average).mean():.3f}")
