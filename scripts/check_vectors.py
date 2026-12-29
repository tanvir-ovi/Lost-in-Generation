"""Recompute the Top-1 accuracy of all 240 encoders from the released EEG vectors.

    python scripts/check_vectors.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pretrained import ENCODERS, identification, image_vectors, test_vectors

table = pd.read_csv(ROOT / "results" / "encoders.csv").set_index(["space", "encoder", "subject", "seed"]).top1
for space in ("CLIP", "DINOv2"):
    targets = image_vectors(space)["test"]
    for encoder in ENCODERS:
        scores = {key: identification(z, targets) for key, z in test_vectors(space, encoder).items()}
        assert len(scores) == 30
        for key, top1 in scores.items():
            subject, seed = key.split("_seed")
            assert abs(top1 - table[space, encoder, subject, int(seed)]) < 1e-4, (space, encoder, key)
        print(f"{space:7s}{encoder:10s} Top-1 {100 * sum(scores.values()) / 30:5.2f}%, equal to results/encoders.csv")
