"""Load the released encoders, diffusion priors and vectors from Hugging Face."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from models import ContrastiveMLP, CrossAttentionEncoder, MLPProjection

REPO = "Tanvir0vi/Lost-in-Generation"
LENGTH = 22.2007  # mean length of the raw CLIP vectors of the training images


class TSConv(nn.Module):
    """One convolution over time and one over the channels, with the layer sizes of NICE."""

    def __init__(self, channels=63, samples=250, dim=1024, k=40, m1=25, m2=51, stride=5, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, k, (1, m1)), nn.AvgPool2d((1, m2), (1, stride)), nn.BatchNorm2d(k), nn.ELU(),
            nn.Conv2d(k, k, (channels, 1)), nn.BatchNorm2d(k), nn.ELU(), nn.Dropout(dropout), nn.Flatten())
        width = k * ((samples - m1 + 1 - m2) // stride + 1)
        self.project = nn.Linear(width, dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, eeg):
        return F.normalize(self.project(self.features(eeg.unsqueeze(1))).float(), dim=-1)


class DiffusionPrior(nn.Module):
    """Predicts the clean image vector from a noisy one, the EEG vector and the noise level."""

    def __init__(self, dim=1024, width=2048, blocks=3, dropout=0.1):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.enter = nn.Linear(2 * dim, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                                  nn.Dropout(dropout), nn.Linear(width, width)) for _ in range(blocks))
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, x, condition, t):
        f = torch.exp(-math.log(1e4) * torch.arange(64) / 63) * t.float().unsqueeze(1)
        time_code = self.time(torch.cat([f.sin(), f.cos()], 1))
        h = self.enter(torch.cat([x, condition], 1))
        for block in self.blocks:
            h = h + block(h + time_code)
        return self.leave(h)


ENCODERS = {"MLP-Cos": MLPProjection, "MLP-NCE": ContrastiveMLP, "XAttn-NCE": CrossAttentionEncoder, "TSConv": TSConv}


def fetch(name):
    return load_file(hf_hub_download(REPO, name))


def load_encoder(space="CLIP", encoder="TSConv", subject=1, seed=42):
    """Return the trained encoder of one subject. Spaces are CLIP and DINOv2, seeds are 7, 42 and 123."""
    model = ENCODERS[encoder]()
    model.load_state_dict(fetch(f"encoders/{space}/{encoder}/sub-{subject:02d}_seed{seed}.safetensors"))
    return model.eval()


def load_prior(subject=1):
    """Return the diffusion prior of one subject with its scaling and guidance strength."""
    saved = fetch(f"priors/sub-{subject:02d}.safetensors")
    model = DiffusionPrior()
    model.load_state_dict({k[6:]: v for k, v in saved.items() if k.startswith("model.")})
    return {"model": model.eval(), **{k: saved[k] for k in ("mean", "scale", "guidance")}}


@torch.inference_mode()
def prior_vectors(prior, vectors, seed=0, levels=1000, steps=50):
    """Turn EEG vectors [images, 1024] into image vectors of unit length."""
    keep = torch.cumprod(1 - torch.linspace(1e-4, 0.02, levels), 0)
    condition = vectors * math.sqrt(vectors.shape[1])
    x = torch.randn(condition.shape, generator=torch.Generator().manual_seed(seed))
    schedule = torch.linspace(levels - 1, 0, steps).round().long().tolist()
    for i, t in enumerate(schedule):
        level = torch.full((len(x),), t)
        clean, free = (prior["model"](x, c, level) for c in (condition, torch.zeros_like(condition)))
        clean = free + prior["guidance"] * (clean - free)
        noise = (x - keep[t].sqrt() * clean) / (1 - keep[t]).sqrt()
        a = keep[schedule[i + 1]] if i + 1 < steps else torch.tensor(1.0)
        x = a.sqrt() * clean + (1 - a).sqrt() * noise
    return F.normalize(x * prior["scale"] + prior["mean"], dim=1)


def scale(eeg, subject=1):
    """Scale averaged EEG of shape [images, 63, 250] with the training statistics of the subject."""
    s = fetch(f"scalers/sub-{subject:02d}.safetensors")
    return (eeg - s["mean"]) / s["std"]


def image_vectors(space="CLIP"):
    """Unit-length vectors of the training images [16540, 1024] and the test images [200, 1024]."""
    return fetch(f"image_vectors/{space}.safetensors")


def test_vectors(space="CLIP", encoder="TSConv"):
    """EEG vectors of the 200 test images for every subject and seed, with keys such as sub-01_seed42."""
    return fetch(f"test_vectors/{space}/{encoder}.safetensors")


def driving_vectors(setting="SD1.5_TSConv_direct_correct_noise42"):
    """Vectors that entered the generator for every subject."""
    return {k: v.float() for k, v in fetch(f"driving_vectors/{setting}.safetensors").items()}


def picture_vectors(setting="SD1.5_TSConv_direct_correct_noise42", space="CLIP"):
    """Unit-length vectors of the drawn pictures for every subject."""
    return {k: F.normalize(v.float(), dim=1) for k, v in fetch(f"picture_vectors/{space}/{setting}.safetensors").items()}


def identification(vectors, targets):
    """Share of the images whose own vector is the closest of all candidates (Top-1)."""
    return ((vectors @ targets.T).argmax(1) == torch.arange(len(targets))).float().mean().item()
