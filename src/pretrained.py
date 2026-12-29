"""Load the released encoders and vectors from Hugging Face."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from models import ContrastiveMLP, CrossAttentionEncoder, MLPProjection

REPO = "Tanvir0vi/Lost-in-Generation"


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


ENCODERS = {"MLP-Cos": MLPProjection, "MLP-NCE": ContrastiveMLP, "XAttn-NCE": CrossAttentionEncoder, "TSConv": TSConv}


def fetch(name):
    return load_file(hf_hub_download(REPO, name))


def load_encoder(space="CLIP", encoder="TSConv", subject=1, seed=42):
    """Return the trained encoder of one subject. Spaces are CLIP and DINOv2, seeds are 7, 42 and 123."""
    model = ENCODERS[encoder]()
    model.load_state_dict(fetch(f"encoders/{space}/{encoder}/sub-{subject:02d}_seed{seed}.safetensors"))
    return model.eval()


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


def identification(vectors, targets):
    """Share of the images whose own vector is the closest of all candidates (Top-1)."""
    return ((vectors @ targets.T).argmax(1) == torch.arange(len(targets))).float().mean().item()
