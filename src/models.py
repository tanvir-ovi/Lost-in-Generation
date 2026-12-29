"""MLP-Cos, MLP-NCE and XAttn-NCE encoders and the contrastive loss."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2_normalize(embeddings: torch.Tensor) -> torch.Tensor:
    return F.normalize(embeddings.float(), p=2, dim=-1)


def clamp_logit_scale_(model: nn.Module, max_scale: float = 100.0) -> None:
    """Clamp a model's learnable CLIP-style temperature after an optimizer step."""
    if max_scale <= 1.0:
        raise ValueError("max_scale must be greater than one.")

    logit_scale = getattr(model, "logit_scale", None)

    if logit_scale is None:
        return

    with torch.no_grad():
        logit_scale.clamp_(max=math.log(max_scale))


def symmetric_infonce_loss(
    eeg_embeddings: torch.Tensor,
    visual_embeddings: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """Symmetric InfoNCE for batches containing one sample per concept."""
    if eeg_embeddings.ndim != 2 or visual_embeddings.ndim != 2:
        raise ValueError("InfoNCE inputs must be two-dimensional.")

    if eeg_embeddings.shape != visual_embeddings.shape:
        raise ValueError(
            "EEG and visual embeddings must have identical shapes."
        )

    device_type = eeg_embeddings.device.type

    with torch.autocast(device_type=device_type, enabled=False):
        eeg_embeddings = l2_normalize(eeg_embeddings.float())
        visual_embeddings = l2_normalize(visual_embeddings.float())

        scale = torch.exp(logit_scale.float().clamp(max=math.log(100.0)))
        logits = scale * (eeg_embeddings @ visual_embeddings.T)
        labels = torch.arange(logits.shape[0], device=logits.device)

        return 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels)
        )


class MLPProjection(nn.Module):
    """MLP-Cos (V1): two hidden layers, trained with the cosine loss."""

    def __init__(
        self,
        in_channels: int = 63,
        time_steps: int = 250,
        embed_dim: int = 1024,
        hidden_dims: Sequence[int] = (512, 512),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one dimension.")

        self.in_channels = int(in_channels)
        self.time_steps = int(time_steps)
        self.embed_dim = int(embed_dim)

        input_dim = self.in_channels * self.time_steps
        layers: list[nn.Module] = [nn.BatchNorm1d(input_dim)]
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, self.embed_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.ndim != 3 or eeg.shape[1:] != (
            self.in_channels,
            self.time_steps,
        ):
            raise ValueError(
                f"Expected [B, {self.in_channels}, {self.time_steps}], "
                f"got {tuple(eeg.shape)}."
            )

        flattened = eeg.reshape(eeg.shape[0], -1)
        return l2_normalize(self.network(flattened))


class ContrastiveMLP(MLPProjection):
    """MLP-NCE (V2): the same layers, trained with the contrastive loss."""

    def __init__(
        self,
        in_channels: int = 63,
        time_steps: int = 250,
        embed_dim: int = 1024,
        hidden_dims: Sequence[int] = (512, 512),
        dropout: float = 0.1,
        initial_temperature: float = 0.07,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            time_steps=time_steps,
            embed_dim=embed_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        if initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive.")

        self.logit_scale = nn.Parameter(
            torch.tensor(
                math.log(1.0 / initial_temperature),
                dtype=torch.float32,
            )
        )

    def contrastive_loss(
        self,
        eeg_embeddings: torch.Tensor,
        visual_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return symmetric_infonce_loss(
            eeg_embeddings,
            visual_embeddings,
            self.logit_scale,
        )


class CrossAttentionEncoder(nn.Module):
    """
    XAttn-NCE (V3): time tokens attend to channel tokens.

    The model creates two real EEG streams at inference time:
    - 25 temporal tokens from non-overlapping width-10 patches across all channels;
    - 63 spatial tokens from each channel's full 250-sample temporal trace.

    Temporal tokens query the spatial-token stream through cross-attention. This is
    genuine spatial-temporal EEG fusion, not visual-target-conditioned inference.
    The visual target enters only through the training loss and retrieval objective.
    """

    def __init__(
        self,
        in_channels: int = 63,
        time_steps: int = 250,
        embed_dim: int = 1024,
        n_heads: int = 8,
        n_layers: int = 2,
        patch_width: int = 10,
        dropout: float = 0.1,
        initial_temperature: float = 0.07,
    ) -> None:
        super().__init__()

        if time_steps % patch_width != 0:
            raise ValueError("time_steps must be divisible by patch_width.")

        if embed_dim % n_heads != 0:
            raise ValueError("embed_dim must be divisible by n_heads.")

        if initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive.")

        self.in_channels = int(in_channels)
        self.time_steps = int(time_steps)
        self.embed_dim = int(embed_dim)
        self.num_temporal_patches = self.time_steps // patch_width

        self.temporal_patch_projection = nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.embed_dim,
            kernel_size=patch_width,
            stride=patch_width,
        )

        self.spatial_trace_projection = nn.Linear(
            self.time_steps,
            self.embed_dim,
        )

        self.temporal_position_embedding = nn.Parameter(
            torch.zeros(1, self.num_temporal_patches, self.embed_dim)
        )

        self.spatial_position_embedding = nn.Parameter(
            torch.zeros(1, self.in_channels, self.embed_dim)
        )

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=n_heads,
            dim_feedforward=self.embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=n_layers,
        )

        self.spatial_norm = nn.LayerNorm(self.embed_dim)

        self.spatial_temporal_cross_attention = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.output_norm = nn.LayerNorm(self.embed_dim)
        self.output_dropout = nn.Dropout(dropout)

        self.logit_scale = nn.Parameter(
            torch.tensor(
                math.log(1.0 / initial_temperature),
                dtype=torch.float32,
            )
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.temporal_position_embedding, std=0.02)
        nn.init.trunc_normal_(self.spatial_position_embedding, std=0.02)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.ndim != 3 or eeg.shape[1:] != (
            self.in_channels,
            self.time_steps,
        ):
            raise ValueError(
                f"Expected [B, {self.in_channels}, {self.time_steps}], "
                f"got {tuple(eeg.shape)}."
            )

        temporal_tokens = self.temporal_patch_projection(eeg).transpose(1, 2)
        temporal_tokens = (
            temporal_tokens + self.temporal_position_embedding
        )
        temporal_tokens = self.temporal_encoder(temporal_tokens)

        spatial_tokens = self.spatial_trace_projection(eeg)
        spatial_tokens = self.spatial_norm(
            spatial_tokens + self.spatial_position_embedding
        )

        fused_temporal_tokens, _ = self.spatial_temporal_cross_attention(
            query=temporal_tokens,
            key=spatial_tokens,
            value=spatial_tokens,
            need_weights=False,
        )

        pooled = (temporal_tokens + fused_temporal_tokens).mean(dim=1)
        embeddings = self.output_dropout(self.output_norm(pooled))

        return l2_normalize(embeddings)

    def contrastive_loss(
        self,
        eeg_embeddings: torch.Tensor,
        visual_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return symmetric_infonce_loss(
            eeg_embeddings,
            visual_embeddings,
            self.logit_scale,
        )
