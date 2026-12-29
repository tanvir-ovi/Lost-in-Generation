"""EEG dataset and batches with one image per concept."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class EEGConceptDataset(Dataset):
    """Repetition-averaged EEG samples, frozen visual targets, and concept IDs."""

    def __init__(
        self,
        eeg_tensor: torch.Tensor,
        visual_targets: torch.Tensor,
        concept_ids: Sequence[int] | torch.Tensor | np.ndarray,
    ) -> None:
        if eeg_tensor.ndim != 3:
            raise ValueError("eeg_tensor must have shape [N, 63, 250].")
        if visual_targets.ndim != 2:
            raise ValueError("visual_targets must have shape [N, embedding_dim].")
        if eeg_tensor.shape[0] != visual_targets.shape[0]:
            raise ValueError("EEG and visual targets must have the same row count.")

        ids = torch.as_tensor(concept_ids, dtype=torch.long)
        if ids.ndim != 1 or ids.shape[0] != eeg_tensor.shape[0]:
            raise ValueError("concept_ids must be one-dimensional with N elements.")
        if not torch.isfinite(eeg_tensor).all():
            raise ValueError("eeg_tensor contains non-finite values.")
        if not torch.isfinite(visual_targets).all():
            raise ValueError("visual_targets contains non-finite values.")

        self.eeg_tensor = eeg_tensor.float().contiguous()
        self.visual_targets = visual_targets.float().contiguous()
        self.concept_ids = ids.contiguous()

    def __len__(self) -> int:
        return int(self.eeg_tensor.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.eeg_tensor[index].clone(),
            self.visual_targets[index],
            self.concept_ids[index],
        )


class ConceptBatchSampler(Sampler[list[int]]):
    """
    Batch sampler with at most one sample from each concept per batch.

    It works in rounds. Every round draws one shuffled image per concept, so every
    sample occurs once per epoch while InfoNCE never receives same-concept negatives.
    Call ``set_epoch(epoch)`` from the training loop before each contrastive epoch.
    """

    def __init__(
        self,
        concept_ids: Sequence[int] | torch.Tensor | np.ndarray,
        batch_size: int,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        ids = torch.as_tensor(concept_ids, dtype=torch.long).cpu().numpy()

        if ids.ndim != 1 or len(ids) == 0:
            raise ValueError("concept_ids must be a non-empty one-dimensional sequence.")
        if batch_size < 2:
            raise ValueError("batch_size must be at least 2 for InfoNCE.")

        grouped: dict[int, list[int]] = defaultdict(list)
        for index, concept_id in enumerate(ids.tolist()):
            grouped[int(concept_id)].append(index)

        if batch_size > len(grouped):
            raise ValueError(
                "batch_size cannot exceed the number of unique concepts."
            )

        self.grouped = {key: tuple(value) for key, value in grouped.items()}
        self.concepts = np.asarray(sorted(self.grouped), dtype=np.int64)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        shuffled = {
            concept: rng.permutation(np.asarray(indices))
            for concept, indices in self.grouped.items()
        }

        rounds = max(len(indices) for indices in shuffled.values())

        for round_index in range(rounds):
            available = [
                int(concept)
                for concept in self.concepts
                if round_index < len(shuffled[int(concept)])
            ]

            available = rng.permutation(available).tolist()

            for start in range(0, len(available), self.batch_size):
                concept_batch = available[start : start + self.batch_size]

                if self.drop_last and len(concept_batch) < self.batch_size:
                    continue

                yield [
                    int(shuffled[concept][round_index])
                    for concept in concept_batch
                ]

    def __len__(self) -> int:
        rounds = max(len(indices) for indices in self.grouped.values())
        count = 0

        for round_index in range(rounds):
            available = sum(
                round_index < len(indices)
                for indices in self.grouped.values()
            )
            count += (
                available // self.batch_size
                if self.drop_last
                else math.ceil(available / self.batch_size)
            )

        return count


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    contrastive_batches: bool = False,
    seed: int = 42,
    num_workers: int = 2,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """Create a standard shuffled loader or a concept-unique InfoNCE loader."""
    if contrastive_batches:
        if not isinstance(dataset, EEGConceptDataset):
            raise TypeError(
                "contrastive_batches=True requires an EEGConceptDataset."
            )

        return DataLoader(
            dataset,
            batch_sampler=ConceptBatchSampler(
                dataset.concept_ids,
                batch_size=batch_size,
                seed=seed,
                drop_last=drop_last,
            ),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def set_dataloader_epoch(dataloader: DataLoader, epoch: int) -> None:
    """Advance a ConceptBatchSampler deterministically at the start of an epoch."""
    batch_sampler = getattr(dataloader, "batch_sampler", None)

    if isinstance(batch_sampler, ConceptBatchSampler):
        batch_sampler.set_epoch(epoch)
