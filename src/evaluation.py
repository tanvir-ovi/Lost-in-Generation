"""Retrieval metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _float_embeddings(value: torch.Tensor | np.ndarray) -> torch.Tensor:
    tensor = torch.as_tensor(
        value,
        dtype=torch.float32,
    ).detach().cpu().contiguous()

    if tensor.ndim != 2:
        raise ValueError(
            f"Embeddings must have shape [N, D], got {tuple(tensor.shape)}."
        )

    if not torch.isfinite(tensor).all():
        raise ValueError("Embeddings contain non-finite values.")

    return F.normalize(tensor, p=2, dim=1)


def _long_ids(
    value: Sequence[int] | torch.Tensor | np.ndarray,
    length: int,
    name: str,
) -> torch.Tensor:
    tensor = torch.as_tensor(
        value,
        dtype=torch.long,
    ).detach().cpu().contiguous()

    if tensor.ndim != 1 or tensor.shape[0] != length:
        raise ValueError(
            f"{name} must have shape [{length}], got {tuple(tensor.shape)}."
        )

    return tensor


def _ranks_from_scores(
    score_matrix: torch.Tensor,
    target_positions: torch.Tensor,
) -> torch.Tensor:
    ordered_positions = torch.argsort(
        score_matrix,
        dim=1,
        descending=True,
    )

    matches = (
        ordered_positions == target_positions.unsqueeze(1)
    ).nonzero(as_tuple=False)

    if matches.shape[0] != score_matrix.shape[0]:
        raise RuntimeError(
            "Every query must have exactly one target position in the score matrix."
        )

    return matches[:, 1]


def _ranking_metrics(
    score_matrix: torch.Tensor,
    target_positions: torch.Tensor,
    top_k_values: Sequence[int],
) -> dict:
    ranks = _ranks_from_scores(score_matrix, target_positions)
    gallery_size = int(score_matrix.shape[1])

    metrics = {
        "mean_reciprocal_rank": float(
            (1.0 / (ranks.float() + 1.0)).mean().item()
        ),
    }

    for top_k in top_k_values:
        top_k = int(top_k)

        if top_k <= 0:
            raise ValueError("top_k_values must contain positive integers.")

        metrics[f"top_{top_k}"] = float(
            (ranks < min(top_k, gallery_size)).float().mean().item()
        )

    return metrics


def _concept_scores(
    similarity_matrix: torch.Tensor,
    gallery_concept_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    unique_gallery_concept_ids = torch.unique(
        gallery_concept_ids,
        sorted=True,
    )

    concept_score_columns = []

    for concept_id in unique_gallery_concept_ids.tolist():
        image_positions = torch.where(
            gallery_concept_ids == concept_id
        )[0]

        concept_score_columns.append(
            similarity_matrix.index_select(1, image_positions).max(dim=1).values
        )

    return torch.stack(concept_score_columns, dim=1), unique_gallery_concept_ids


def _concept_retrieval_metrics(
    similarity_matrix: torch.Tensor,
    query_concept_ids: torch.Tensor,
    gallery_concept_ids: torch.Tensor,
    top_k_values: Sequence[int],
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    concept_scores, unique_gallery_concept_ids = _concept_scores(
        similarity_matrix,
        gallery_concept_ids,
    )

    concept_position = {
        int(concept_id): position
        for position, concept_id in enumerate(
            unique_gallery_concept_ids.tolist()
        )
    }

    missing_query_concepts = [
        int(concept_id)
        for concept_id in query_concept_ids.tolist()
        if int(concept_id) not in concept_position
    ]

    if missing_query_concepts:
        raise ValueError(
            "Every query concept ID must occur in the gallery. "
            f"Missing examples: {missing_query_concepts[:10]}"
        )

    target_positions = torch.tensor(
        [
            concept_position[int(concept_id)]
            for concept_id in query_concept_ids.tolist()
        ],
        dtype=torch.long,
    )

    return (
        _ranking_metrics(
            concept_scores,
            target_positions,
            top_k_values,
        ),
        concept_scores,
        target_positions,
    )


def _n_way_identification(
    concept_scores: torch.Tensor,
    target_positions: torch.Tensor,
    n_way_values: Sequence[int],
    repeats: int,
    seed: int,
) -> dict:
    if repeats <= 0:
        raise ValueError("n_way_repeats must be positive.")

    gallery_concept_count = int(concept_scores.shape[1])
    available_positions = np.arange(gallery_concept_count, dtype=np.int64)
    rng = np.random.default_rng(seed)

    metrics = {}

    for n_way in n_way_values:
        n_way = int(n_way)

        if n_way < 2 or n_way > gallery_concept_count:
            raise ValueError(
                f"Invalid n-way value {n_way} for a gallery with "
                f"{gallery_concept_count} concepts."
            )

        per_query_scores = []

        for query_index, target_position in enumerate(
            target_positions.numpy()
        ):
            distractor_pool = available_positions[
                available_positions != target_position
            ]

            repeat_hits = []

            for _ in range(repeats):
                distractors = rng.choice(
                    distractor_pool,
                    size=n_way - 1,
                    replace=False,
                )

                candidate_positions = np.concatenate(
                    [np.asarray([target_position]), distractors]
                )

                candidate_scores = concept_scores[
                    query_index,
                    torch.as_tensor(
                        candidate_positions,
                        dtype=torch.long,
                    ),
                ]

                repeat_hits.append(
                    float(candidate_scores.argmax().item() == 0)
                )

            per_query_scores.append(float(np.mean(repeat_hits)))

        metrics[f"{n_way}_way_top_1"] = float(np.mean(per_query_scores))

    return metrics


def _evaluate_components(
    eeg_embeddings: torch.Tensor,
    visual_targets: torch.Tensor,
    concept_ids: torch.Tensor,
    gallery_targets: torch.Tensor,
    gallery_concept_ids: torch.Tensor,
    target_gallery_indices: torch.Tensor | None,
    n_way_values: Sequence[int],
    top_k_values: Sequence[int],
    n_way_repeats: int,
    seed: int,
) -> tuple[dict, torch.Tensor]:
    similarity_matrix = eeg_embeddings @ gallery_targets.T

    concept_metrics, concept_scores, concept_target_positions = (
        _concept_retrieval_metrics(
            similarity_matrix,
            concept_ids,
            gallery_concept_ids,
            top_k_values,
        )
    )

    concept_metrics["n_way_identification"] = _n_way_identification(
        concept_scores=concept_scores,
        target_positions=concept_target_positions,
        n_way_values=n_way_values,
        repeats=n_way_repeats,
        seed=seed,
    )

    metrics = {
        "mean_cosine_similarity_to_exact_visual_target": float(
            (eeg_embeddings * visual_targets).sum(dim=1).mean().item()
        ),
        "concept_retrieval": concept_metrics,
    }

    if target_gallery_indices is not None:
        exact_metrics = _ranking_metrics(
            similarity_matrix,
            target_gallery_indices,
            top_k_values,
        )
        metrics["exact_image_retrieval"] = exact_metrics

    return metrics, similarity_matrix


def evaluate_retrieval(
    eeg_embeddings: torch.Tensor | np.ndarray,
    visual_targets: torch.Tensor | np.ndarray,
    concept_ids: Sequence[int] | torch.Tensor | np.ndarray,
    gallery_targets: torch.Tensor | np.ndarray,
    gallery_concept_ids: Sequence[int] | torch.Tensor | np.ndarray,
    n_way_values: Sequence[int] = (2, 10, 50, 200),
    top_k_values: Sequence[int] = (1, 5, 10),
    n_way_repeats: int = 50,
    seed: int = 42,
    target_gallery_indices: (
        Sequence[int] | torch.Tensor | np.ndarray | None
    ) = None,
    include_shuffled_control: bool = False,
) -> tuple[dict, torch.Tensor]:
    """
    Evaluate cosine-similarity retrieval.

    `concept_retrieval` is the primary semantic metric. A concept score is the
    maximum similarity across gallery images belonging to that concept.

    Set `target_gallery_indices` when each query has a known exact image position in
    the gallery. This additionally reports `exact_image_retrieval`, which is useful
    for development validation with ten images per concept.
    """
    eeg = _float_embeddings(eeg_embeddings)
    targets = _float_embeddings(visual_targets)
    gallery = _float_embeddings(gallery_targets)

    if eeg.shape != targets.shape:
        raise ValueError(
            "eeg_embeddings and visual_targets must have identical shapes."
        )

    if eeg.shape[1] != gallery.shape[1]:
        raise ValueError(
            "Query and gallery embedding dimensions must match."
        )

    query_ids = _long_ids(
        concept_ids,
        eeg.shape[0],
        "concept_ids",
    )

    gallery_ids = _long_ids(
        gallery_concept_ids,
        gallery.shape[0],
        "gallery_concept_ids",
    )

    exact_target_positions = None

    if target_gallery_indices is not None:
        exact_target_positions = _long_ids(
            target_gallery_indices,
            eeg.shape[0],
            "target_gallery_indices",
        )

        if (
            int(exact_target_positions.min()) < 0
            or int(exact_target_positions.max()) >= gallery.shape[0]
        ):
            raise ValueError(
                "target_gallery_indices contains a position outside the gallery."
            )

    metrics, similarity_matrix = _evaluate_components(
        eeg_embeddings=eeg,
        visual_targets=targets,
        concept_ids=query_ids,
        gallery_targets=gallery,
        gallery_concept_ids=gallery_ids,
        target_gallery_indices=exact_target_positions,
        n_way_values=n_way_values,
        top_k_values=top_k_values,
        n_way_repeats=n_way_repeats,
        seed=seed,
    )

    if include_shuffled_control:
        generator = torch.Generator().manual_seed(seed + 10_000)
        permutation = torch.randperm(
            eeg.shape[0],
            generator=generator,
        )

        shuffled_metrics, _ = _evaluate_components(
            eeg_embeddings=eeg.index_select(0, permutation),
            visual_targets=targets,
            concept_ids=query_ids,
            gallery_targets=gallery,
            gallery_concept_ids=gallery_ids,
            target_gallery_indices=exact_target_positions,
            n_way_values=n_way_values,
            top_k_values=top_k_values,
            n_way_repeats=n_way_repeats,
            seed=seed + 10_000,
        )

        metrics["shuffled_eeg_control"] = shuffled_metrics

    return metrics, similarity_matrix.float().cpu()


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable."
    )


def _cpu_state_dict(model_state_dict: dict) -> dict:
    cpu_state = {}

    for key, value in model_state_dict.items():
        if isinstance(value, torch.Tensor):
            cpu_state[key] = value.detach().cpu()
        else:
            cpu_state[key] = value

    return cpu_state


def save_run_artifacts(
    run_dir: str | Path,
    metrics_dict: dict,
    similarity_matrix: torch.Tensor,
    model_state_dict: dict,
    config_dict: dict,
    predicted_embeddings: torch.Tensor | None = None,
    visual_targets: torch.Tensor | None = None,
    gallery_targets: torch.Tensor | None = None,
    query_concept_ids: torch.Tensor | None = None,
    gallery_concept_ids: torch.Tensor | None = None,
    target_gallery_indices: torch.Tensor | None = None,
) -> dict:
    """
    Save metrics, full similarity matrix, checkpoint, configuration, and optional
    embedding-level evaluation artifacts required for later aggregation and figures.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "metrics_path": run_dir / "metrics.json",
        "similarity_matrix_path": run_dir / "similarity_matrix.pt",
        "checkpoint_path": run_dir / "best_model.pth",
        "config_path": run_dir / "config.json",
    }

    paths["metrics_path"].write_text(
        json.dumps(metrics_dict, indent=2, default=_json_default)
    )

    torch.save(
        torch.as_tensor(
            similarity_matrix,
            dtype=torch.float32,
        ).cpu(),
        paths["similarity_matrix_path"],
    )

    torch.save(
        {"model_state_dict": _cpu_state_dict(model_state_dict)},
        paths["checkpoint_path"],
    )

    paths["config_path"].write_text(
        json.dumps(config_dict, indent=2, default=_json_default)
    )

    optional_tensors = {
        "predicted_embeddings_path": predicted_embeddings,
        "visual_targets_path": visual_targets,
        "gallery_targets_path": gallery_targets,
        "query_concept_ids_path": query_concept_ids,
        "gallery_concept_ids_path": gallery_concept_ids,
        "target_gallery_indices_path": target_gallery_indices,
    }

    for output_key, value in optional_tensors.items():
        if value is None:
            continue

        filename = output_key.replace("_path", "") + ".pt"
        tensor_path = run_dir / filename

        if output_key.endswith("concept_ids_path") or output_key == "target_gallery_indices_path":
            tensor = torch.as_tensor(value, dtype=torch.long).cpu()
        else:
            tensor = torch.as_tensor(value, dtype=torch.float32).cpu()

        torch.save(tensor, tensor_path)
        paths[output_key] = tensor_path

    return {
        name: str(path)
        for name, path in paths.items()
    }
