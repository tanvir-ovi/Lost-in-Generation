"""Load the preprocessed THINGS-EEG2 recordings and average the repetitions."""

from __future__ import annotations

import gc
import pickle
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch


_ARCHIVE_ROOT = PurePosixPath("Visual_decoding_datasets/Preprocessed_data_250Hz")


def _validate_subject_id(subject_id: str) -> None:
    if not isinstance(subject_id, str) or not subject_id.startswith("sub-"):
        raise ValueError("subject_id must be formatted as 'sub-01' through 'sub-10'.")
    try:
        number = int(subject_id.split("-", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError("subject_id must be formatted as 'sub-01' through 'sub-10'.") from error
    if number < 1 or number > 10:
        raise ValueError("subject_id must be between 'sub-01' and 'sub-10'.")


def _member_path(subject_id: str, split: str) -> str:
    if split not in {"training", "test"}:
        raise ValueError("split must be 'training' or 'test'.")
    return str(_ARCHIVE_ROOT / subject_id / f"preprocessed_eeg_{split}.npy")


def _extract_member_directly(
    archive_path: str | Path,
    member: str,
    destination: str | Path,
    buffer_bytes: int = 16 * 1024 * 1024,
) -> Path:
    archive_path = Path(archive_path)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as archive:
        info = archive.getinfo(member)
        if destination.exists() and destination.stat().st_size == info.file_size:
            return destination
        if destination.exists():
            destination.unlink()
        with archive.open(info, "r") as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target, length=buffer_bytes)

    if destination.stat().st_size != info.file_size:
        raise RuntimeError(
            f"Extraction-size mismatch for {member}: expected {info.file_size}, "
            f"found {destination.stat().st_size}."
        )
    return destination


def _load_payload(path: str | Path) -> dict:
    path = Path(path)
    pickle_error = None
    try:
        with path.open("rb") as stream:
            payload = pickle.load(stream)
    except Exception as error:
        pickle_error = repr(error)
        payload = None

    if payload is None:
        try:
            loaded = np.load(path, allow_pickle=True)
            payload = loaded.item() if isinstance(loaded, np.ndarray) and loaded.dtype == object and loaded.shape == () else loaded
        except Exception as numpy_error:
            raise RuntimeError(
                f"Unable to deserialize {path}. pickle.load error: {pickle_error}. "
                f"numpy.load error: {repr(numpy_error)}."
            ) from numpy_error

    if not isinstance(payload, dict):
        raise TypeError(f"Expected dictionary payload, received {type(payload).__name__}.")
    if "preprocessed_eeg_data" not in payload:
        raise KeyError("Payload is missing 'preprocessed_eeg_data'.")
    return payload


def _average_payload(payload: dict, expected_shape: tuple[int, int, int, int], split: str) -> torch.Tensor:
    eeg = payload["preprocessed_eeg_data"]
    if not isinstance(eeg, np.ndarray):
        raise TypeError(f"{split} preprocessed_eeg_data must be a NumPy array.")
    if tuple(eeg.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected {split} EEG shape: expected {expected_shape}, got {tuple(eeg.shape)}."
        )
    if not np.issubdtype(eeg.dtype, np.number):
        raise TypeError(f"{split} EEG must be numeric, got {eeg.dtype}.")

    averaged = np.mean(eeg, axis=1, dtype=np.float32)
    expected_averaged = (expected_shape[0], expected_shape[2], expected_shape[3])
    if tuple(averaged.shape) != expected_averaged:
        raise RuntimeError(
            f"Unexpected averaged {split} EEG shape: expected {expected_averaged}, "
            f"got {tuple(averaged.shape)}."
        )
    if not np.isfinite(averaged).all():
        raise RuntimeError(f"Averaged {split} EEG contains non-finite values.")

    tensor = torch.from_numpy(np.ascontiguousarray(averaged)).float()
    del eeg, averaged
    gc.collect()
    return tensor


def _validate_training_index(index_manifest_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(index_manifest_path).sort_values("eeg_stimulus_index").reset_index(drop=True)
    required = {
        "eeg_stimulus_index", "concept_id", "concept_name", "concept_folder",
        "image_index_within_concept", "member",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"Training index manifest is missing columns: {missing}.")
    if len(frame) != 16540:
        raise RuntimeError(f"Training index must have 16,540 rows, found {len(frame)}.")
    if not np.array_equal(frame["eeg_stimulus_index"].to_numpy(), np.arange(16540)):
        raise RuntimeError("eeg_stimulus_index must be contiguous from 0 through 16,539.")
    return frame


def load_subject_eeg(
    archive_path: str | Path,
    subject_id: str,
    index_manifest_path: str | Path,
    local_dest_dir: str | Path,
) -> tuple[torch.Tensor, pd.DataFrame]:
    """Return repetition-averaged training EEG as float32 [16540, 63, 250]."""
    _validate_subject_id(subject_id)
    index_frame = _validate_training_index(index_manifest_path)
    local_path = Path(local_dest_dir) / subject_id / "preprocessed_eeg_training.npy"
    extracted = _extract_member_directly(
        archive_path, _member_path(subject_id, "training"), local_path
    )
    payload = _load_payload(extracted)
    tensor = _average_payload(payload, (16540, 4, 63, 250), "training")
    del payload
    gc.collect()
    return tensor, index_frame


def load_subject_eeg_test(
    archive_path: str | Path,
    subject_id: str,
    local_dest_dir: str | Path,
) -> torch.Tensor:
    """Return repetition-averaged official test EEG as float32 [200, 63, 250]."""
    _validate_subject_id(subject_id)
    local_path = Path(local_dest_dir) / subject_id / "preprocessed_eeg_test.npy"
    extracted = _extract_member_directly(
        archive_path, _member_path(subject_id, "test"), local_path
    )
    payload = _load_payload(extracted)
    tensor = _average_payload(payload, (200, 80, 63, 250), "test")
    del payload
    gc.collect()
    return tensor
