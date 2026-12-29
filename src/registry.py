"""Run registry."""

from __future__ import annotations

import csv
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


REGISTRY_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "notebook",
    "model_variant",
    "target_backbone",
    "subject_id",
    "seed",
    "train_concepts",
    "val_concepts",
    "best_val_top1_200way",
    "test_top1_200way",
    "checkpoint_path",
    "metrics_path",
    "similarity_matrix_path",
]


def _upgrade_header_if_needed(path: Path, required_columns: list[str]) -> list[str]:
    """Preserve an existing registry and add missing required columns safely."""
    if not path.exists() or path.stat().st_size == 0:
        return required_columns.copy()

    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        existing_columns = reader.fieldnames or []
        existing_rows = list(reader)

    effective_columns = list(existing_columns)
    for column in required_columns:
        if column not in effective_columns:
            effective_columns.append(column)

    if effective_columns == existing_columns:
        return effective_columns

    with tempfile.NamedTemporaryFile(
        "w",
        newline="",
        encoding="utf-8",
        delete=False,
        dir=path.parent,
    ) as stream:
        temporary_path = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=effective_columns)
        writer.writeheader()
        for existing_row in existing_rows:
            writer.writerow({column: existing_row.get(column, "") for column in effective_columns})

    os.replace(temporary_path, path)
    return effective_columns


def log_run(registry_csv_path: str | Path, row_dict: Mapping[str, object]) -> dict:
    """
    Append one finished Layer-1 run.

    A UUID4 and UTC timestamp are generated automatically if not supplied. Existing
    project registries are preserved; missing Layer-1 columns are added without
    discarding earlier rows or fields.
    """
    path = Path(registry_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    effective_columns = _upgrade_header_if_needed(path, REGISTRY_COLUMNS)

    row = {column: "" for column in effective_columns}
    row.update({key: value for key, value in row_dict.items() if key in row})
    row["run_id"] = row.get("run_id") or str(uuid.uuid4())
    row["timestamp_utc"] = row.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()
    row["test_top1_200way"] = row.get("test_top1_200way") or ""

    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=effective_columns)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return {column: row.get(column, "") for column in effective_columns}
