"""Validate masked SFT examples and align next-token prediction positions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "pipeline" / "sft_export"
IGNORE = -100
Example = dict[str, list[int]]


def load_dataset(directory: str | Path, max_len: int = 0) -> list[Example]:
    rows = []
    for path in sorted(Path(directory).glob("*.json")):
        example = json.loads(path.read_text(encoding="utf-8"))
        ids, labels = example["input_ids"], example["labels"]
        if len(ids) != len(labels):
            raise ValueError(f"{path}: token and label counts differ")
        if max_len and len(ids) > max_len:
            continue
        if not any(label != IGNORE for label in labels[1:]):
            raise ValueError(f"{path}: no supervised next tokens")
        if any(label not in (IGNORE, token) for token, label in zip(ids, labels)):
            raise ValueError(f"{path}: labels must match input tokens or be masked")
        rows.append({"input_ids": ids, "labels": labels})
    if not rows:
        raise ValueError(f"No training examples in {directory} after length filtering")
    return rows


class Collator:
    """The selective output projection supports one trajectory per device."""

    def __call__(self, batch: list[Example]) -> dict[str, Tensor]:
        import torch

        if len(batch) != 1:
            raise ValueError("Expected one trajectory per micro-batch")
        ids = torch.tensor([batch[0]["input_ids"]], dtype=torch.long)
        return {
            "input_ids": ids,
            "labels": torch.tensor([batch[0]["labels"]], dtype=torch.long),
            "attention_mask": torch.ones_like(ids),
        }


def shifted_targets(ids: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Return hidden-state positions t and their unmasked labels at t+1."""
    if ids.ndim != 2 or ids.shape[0] != 1 or labels.shape != ids.shape:
        raise ValueError("Expected matching [1, sequence_length] inputs and labels")
    targets = labels[0, 1:]
    positions = (targets != IGNORE).nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError("No supervised next tokens")
    return positions, targets.index_select(0, positions)
