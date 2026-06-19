"""Dataset helpers for P2 multimodal feature caches."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset


AmbiguousMode = Literal["mark_ignore", "drop", "as_background", "keep"]


def load_label_file(
    path: Path,
    ambiguous_class_id: int = 3,
    ambiguous_mode: AmbiguousMode = "mark_ignore",
) -> torch.Tensor:
    """Load YOLO rows as ``class_id, center, width, class_weight``.

    ``class_weight`` is 0 for ambiguous rows in ``mark_ignore`` mode. That
    gives the P2 training path enough information to mask classification while
    keeping the event interval available for localization/objectness.
    """

    if not path.is_file() or path.stat().st_size == 0:
        return torch.zeros((0, 4), dtype=torch.float32)

    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"bad label line in {path}: {line!r}")
            cid = int(float(parts[0]))
            center = float(parts[1])
            width = float(parts[2])
            if cid == ambiguous_class_id:
                if ambiguous_mode in {"drop", "as_background"}:
                    continue
                if ambiguous_mode == "mark_ignore":
                    rows.append([-1.0, center, width, 0.0])
                    continue
            rows.append([float(cid), center, width, 1.0])

    if not rows:
        return torch.zeros((0, 4), dtype=torch.float32)
    return torch.tensor(rows, dtype=torch.float32)


class P2MultimodalDataset(Dataset):
    """Load cached P2 feature tensors and YOLO-style labels."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        ambiguous_class_id: int = 3,
        ambiguous_mode: AmbiguousMode = "mark_ignore",
        channel_indices: list[int] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.ambiguous_class_id = int(ambiguous_class_id)
        self.ambiguous_mode = ambiguous_mode
        self.channel_indices = channel_indices
        manifest_path = self.root / "manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing manifest: {manifest_path}")

        self.rows = []
        with manifest_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("split") == split:
                    self.rows.append(row)
        if not self.rows:
            raise RuntimeError(f"no rows for split={split!r} in {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        feature_path = self.root / row["feature_path"]
        label_path = self.root / row["label_path"]
        features = np.load(feature_path).astype(np.float32)
        if features.ndim != 2:
            raise ValueError(
                f"expected cached feature shape (C, L), got {features.shape}: "
                f"{feature_path}"
            )
        if self.channel_indices is not None:
            features = features[self.channel_indices]
        if not np.isfinite(features).all():
            raise ValueError(f"non-finite values in {feature_path}")
        targets = load_label_file(
            label_path,
            ambiguous_class_id=self.ambiguous_class_id,
            ambiguous_mode=self.ambiguous_mode,
        )
        return torch.from_numpy(features), targets, row


def p2_collate(batch):
    features, targets, rows = zip(*batch)
    return torch.stack(features, dim=0), list(targets), list(rows)
