"""Backward-compatible imports for P2 multimodal datasets."""

from P2.p2.dataset import AmbiguousMode, P2MultimodalDataset, load_label_file, p2_collate

__all__ = [
    "AmbiguousMode",
    "P2MultimodalDataset",
    "load_label_file",
    "p2_collate",
]
