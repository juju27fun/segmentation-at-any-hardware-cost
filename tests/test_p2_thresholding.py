from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from P2.p2.calibration import choose_threshold
from P2.p2.modeling import apply_event_aux_score
from P2.p2.thresholding import (
    event_recall_at_iou,
    filter_preds,
    filter_preds_by_duration,
    filter_preds_per_class,
    _load_background_paths,
)

import torch
from pathlib import Path


def testfilter_preds_applies_score_threshold_per_sample():
    preds = [[(0, 0.2, 1, 2), (1, 0.7, 3, 4)], [(0, 0.5, 0, 1)]]

    filtered = filter_preds(preds, 0.5)

    assert filtered == [[(1, 0.7, 3, 4)], [(0, 0.5, 0, 1)]]


def test_event_recall_matches_each_gt_once():
    preds = [[(0, 0.9, 0, 10), (0, 0.8, 20, 30)], [(0, 0.5, 0, 5)]]
    gts = [[(0, 1, 9), (0, 21, 29)], [(0, 20, 25)]]

    assert event_recall_at_iou(preds, gts, iou_thresh=0.5) == 2 / 3


def testchoose_threshold_prefers_recall_within_fpr_constraint():
    rows = [
        {"threshold": 0.3, "background_fpr": 0.10, "event_recall@0.5": 0.9, "event_AP@0.5": 0.5, "known_mAP@0.5": 0.5},
        {"threshold": 0.5, "background_fpr": 0.04, "event_recall@0.5": 0.7, "event_AP@0.5": 0.6, "known_mAP@0.5": 0.6},
        {"threshold": 0.7, "background_fpr": 0.03, "event_recall@0.5": 0.6, "event_AP@0.5": 0.8, "known_mAP@0.5": 0.8},
    ]

    chosen, status = choose_threshold(rows, max_background_fpr=0.05)

    assert status == "fpr_constrained"
    assert chosen["threshold"] == 0.5


def test_event_aux_gate_threshold_filters_by_configured_cutoff():
    preds = [[(0, 0.8, 1, 2)], [(1, 0.7, 3, 4)]]
    out = {"event_logits": torch.logit(torch.tensor([0.45, 0.55]))}

    strict = apply_event_aux_score(preds, out, "gate", score_thresh=0.1, gate_threshold=0.5)
    loose = apply_event_aux_score(preds, out, "gate", score_thresh=0.1, gate_threshold=0.4)

    assert strict == [[], [(1, 0.7, 3, 4)]]
    assert loose == [[(0, 0.8, 1, 2)], [(1, 0.7, 3, 4)]]


def test_filter_preds_per_class_applies_class_specific_thresholds():
    preds = [[(0, 0.35, 1, 2), (1, 0.35, 3, 4), (2, 0.55, 5, 6)]]

    filtered = filter_preds_per_class(preds, [0.30, 0.40, 0.60])

    assert filtered == [[(0, 0.35, 1.0, 2.0)]]


def test_filter_preds_by_duration_applies_predicted_width_thresholds():
    preds = [[(0, 0.45, 0, 5), (0, 0.35, 0, 15), (0, 0.31, 0, 25)]]

    filtered = filter_preds_by_duration(preds, thresholds=[0.50, 0.40, 0.30], edges=[10, 20])

    assert filtered == [[(0, 0.31, 0.0, 25.0)]]


def test_load_background_paths_filters_split_kind_and_resolves_relative_paths(tmp_path: Path):
    bg = tmp_path / "bg.npy"
    other = tmp_path / "other.npy"
    bg.write_bytes(b"x")
    other.write_bytes(b"x")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "\n".join(
            [
                "split,source_kind,source_path",
                "test,background,bg.npy",
                "val,background,other.npy",
                "test,particle,other.npy",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert _load_background_paths(manifest, "test", repo_root=tmp_path) == [bg]
