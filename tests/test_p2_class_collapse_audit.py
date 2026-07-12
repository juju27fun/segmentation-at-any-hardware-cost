from __future__ import annotations

import torch

from p2.class_collapse_audit import ERROR_CATEGORIES, classify_event, event_row, is_background_target
from p2.post_decode_audit import Candidate, GroundTruth


def _gt(cid: int = 1) -> GroundTruth:
    return GroundTruth(cid, 100.0, 200.0, ("2um", "4um", "10um")[cid], "short", 100.0, 0, "sample", "test")


def _candidate(cid: int, score: float, left: float = 100.0, right: float = 200.0, raw: float | None = None) -> Candidate:
    return Candidate(cid, score if raw is None else raw, score, left, right, 0, 0, "post_aux", 0.5)


def test_classify_event_exclusive_priority_order() -> None:
    cases = [
        ([_candidate(1, 0.8), _candidate(2, 0.9)], "matched_correct_class_iou050"),
        ([_candidate(2, 0.8)], "matched_wrong_class_iou050"),
        ([_candidate(1, 0.8, 160.0, 260.0)], "localized_iou010_to_050"),
        ([_candidate(1, 0.4)], "below_threshold_correct_candidate"),
        ([_candidate(2, 0.4)], "below_threshold_wrong_class_candidate"),
        ([_candidate(1, 0.8, 300.0, 400.0)], "no_overlap_prediction"),
        ([], "no_prediction"),
    ]
    observed = []
    for candidates, expected in cases:
        category, _, _ = classify_event(_gt(), candidates, 0.5)
        observed.append(category)
        assert category == expected
    assert tuple(observed) == ERROR_CATEGORIES


def test_classify_event_tie_breaks_by_iou_then_score_then_class() -> None:
    lower_iou = _candidate(1, 0.99, 110.0, 210.0)
    exact_lower_score = _candidate(1, 0.60)
    exact_higher_score = _candidate(1, 0.80)
    category, selected, iou = classify_event(_gt(), [lower_iou, exact_lower_score, exact_higher_score], 0.5)
    assert category == "matched_correct_class_iou050"
    assert selected is exact_higher_score
    assert iou == 1.0


def test_event_row_separates_product_suppression_from_raw_score() -> None:
    candidate = _candidate(1, 0.4, raw=0.8)
    row = event_row(
        _gt(),
        [candidate],
        run_tag="run",
        variant="event_only",
        seed=7,
        frozen_threshold=0.5,
        sample_meta={"source_kind": "particle"},
    )
    assert row["error_category"] == "below_threshold_correct_candidate"
    assert row["raw_score_category"] == "matched_correct_class_iou050"
    assert row["max_correct_class_score"] == 0.4
    assert row["max_correct_class_raw_score"] == 0.8


def test_event_row_counts_low_score_candidates_by_predicted_class() -> None:
    row = event_row(
        _gt(),
        [_candidate(0, 0.2), _candidate(1, 0.3), _candidate(1, 0.4)],
        run_tag="run",
        variant="plain",
        seed=7,
        frozen_threshold=0.5,
        sample_meta={},
    )
    assert row["prediction_count_low_score"] == 3
    assert row["class_0_prediction_count_low_score"] == 1
    assert row["class_1_prediction_count_low_score"] == 2
    assert row["class_2_prediction_count_low_score"] == 0


def test_threshold_columns_are_fixed_and_monotone_for_one_candidate() -> None:
    row = event_row(
        _gt(),
        [_candidate(1, 0.08)],
        run_tag="run",
        variant="plain",
        seed=7,
        frozen_threshold=0.5,
        sample_meta={},
    )
    assert row["class_recalled_t001"] is True
    assert row["class_recalled_t005"] is True
    assert row["class_recalled_t010"] is False
    assert row["class_recalled_t020"] is False


def test_ambiguous_only_target_is_not_counted_as_background() -> None:
    ambiguous = torch.tensor([[-1.0, 0.5, 0.1, 0.0]])
    assert is_background_target(ambiguous) is False
    assert is_background_target(torch.zeros((0, 4))) is True
