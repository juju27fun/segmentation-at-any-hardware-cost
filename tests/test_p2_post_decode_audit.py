from P2.p2.post_decode_audit import Candidate, GroundTruth, classify_gt_failure, duration_label


def _gt():
    return GroundTruth(
        cid=1,
        left=100.0,
        right=200.0,
        class_name="4um",
        duration_label="short",
        width=100.0,
        sample_index=0,
        sample_id="sample",
        split="test",
    )


def _cand(cid=1, raw=0.7, aux=0.7, left=100.0, right=200.0, stage="post_aux", removal_stage=None):
    return Candidate(
        cid=cid,
        raw_score=raw,
        aux_score=aux,
        left=left,
        right=right,
        level=0,
        point_index=1,
        stage=stage,
        event_prob=0.5,
        removal_stage=removal_stage,
    )


def test_post_decode_audit_classifies_operating_match():
    row = classify_gt_failure(
        _gt(),
        final_candidates=[_cand()],
        post_aux_candidates=[_cand()],
        post_nms_candidates=[_cand(stage="post_nms")],
        pre_nms_candidates=[],
        pre_topk_candidates=[],
        threshold=0.5,
    )

    assert row["reason"] == "matched_at_operating_threshold"
    assert row["best_iou"] == 1.0


def test_post_decode_audit_separates_event_aux_suppression_from_low_raw_score():
    suppressed = _cand(raw=0.7, aux=0.4)
    row = classify_gt_failure(
        _gt(),
        final_candidates=[],
        post_aux_candidates=[suppressed],
        post_nms_candidates=[_cand(raw=0.7, aux=0.7, stage="post_nms")],
        pre_nms_candidates=[],
        pre_topk_candidates=[],
        threshold=0.5,
    )

    assert row["reason"] == "candidate_low_event_aux_score"

    low = _cand(raw=0.4, aux=0.4)
    row = classify_gt_failure(
        _gt(),
        final_candidates=[],
        post_aux_candidates=[low],
        post_nms_candidates=[_cand(raw=0.4, aux=0.4, stage="post_nms")],
        pre_nms_candidates=[],
        pre_topk_candidates=[],
        threshold=0.5,
    )

    assert row["reason"] == "candidate_below_threshold"


def test_post_decode_audit_marks_class_confusion_before_missed():
    row = classify_gt_failure(
        _gt(),
        final_candidates=[_cand(cid=2)],
        post_aux_candidates=[_cand(cid=2)],
        post_nms_candidates=[],
        pre_nms_candidates=[],
        pre_topk_candidates=[],
        threshold=0.5,
    )

    assert row["reason"] == "class_confusion"
    assert row["best_class_name"] == "10um"


def test_post_decode_audit_marks_nms_or_topk_removal():
    row = classify_gt_failure(
        _gt(),
        final_candidates=[],
        post_aux_candidates=[],
        post_nms_candidates=[],
        pre_nms_candidates=[_cand(stage="pre_nms")],
        pre_topk_candidates=[],
        threshold=0.5,
    )

    assert row["reason"] == "removed_by_nms_or_topk"
    assert row["best_stage"] == "pre_nms"

    row = classify_gt_failure(
        _gt(),
        final_candidates=[],
        post_aux_candidates=[],
        post_nms_candidates=[],
        pre_nms_candidates=[],
        pre_topk_candidates=[_cand(stage="pre_topk")],
        threshold=0.5,
    )

    assert row["reason"] == "removed_by_nms_or_topk"
    assert row["best_removal_stage"] == "topk"


def test_duration_label_defaults_match_p2_bins():
    assert duration_label(999.0) == "short"
    assert duration_label(1200.0) == "medium"
    assert duration_label(1700.0) == "long"
    assert duration_label(2200.0) == "very_long"
