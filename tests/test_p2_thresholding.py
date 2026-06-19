from P2.p2.bootstrap import ensure_p1_on_path

ensure_p1_on_path()

from P2.p2.calibration import choose_threshold
from P2.p2.thresholding import event_recall_at_iou, filter_preds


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
