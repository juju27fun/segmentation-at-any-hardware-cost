import numpy as np

from p2.dcr import BACKGROUND_CLASS
from scripts.training.train_p2_dcr_classifier import _event_weights, _sampler_weights


def test_event_weights_support_background_multiplier():
    labels = np.asarray([0, 1, BACKGROUND_CLASS, BACKGROUND_CLASS], dtype=np.int64)

    base = _event_weights(labels)
    boosted = _event_weights(labels, background_multiplier=3.0)

    assert boosted[0].item() == base[0].item() * 3.0
    assert boosted[1].item() == base[1].item()


def test_event_balanced_sampler_mode_keeps_background_and_event_totals_balanced():
    labels = np.asarray([0, 1, BACKGROUND_CLASS, BACKGROUND_CLASS], dtype=np.int64)

    weights = _sampler_weights(labels, "event_balanced")

    assert np.isclose(weights[labels == BACKGROUND_CLASS].sum(), weights[labels != BACKGROUND_CLASS].sum())


def test_hard_background_sampler_boosts_high_score_hard_negatives():
    labels = np.asarray([0, 1, BACKGROUND_CLASS, BACKGROUND_CLASS, BACKGROUND_CLASS], dtype=np.int64)
    kinds = np.asarray(["positive", "positive", "hard_background", "hard_background", "gt_positive"], dtype="U32")
    metadata = np.asarray(
        [
            [0.0, 0.9, 0.1],
            [0.5, 0.8, 0.1],
            [0.0, 0.9, 0.1],
            [0.0, 0.1, 0.1],
            [1.0, 1.0, 0.1],
        ],
        dtype=np.float32,
    )

    weights = _sampler_weights(
        labels,
        "hard_background_boost",
        kinds=kinds,
        metadata=metadata,
        background_multiplier=2.0,
        hard_background_multiplier=3.0,
        score_power=1.0,
    )

    assert weights[2] > weights[3]
    assert weights[3] > weights[4]
    assert weights[4] > 0.0
