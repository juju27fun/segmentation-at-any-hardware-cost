import numpy as np
import torch

from P2.p2.dcr import (
    BACKGROUND_CLASS,
    IGNORE_LABEL,
    P2DCRDataset,
    P2DCRClassifier,
    crop_feature_window,
    match_proposal,
    per_class_nms,
    refine_sample_predictions,
)


def test_crop_feature_window_pads_left_boundary_to_fixed_length():
    features = np.arange(20, dtype=np.float32).reshape(1, 20)

    crop, meta = crop_feature_window(features, left=0, right=4, context=2.0, crop_len=8)

    assert crop.shape == (1, 8)
    assert meta["left_pad"] > 0
    assert np.isfinite(crop).all()


def test_crop_feature_window_handles_long_event_to_fixed_length():
    features = np.stack([np.linspace(0, 1, 1000, dtype=np.float32)] * 2)

    crop, meta = crop_feature_window(features, left=50, right=950, context=1.5, crop_len=512)

    assert crop.shape == (2, 512)
    assert meta["crop_width"] == 1350.0
    assert meta["left_pad"] > 0
    assert meta["right_pad"] > 0


def test_match_proposal_labels_positive_confusion_background_and_ambiguous():
    gts = [(1, 10.0, 20.0, 1.0), (-1, 40.0, 50.0, 0.0)]

    positive = match_proposal((1, 0.9, 11.0, 19.0), gts)
    confusion = match_proposal((0, 0.8, 11.0, 19.0), gts)
    background = match_proposal((2, 0.7, 70.0, 80.0), gts)
    ambiguous = match_proposal((0, 0.6, 41.0, 49.0), gts)

    assert positive.label == 1
    assert positive.kind == "positive"
    assert confusion.label == 1
    assert confusion.kind == "hard_confusion"
    assert background.label == BACKGROUND_CLASS
    assert background.kind == "hard_background"
    assert ambiguous.label == IGNORE_LABEL
    assert ambiguous.kind == "ignored_ambiguous"


class _FakeDCR(P2DCRClassifier):
    def __init__(self, event_logits, class_logits):
        torch.nn.Module.__init__(self)
        self.event_logits = torch.tensor(event_logits, dtype=torch.float32)
        self.class_logits = torch.tensor(class_logits, dtype=torch.float32)

    def forward(self, crops, metadata=None):
        return {
            "event_logits": self.event_logits[: crops.shape[0]].to(crops.device),
            "class_logits": self.class_logits[: crops.shape[0]].to(crops.device),
        }


def test_refine_sample_predictions_suppresses_background():
    features = np.ones((2, 64), dtype=np.float32)
    classifier = _FakeDCR([-5.0], [[5.0, 0.0, 0.0]])

    refined, decisions = refine_sample_predictions(
        [(0, 0.9, 10.0, 20.0)],
        features,
        classifier,
        device=torch.device("cpu"),
        input_length=64,
        context=1.5,
        crop_len=16,
        background_threshold=0.75,
        class_conf_threshold=0.6,
        class_margin=0.2,
    )

    assert refined == []
    assert decisions[0]["action"] == "suppress_background"


def test_refine_sample_predictions_reclassifies_only_on_confident_margin():
    features = np.ones((2, 64), dtype=np.float32)
    classifier = _FakeDCR(
        [5.0, 5.0],
        [
            [0.1, 4.0, 0.0],
            [1.9, 2.0, 0.0],
        ]
    )

    refined, decisions = refine_sample_predictions(
        [(0, 0.9, 10.0, 20.0), (0, 0.8, 30.0, 40.0)],
        features,
        classifier,
        device=torch.device("cpu"),
        input_length=64,
        context=1.5,
        crop_len=16,
        background_threshold=0.75,
        class_conf_threshold=0.6,
        class_margin=0.2,
    )

    assert refined[0][0] == 1
    assert refined[1][0] == 0
    assert decisions[0]["action"] == "reclassify"
    assert decisions[1]["action"] == "keep"


def test_per_class_nms_runs_after_reclassification():
    preds = [(1, 0.9, 10.0, 20.0), (1, 0.8, 11.0, 19.0), (0, 0.7, 11.0, 19.0)]

    kept = per_class_nms(preds, nms_iou=0.5)

    assert (1, 0.9, 10.0, 20.0) in kept
    assert (1, 0.8, 11.0, 19.0) not in kept
    assert (0, 0.7, 11.0, 19.0) in kept


def test_dcr_classifier_disables_metadata_by_default():
    model = P2DCRClassifier(in_channels=2, hidden=8)

    assert model.use_metadata is False


def test_dcr_dataset_loads_split_shards_and_returns_kind(tmp_path):
    for idx, kind in enumerate(["positive", "hard_background"]):
        np.savez_compressed(
            tmp_path / f"train_dcr_{idx:05d}.npz",
            crops=np.ones((1, 2, 8), dtype=np.float32) * idx,
            labels=np.asarray([idx], dtype=np.int64),
            metadata=np.ones((1, 3), dtype=np.float32),
            kinds=np.asarray([kind], dtype="U32"),
        )

    dataset = P2DCRDataset(tmp_path / "train_dcr.npz")

    assert len(dataset) == 2
    _crop, _metadata, label, kind = dataset[1]
    assert int(label.item()) == 1
    assert kind == "hard_background"
