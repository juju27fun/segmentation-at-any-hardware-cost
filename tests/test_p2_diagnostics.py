import json
from argparse import Namespace
from pathlib import Path

from p2.diagnostics import build_diagnostic_report, choose_run_threshold, dominant_failure
from scripts.summarization.summarize_p2_evidence_gate import summarize
from scripts.audit.diagnose_p2_run import diagnose


def _collected_fixture():
    preds = [
        [(0, 0.90, 10, 20), (0, 0.80, 10, 20)],
        [(2, 0.90, 30, 40)],
        [(2, 0.90, 60, 80)],
        [(1, 0.90, 1, 5)],
        [],
    ]
    known_gts = [
        [(0, 10, 20)],
        [(1, 30, 40)],
        [(2, 50, 70)],
        [],
        [(0, 5, 15)],
    ]
    return {
        "preds": preds,
        "known_gts": known_gts,
        "event_gts": [[(0, l, r) for _cid, l, r in sample] for sample in known_gts],
        "background_scores": [0.90],
        "background_scores_by_class": [[0.0, 0.90, 0.0]],
        "background_pred_counts": [1],
        "channels": ["signal"],
    }


def test_build_diagnostic_report_decomposes_failures():
    report = build_diagnostic_report(
        run={"dataset": "cache"},
        run_tag="unit",
        split="test",
        collected=_collected_fixture(),
        threshold=0.5,
        threshold_source="run_score_thresh",
    )

    counts = report["tide"]["counts"]
    assert counts["TP"] == 1
    assert counts["cls"] == 1
    assert counts["loc"] == 1
    assert counts["dup"] == 1
    assert counts["bg"] == 1
    assert counts["missed"] == 3
    assert report["background_fpr"] == 1.0
    assert report["confusion"][-1][1] == 1
    assert report["dominant_failure"]["label"] in {
        "missed_events",
        "background_hallucination",
        "duration_scale_weakness",
    }


def test_choose_run_threshold_uses_calibration_or_fallback():
    run = {"run_tag": "r1", "score_thresh": 0.3}
    reports = [{"run_tag": "r1", "chosen_threshold": 0.52}]

    assert choose_run_threshold(run, "r1", "calibrated", reports) == (0.52, "calibrated")
    assert choose_run_threshold(run, "missing", "calibrated", reports) == (0.3, "run_score_thresh")
    assert choose_run_threshold(run, "r1", "run", reports) == (0.3, "run_score_thresh")


def test_dominant_failure_prefers_background_when_it_dominates():
    report = {
        "event_tide": {"counts": {"bg": 9, "missed": 1}},
        "tide": {"counts": {"loc": 2, "cls": 1, "dup": 0}},
        "scale_metrics": {"by_duration": {"bins": []}},
    }

    assert dominant_failure(report)["label"] == "background_hallucination"


def test_diagnose_selects_explicit_calibration_target(tmp_path, monkeypatch):
    run = {"run_tag": "r1", "score_thresh": 0.3}
    run_path = tmp_path / "run.json"
    calibration_path = tmp_path / "calibration.json"
    _write_json(run_path, run)
    calibration_path.write_text(
        json.dumps(
            [
                {"run_tag": "r1", "max_background_fpr": 0.01, "chosen_threshold": 0.8},
                {"run_tag": "r1", "max_background_fpr": 0.10, "chosen_threshold": 0.4},
            ]
        ),
        encoding="utf-8",
    )
    captured = {}
    monkeypatch.setattr("scripts.audit.diagnose_p2_run.collect_predictions", lambda *args, **kwargs: {})

    def fake_report(**kwargs):
        captured["threshold"] = kwargs["threshold"]
        return {"run_tag": "r1", "split": "test"}

    monkeypatch.setattr("scripts.audit.diagnose_p2_run.build_diagnostic_report", fake_report)
    monkeypatch.setattr("scripts.audit.diagnose_p2_run.write_diagnostic_artifacts", lambda *args: {})

    diagnose(
        Namespace(
            output_dir=str(tmp_path),
            run_json=str(run_path),
            calibrated_thresholds=str(calibration_path),
            calibrated_target_fpr=0.10,
            per_class_calibrated_thresholds=None,
            duration_calibrated_thresholds=None,
            threshold_source="calibrated",
            checkpoint_dir=str(tmp_path),
            batch_size=1,
            split="test",
            event_aux_score_mode_override=None,
            event_aux_gate_threshold_override=None,
            event_class_aux_score_mode_override=None,
            artifact_suffix="_final",
        )
    )

    assert captured["threshold"] == 0.4


def _write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_gate_summary_requires_diagnostics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = Path("out")
    gate = Path("gate")
    run = {
        "run_tag": "tcn1d-fcos-p2-seed42-gate_sanity_full_s42",
        "test_mAP@0.5": 0.90,
    }
    _write_json(output / "runs" / "run.json", run)
    _write_json(output / "calibrated_thresholds_fpr005.json", [])
    (output / "summary.csv").write_text("x\n", encoding="utf-8")
    (output / "leaderboard.md").write_text("# x\n", encoding="utf-8")
    _write_json(gate / "source_v3_preflight.json", {"status": "pass"})
    _write_json(gate / "source_c1_preflight.json", {"status": "pass"})
    _write_json(Path("datasets/interim/segmentation-at-any-hardware-cost/p2_v3_multimodal_sanity_dual_clean_candidate_v0/feature_cache_audit.json"), {"status": "pass"})
    _write_json(Path("datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0/feature_cache_audit.json"), {"status": "pass"})

    report = summarize(output, gate, "_fpr005")

    diagnostics_gate = [item for item in report["promotion_gates"] if item["gate"] == "per_run_diagnostics"][0]
    assert diagnostics_gate["pass"] is False
    assert report["dominant_blocker"]["label"] == "background_fpr"
