import json
from pathlib import Path

from scripts.summarization.summarize_p2_detector_hardbg_decision import summarize


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_detector_hardbg_decision_promotes_clean_screen(tmp_path):
    _write_json(
        tmp_path / "detector_hardbg_gate_summary.json",
        {
            "status": "pass",
            "promoted_candidates": ["bg50_eventtrain"],
            "candidates": [
                {
                    "candidate": "bg50_eventtrain",
                    "status": "pass",
                    "failed_gates": [],
                }
            ],
        },
    )
    _write_json(
        tmp_path / "background_fpr_confidence" / "background_fpr_confidence_summary.json",
        {
            "summary": [
                {
                    "pipeline": "P2",
                    "variant": "detector_hardbg_bg50_eventtrain",
                    "risk_label": "upper95_all_pass",
                }
            ]
        },
    )

    report = summarize(tmp_path)

    assert report["status"] == "pass"
    assert report["decision"] == "promote_to_evidence_gate_preflight"
    assert report["risky_candidates"] == []


def test_detector_hardbg_decision_holds_when_confidence_is_risky(tmp_path):
    _write_json(
        tmp_path / "detector_hardbg_gate_summary.json",
        {
            "status": "pass",
            "promoted_candidates": ["bg50_ref"],
            "candidates": [
                {
                    "candidate": "bg50_ref",
                    "status": "pass",
                    "failed_gates": [],
                }
            ],
        },
    )
    _write_json(
        tmp_path / "background_fpr_confidence" / "background_fpr_confidence_summary.json",
        {
            "summary": [
                {
                    "pipeline": "P2",
                    "variant": "detector_hardbg_bg50_ref",
                    "risk_label": "point_pass_but_upper95_risky",
                }
            ]
        },
    )

    report = summarize(tmp_path)

    assert report["status"] == "fail"
    assert report["decision"] == "hold_for_fpr_uncertainty"
    assert report["risky_candidates"] == ["bg50_ref"]


def test_detector_hardbg_decision_rejects_failed_gate(tmp_path):
    _write_json(
        tmp_path / "detector_hardbg_gate_summary.json",
        {
            "status": "fail",
            "promoted_candidates": [],
            "candidates": [
                {
                    "candidate": "bg50_ref",
                    "status": "fail",
                    "failed_gates": ["stress_map_gain", "stress_recall_gain"],
                }
            ],
        },
    )

    report = summarize(tmp_path)

    assert report["status"] == "fail"
    assert report["decision"] == "reject_current_screen"
    assert report["failed_gates"] == {"bg50_ref": ["stress_map_gain", "stress_recall_gain"]}
