import argparse
import json
from pathlib import Path

from scripts.summarization.summarize_p2_dcr_candidate_gate import summarize


def _write_summary(path: Path, *, dcr_fpr: float = 0.04) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "by_architecture": [
                    {
                        "source": "dcr",
                        "candidate": "nometa_focal",
                        "runs": 2,
                        "missing_seeds": [],
                        "known_mAP@0.5_mean": 0.58,
                        "event_recall@0.5_mean": 0.70,
                        "background_fpr_max": dcr_fpr,
                        "known_cls_errors_mean": 140.0,
                        "very_long_mAP@0.5_mean": 0.07,
                        "seed_gap_known_mAP@0.5": 0.02,
                    },
                    {
                        "source": "diagnostics",
                        "candidate": "reference_seed7",
                        "runs": 1,
                        "known_mAP@0.5_mean": 0.45,
                        "event_recall@0.5_mean": 0.68,
                        "background_fpr_max": 0.048,
                        "known_cls_errors_mean": 370.0,
                        "very_long_mAP@0.5_mean": 0.05,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )


def _args(tmp_path: Path, summary_path: Path, preflight_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        output_dir=str(tmp_path),
        summary_json=str(summary_path),
        candidate="nometa_focal",
        reference_source="diagnostics",
        gpu_preflight_json=str(preflight_path),
        max_background_fpr=0.05,
        max_seed_gap=0.05,
    )


def test_dcr_candidate_gate_passes_when_candidate_improves_reference(tmp_path):
    summary_path = tmp_path / "p2_dcr_tuning_summary.json"
    preflight_path = tmp_path / "gpu_preflight.json"
    _write_summary(summary_path)
    preflight_path.write_text("{}", encoding="utf-8")

    report = summarize(_args(tmp_path, summary_path, preflight_path))

    assert report["status"] == "pass"
    assert report["delta_vs_reference"]["known_mAP@0.5_mean"] > 0
    assert report["delta_vs_reference"]["known_cls_errors_mean"] < 0
    assert (tmp_path / "dcr_candidate_gate_summary.json").is_file()
    assert (tmp_path / "dcr_candidate_gate_summary.md").is_file()


def test_dcr_candidate_gate_fails_on_max_fpr_regression(tmp_path):
    summary_path = tmp_path / "p2_dcr_tuning_summary.json"
    preflight_path = tmp_path / "gpu_preflight.json"
    _write_summary(summary_path, dcr_fpr=0.066)
    preflight_path.write_text("{}", encoding="utf-8")

    report = summarize(_args(tmp_path, summary_path, preflight_path))

    assert report["status"] == "fail"
    fpr_gate = [row for row in report["gates"] if row["gate"] == "max_background_fpr"][0]
    assert fpr_gate["pass"] is False
