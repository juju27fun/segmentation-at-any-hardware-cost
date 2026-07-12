import json
import csv
from pathlib import Path

import pytest

from scripts.summarization.finalize_p2_study import build_decision, write_outputs


def _write(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _stats(value: float) -> dict[str, float | int]:
    return {"n": 5, "mean": value, "std": 0.01, "min": value - 0.01, "max": value + 0.01, "gap": 0.02, "ci95_half": 0.01}


@pytest.mark.parametrize(
    ("status", "eligible", "collapse", "disposition", "claim_fragment"),
    [
        ("pass", True, False, "accept_final_candidate", "provides the reported"),
        ("bounded", False, True, "bounded_reference_reject_strong_claim", "no strong positive P2 claim"),
    ],
)
def test_build_and_write_final_decision(
    tmp_path: Path,
    status: str,
    eligible: bool,
    collapse: bool,
    disposition: str,
    claim_fragment: str,
):
    final_dir = tmp_path / "final"
    factorial_dir = tmp_path / "factorial"
    paper_path = tmp_path / "paper.json"
    provenance_path = tmp_path / "provenance.json"
    latency_path = tmp_path / "latency.csv"
    candidates = []
    diagnostics = []
    for variant, map50 in (("plain", 0.25), ("scale_event", 0.28)):
        candidates.append(
            {
                "variant": variant,
                "eligible": eligible,
                "failures": [] if eligible else ["class_collapse"],
                "standard": {
                    "known_mAP@0.5": _stats(map50),
                    "event_AP@0.5": _stats(0.40),
                    "event_recall@0.5": _stats(0.65),
                    "background_fpr": _stats(0.07),
                },
                "stress_background_fpr_max": 0.08,
                "stress_wilson95_max": 0.09,
            }
        )
        diagnostics.append(
            {
                "variant": variant,
                "class_collapse": collapse,
                "ap_2um": _stats(0.0 if collapse else 0.20),
                "ap_4um": _stats(0.30),
                "ap_10um": _stats(0.40),
                "event_missed": _stats(2.0),
                "very_long_mAP@0.5": _stats(0.10),
            }
        )
    _write(
        final_dir / "final_objective_selection.json",
        {
            "status": status,
            "selected_variant": "plain",
            "comparator_variant": "scale_event",
            "selection_reason": "frozen_test",
            "expected_seeds": [7, 11, 42, 99, 123],
            "candidates": candidates,
        },
    )
    _write(
        final_dir / "final_analysis" / "final_diagnostics_summary.json",
        {"status": "pass", "aggregates": diagnostics},
    )
    _write(
        factorial_dir / "final_objective_selection.json",
        {"status": status, "selected_variant": "plain", "paired_effects": [{"effect": "interaction"}]},
    )
    _write(
        paper_path,
        {
            "rows": [
                {"pipeline": "P2", "variant": "ablation_raw", "target_fpr": 0.10, "mAP_mean": 0.26, "event_recall_mean": 0.68, "online_ms": 15.0},
                {"pipeline": "P2", "variant": "ablation_raw_hilbert_stft", "target_fpr": 0.10, "mAP_mean": 0.265, "event_recall_mean": 0.69, "online_ms": 17.0},
                {"pipeline": "P1", "variant": "swin1d+yolo", "target_fpr": 0.10, "mAP_mean": 0.12, "event_recall_mean": 0.21, "online_ms": 9.0},
            ]
        },
    )
    _write(
        final_dir / "runs" / "plain-run.json",
        {
            "run_tag": "plain-run", "param_budget": 500000, "param_budget_scope": "backbone",
            "model_size_params": 2770649,
            "param_budget_info": {"backbone_params": 400336, "head_aux_params": 2370313},
        },
    )
    (final_dir / "plain-run_best.pth").write_bytes(b"checkpoint")
    _write(
        provenance_path,
        {"status": "pass", "source_label_rows_checked": 2888, "source_label_rows_matched": 2888},
    )
    with latency_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pipeline", "mode", "latency_scope", "run_tag", "device", "total_online_ms",
                "feature_transform_ms", "model_forward_ms", "decode_postprocess_ms",
                "peak_gpu_allocated_mb", "params",
            ],
        )
        writer.writeheader()
        for value in (14.0, 16.0):
            writer.writerow(
                {
                    "pipeline": "P2", "mode": "online", "latency_scope": "end_to_end",
                    "run_tag": "plain-run", "device": "cuda", "total_online_ms": value,
                    "feature_transform_ms": 1.0, "model_forward_ms": 8.0,
                    "decode_postprocess_ms": 5.0, "peak_gpu_allocated_mb": 60.0, "params": 450000,
                }
            )
    diagnostics[0]["variant"] = "plain"
    _write(
        final_dir / "final_analysis" / "final_diagnostics_summary.json",
        {
            "status": "pass",
            "aggregates": diagnostics,
            "rows": [
                {"variant": "plain", "run_tag": "plain-run", "seed": 7, "known_mAP@0.5": 0.25, "event_recall@0.5": 0.65},
                {"variant": "scale_event", "run_tag": "scale-event-run", "seed": 7, "known_mAP@0.5": 0.28, "event_recall@0.5": 0.66},
            ],
        },
    )

    report = build_decision(final_dir, factorial_dir, paper_path, provenance_path, latency_path)
    write_outputs(report, final_dir / "final_analysis")

    assert report["disposition"] == disposition
    assert claim_fragment in report["supported_claim"]
    assert report["channel_decision"]["decision"] == "raw_preferred_by_simplicity"
    assert report["p1_comparison"]["selected_online_ms"] == 15.0
    assert report["p1_comparison"]["latency_scope"] == "exact selected five-seed objective"
    assert report["resources"]["status"] == "complete"
    assert report["resources"]["backbone_params"] == [400336]
    assert report["resources"]["full_model_params"] == [2770649]
    assert (final_dir / "final_analysis" / "FINAL_DECISION.md").is_file()
    assert (final_dir / "final_analysis" / "final_candidate_table.csv").is_file()
    assert (final_dir / "final_analysis" / "figures" / "quality_latency.png").is_file()
    assert (final_dir / "final_analysis" / "objective_factorial_effects.csv").is_file()
    reproduction = (final_dir / "final_analysis" / "REPRODUCE_SUMMARIES.md").read_text(encoding="utf-8")
    assert "summarize_p2_finalization.py" in reproduction
    assert "train_p2_detection.py" not in reproduction
