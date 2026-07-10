import argparse
import json
from pathlib import Path

from scripts.summarization.summarize_p2_dcr_tuning import summarize


def _write_diag(
    path: Path,
    *,
    run_tag: str,
    map50: float,
    recall: float,
    fpr: float,
    cls_errors: int,
    very_long_map: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "run_tag": run_tag,
                "known_map": {"mAP@0.5": map50},
                "threshold_metrics": {"event_recall@0.5": recall},
                "background_fpr": fpr,
                "tide": {"counts": {"cls": cls_errors}},
                "scale_metrics": {
                    "by_duration": {
                        "bins": [{"label": "very_long", "mAP@0.5": very_long_map}]
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def _args(output_dir: Path, expected_seeds: str = "7 42") -> argparse.Namespace:
    return argparse.Namespace(
        output_dir=str(output_dir),
        expected_seeds=expected_seeds,
        max_background_fpr=0.05,
        extra_diagnostics=[],
    )


def test_dcr_summary_groups_calibrated_threshold_fragments_by_architecture(tmp_path):
    _write_diag(
        tmp_path / "diagnostics" / "diagnostics_s7_test.json",
        run_tag="tcn1d-fcos-p2-seed7-classdisambig_w005_s7_dcr_nometa_focal_ev0p65_cls0p60_m0p15_sqrt_product",
        map50=0.58,
        recall=0.70,
        fpr=0.02,
        cls_errors=140,
        very_long_map=0.07,
    )
    _write_diag(
        tmp_path / "diagnostics" / "diagnostics_s42_test.json",
        run_tag="tcn1d-fcos-p2-seed42-classdisambig_w005_s42_dcr_nometa_focal_ev0p55_cls0p60_m0p15_sqrt_product",
        map50=0.60,
        recall=0.72,
        fpr=0.04,
        cls_errors=120,
        very_long_map=0.08,
    )

    report = summarize(_args(tmp_path))
    grouped = [
        row for row in report["by_architecture"]
        if row["source"] == "dcr" and row["candidate"] == "nometa_focal"
    ]

    assert len(grouped) == 1
    assert grouped[0]["runs"] == 2
    assert grouped[0]["seeds"] == [7, 42]
    assert grouped[0]["missing_seeds"] == []
    assert grouped[0]["background_fpr_max"] == 0.04
    assert grouped[0]["promote"] is True


def test_dcr_summary_rejects_architecture_when_any_seed_exceeds_fpr(tmp_path):
    _write_diag(
        tmp_path / "diagnostics" / "diagnostics_s7_test.json",
        run_tag="tcn1d-fcos-p2-seed7-classdisambig_w005_s7_dcr_meta_focal_ev0p35_cls0p60_m0p15_sqrt_product",
        map50=0.62,
        recall=0.72,
        fpr=0.04,
        cls_errors=100,
        very_long_map=0.08,
    )
    _write_diag(
        tmp_path / "diagnostics" / "diagnostics_s42_test.json",
        run_tag="tcn1d-fcos-p2-seed42-classdisambig_w005_s42_dcr_meta_focal_ev0p65_cls0p60_m0p15_sqrt_product",
        map50=0.61,
        recall=0.71,
        fpr=0.066,
        cls_errors=110,
        very_long_map=0.07,
    )

    report = summarize(_args(tmp_path))
    grouped = [
        row for row in report["by_architecture"]
        if row["source"] == "dcr" and row["candidate"] == "meta_focal"
    ][0]

    assert grouped["background_fpr_mean"] < 0.055
    assert grouped["background_fpr_max"] == 0.066
    assert grouped["promote"] is False


def test_dcr_summary_requires_expected_seed_coverage_for_architecture_promotion(tmp_path):
    _write_diag(
        tmp_path / "diagnostics" / "diagnostics_s7_test.json",
        run_tag="tcn1d-fcos-p2-seed7-classdisambig_w005_s7_dcr_nometa_focal_ev0p65_cls0p60_m0p15_sqrt_product",
        map50=0.58,
        recall=0.70,
        fpr=0.02,
        cls_errors=140,
        very_long_map=0.07,
    )

    report = summarize(_args(tmp_path, expected_seeds="7 42"))
    grouped = [
        row for row in report["by_architecture"]
        if row["source"] == "dcr" and row["candidate"] == "nometa_focal"
    ][0]

    assert grouped["missing_seeds"] == [42]
    assert grouped["promote"] is False
