import csv
from pathlib import Path

from scripts.audit.audit_p2_detector_hardbg_readiness import (
    REQUIRED_FILES,
    audit,
    _max_fp_for_upper_bound,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_detector_hardbg_readiness_passes_with_required_contract(tmp_path):
    for rel in REQUIRED_FILES:
        _touch(tmp_path / rel)
    hard_source = Path("P0/data/hard")
    background_source = Path("P0/data/noise")
    stress_manifest = Path("outputs/stress.csv")
    (tmp_path / hard_source).mkdir(parents=True)
    (tmp_path / background_source).mkdir(parents=True)
    (tmp_path / stress_manifest).parent.mkdir(parents=True)
    with (tmp_path / stress_manifest).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id"])
        writer.writeheader()
        for idx in range(305):
            writer.writerow({"sample_id": f"bg{idx}"})

    report = audit(
        tmp_path,
        output_dir=Path("artifacts/segmentation-at-any-hardware-cost/out"),
        stress_manifest=stress_manifest,
        hard_source=hard_source,
        background_source=background_source,
        target_fpr=0.05,
        seeds=[7, 42, 99],
    )

    assert report["status"] == "pass"
    assert report["stress_manifest"]["rows"] == 305
    assert report["stress_manifest"]["max_false_positive_samples_for_wilson95_pass"] is not None
    assert report["missing_required"] == []
    assert report["candidates"] == [
        "bgw2_product",
        "bgw5_product",
        "bgw8_product",
        "bgw5_eventtrain",
    ]


def test_detector_hardbg_readiness_wilson_budget_is_stricter_than_point_fpr():
    max_fp = _max_fp_for_upper_bound(305, 0.05)

    assert max_fp is not None
    assert max_fp / 305 < 0.05
