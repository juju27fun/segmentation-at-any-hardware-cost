from copy import deepcopy

from scripts.data.validate_p2_source_preflight import validate_source_preflight


def _report() -> dict:
    splits = {}
    for split, count in (("train", 10), ("val", 4), ("test", 5)):
        splits[split] = {
            "counts_match": True,
            "counts_measured": {
                "signals": count,
                "labels": count,
                "total": count,
                "event_rows": 3,
                "invalid_label_rows": 0,
                "wide_labels": 0,
                "missing_label_files": 0,
                "orphan_label_files": 0,
                "label_quality_by_class": {
                    "2um": {"total": 1},
                    "4um": {"total": 1},
                    "10um": {"total": 1},
                    "unknown": {"total": 0},
                },
            },
        }
    return {
        "status": "warn",
        "dataset": "P0/data/hard-c1",
        "dataset_kind": "single_segment",
        "issues": [
            {
                "severity": "warn",
                "code": "dataset.missing_class_audit",
                "message": "audit_results lacks 2um",
            }
        ],
        "reports": {"dataset": {"splits": splits}},
    }


def test_source_preflight_allows_only_declared_metadata_gap() -> None:
    result = validate_source_preflight(_report())

    assert result["status"] == "pass"
    assert result["observed_issue_codes"] == ["dataset.missing_class_audit"]
    assert result["failures"] == []


def test_source_preflight_rejects_unexpected_warning() -> None:
    report = _report()
    report["issues"].append(
        {"severity": "warn", "code": "dataset.stale_split_count", "message": "stale"}
    )

    result = validate_source_preflight(report)

    assert result["status"] == "fail"
    assert result["unexpected_issue_codes"] == ["dataset.stale_split_count"]


def test_source_preflight_rejects_structural_label_failure() -> None:
    report = deepcopy(_report())
    report["reports"]["dataset"]["splits"]["test"]["counts_measured"][
        "invalid_label_rows"
    ] = 1

    result = validate_source_preflight(report)

    assert result["status"] == "fail"
    assert "test: invalid_label_rows must be zero" in result["failures"]
