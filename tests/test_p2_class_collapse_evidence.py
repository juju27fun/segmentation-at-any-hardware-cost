from pathlib import Path

from p2.final_evidence import audit_final_bundle


def test_final_evidence_audit_fails_closed_on_missing_bundle(tmp_path: Path) -> None:
    report = audit_final_bundle(tmp_path)
    assert report["status"] == "fail"
    assert report["checks"][0]["name"] == "legacy_bundle_superseded"
    assert report["checks"][0]["detail"]["missing"]
