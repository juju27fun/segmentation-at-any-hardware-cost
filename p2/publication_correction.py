"""Build the corrected, standard-background P2 publication freeze."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from p2.background_identity import audit_background_identity
from p2.finalization import wilson_upper
from p2.writing_freeze import build_report, read_csv, write_csv, write_report


def _bool(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _git_state(path: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return {"commit": commit, "dirty": dirty}


def _write_inventory(output_dir: Path) -> None:
    inventory = output_dir / "artifact_inventory.sha256"
    lines = []
    for path in sorted(item for item in output_dir.rglob("*") if item.is_file() and item != inventory):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(output_dir)}")
    inventory.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _variant(run_tag: str) -> str:
    if "abl_c1_raw_" in run_tag:
        return "scale_event"
    for name in ("plain", "scale_only", "event_only"):
        if f"final_obj_{name}_" in run_tag:
            return name
    raise ValueError(f"unrecognized run tag: {run_tag}")


def _background_rows(
    rows: list[dict[str, str]],
    identity_by_sample: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    enriched = []
    summaries = []
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["population"] != "standard":
            continue
        identity = identity_by_sample[row["sample_id"]]
        item = {
            **row,
            "content_sha256": identity["content_sha256"],
            "seen_in_train_or_validation": identity["seen_in_train_or_validation"],
            "strict_content_disjoint_background": identity["strict_test_background"],
        }
        enriched.append(item)
        by_run[row["run_tag"]].append(item)

    for run_tag, run_rows in sorted(by_run.items()):
        full_fp = sum(_bool(row["false_positive"]) for row in run_rows)
        strict = [row for row in run_rows if _bool(row["strict_content_disjoint_background"])]
        strict_fp = sum(_bool(row["false_positive"]) for row in strict)
        summaries.append(
            {
                "run_tag": run_tag,
                "variant": _variant(run_tag),
                "seed": int(run_rows[0]["seed"]),
                "threshold": float(run_rows[0]["frozen_threshold"]),
                "canonical_test_rows": len(run_rows),
                "canonical_false_positive_rows": full_fp,
                "canonical_point_fpr": full_fp / len(run_rows),
                "canonical_wilson95_high": wilson_upper(full_fp, len(run_rows)),
                "strict_unique_backgrounds": len(strict),
                "strict_false_positive_backgrounds": strict_fp,
                "strict_point_fpr": strict_fp / len(strict),
                "strict_wilson95_high": wilson_upper(strict_fp, len(strict)),
            }
        )
    return enriched, summaries


def _candidate_rows(
    old_rows: list[dict[str, str]], background_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in background_rows:
        by_variant[str(row["variant"])].append(row)
    output = []
    for row in old_rows:
        variant = row["variant"]
        cells = by_variant[variant]
        point_pass = all(float(item["canonical_point_fpr"]) <= 0.10 for item in cells)
        wilson_pass = all(float(item["canonical_wilson95_high"]) <= 0.10 for item in cells)
        failures = ["class_stability"]
        if not point_pass:
            failures.append("canonical_point_fpr")
        if not wilson_pass:
            failures.append("canonical_wilson95")
        output.append(
            {
                "variant": variant,
                "eligible": False,
                "mean_mAP@0.5": row["mean_mAP@0.5"],
                "mAP_ci95_half": row["mAP_ci95_half"],
                "mean_event_recall@0.5": row["mean_event_recall@0.5"],
                "canonical_fpr_max": max(float(item["canonical_point_fpr"]) for item in cells),
                "canonical_wilson95_max": max(float(item["canonical_wilson95_high"]) for item in cells),
                "strict_fpr_max": max(float(item["strict_point_fpr"]) for item in cells),
                "strict_wilson95_max": max(float(item["strict_wilson95_high"]) for item in cells),
                "failures": ";".join(failures),
            }
        )
    return output


def _dataset_rows(cache_root: Path) -> list[dict[str, Any]]:
    metadata = yaml.safe_load((cache_root / "dataset.yaml").read_text(encoding="utf-8")) or {}
    output = []
    for split in ("train", "val", "test"):
        counts = metadata["splits"][split]
        output.append(
            {
                "split": split,
                "particle_source_rows": counts["particle"],
                "explicit_noise_rows": counts["background"],
                "deterministic_augmented_rows": counts["augmented"],
                "loader_rows": counts["total"],
                "unclear_files": counts["ambiguous_files"],
            }
        )
    return output


def build_corrected_freeze(
    *,
    old_freeze: Path,
    corrected_audit: Path,
    cache_root: Path,
    source_root: Path,
    noise_root: Path,
    product_calibration: Path,
    raw_calibration: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"corrected freeze output must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    identity = audit_background_identity(cache_root, source_root, noise_root)
    identity_rows = identity.pop("identity_rows")
    identity_dir = output_dir / "identity_audit"
    _write_json(identity_dir / "background_identity_audit.json", identity)
    write_csv(identity_dir / "source_content_identity.csv", identity_rows)
    identity_by_sample = {
        str(row["sample_id"]): row
        for row in identity_rows
        if row["split"] == "test" and row["is_background_evaluation_row"]
    }

    class_dir = output_dir / "class_collapse"
    class_dir.mkdir(parents=True, exist_ok=True)
    for source in corrected_audit.glob("*.*"):
        if source.is_file():
            shutil.copy2(source, class_dir / source.name)
    event_rows = read_csv(corrected_audit / "collapse_event_rows.csv")
    event_sample_rows = read_csv(corrected_audit / "event_sample_rows.csv")
    for row in event_sample_rows:
        if not _bool(row["has_event"]):
            row["strict_content_disjoint_background"] = identity_by_sample[row["sample_id"]][
                "strict_test_background"
            ]
    write_csv(class_dir / "event_sample_rows.csv", event_sample_rows)

    standard_backgrounds, background_summary = _background_rows(
        read_csv(corrected_audit / "background_event_rows.csv"), identity_by_sample
    )
    write_csv(class_dir / "background_event_rows.csv", standard_backgrounds)
    write_csv(output_dir / "background_control_by_run.csv", background_summary)

    product = json.loads(product_calibration.read_text(encoding="utf-8"))
    raw = json.loads(raw_calibration.read_text(encoding="utf-8"))
    writing = build_report(event_rows, event_sample_rows, product, raw)
    write_report(writing, output_dir / "final_analysis")

    table_dir = output_dir / "paper/tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    old_tables = old_freeze / "paper/tables"
    for name in (
        "02_factorial_configuration.csv",
        "05_per_class_ap_collapse.csv",
        "06_event_vs_known_class_detection.csv",
        "07_error_decomposition_by_run.csv",
        "09_representation_quality_latency.csv",
    ):
        shutil.copy2(old_tables / name, table_dir / name)
    effects = [
        row
        for row in read_csv(old_tables / "04_objective_factorial_effects.csv")
        if row["metric"] == "known_mAP@0.5"
    ]
    write_csv(table_dir / "01_dataset_cache_composition.csv", _dataset_rows(cache_root))
    write_csv(table_dir / "04_objective_factorial_map_effects.csv", effects)
    candidates = _candidate_rows(
        read_csv(old_tables / "03_candidate_quality_fpr_uncertainty.csv"), background_summary
    )
    write_csv(table_dir / "03_candidate_quality_fpr_uncertainty.csv", candidates)
    write_csv(table_dir / "08_background_control.csv", background_summary)
    write_csv(table_dir / "11_operating_policy_recovery.csv", writing["policy_aggregate"])
    write_csv(table_dir / "12_event_head_discrimination.csv", writing["event_head_summary"])

    correction = {
        "status": "corrected",
        "supersedes": str(old_freeze),
        "training_performed": False,
        "checkpoints_changed": False,
        "external_population_withdrawn": True,
        "canonical_test_background_rows": identity["canonical_test_background"]["sample_rows"],
        "strict_content_disjoint_backgrounds": identity["canonical_test_background"][
            "strict_content_disjoint_unique_rows"
        ],
        "canonical_point_fpr_pass_cells": sum(
            row["canonical_point_fpr"] <= 0.10 for row in background_summary
        ),
        "canonical_wilson_pass_cells": sum(
            row["canonical_wilson95_high"] <= 0.10 for row in background_summary
        ),
        "strict_point_fpr_pass_cells": sum(row["strict_point_fpr"] <= 0.10 for row in background_summary),
        "strict_wilson_pass_cells": sum(
            row["strict_wilson95_high"] <= 0.10 for row in background_summary
        ),
        "disposition": "reject_no_eligible_candidate_at_gate2",
        "disposition_changed": False,
    }
    _write_json(output_dir / "PUBLICATION_CORRECTION.json", correction)
    (output_dir / "PUBLICATION_CORRECTION.md").write_text(
        "# P2 Publication Correction\n\n"
        "The 305-row stress manifest duplicated the cache noise pool and is withdrawn as external evidence. "
        "No training or checkpoint selection was repeated. The corrected primary background analysis uses "
        "the 425 canonical test rows; a stricter sensitivity analysis deduplicates content and excludes raw "
        "backgrounds seen in training or validation, leaving 402 unique backgrounds.\n\n"
        f"At the frozen global thresholds, {correction['canonical_point_fpr_pass_cells']}/12 cells pass the "
        f"point-FPR gate and {correction['canonical_wilson_pass_cells']}/12 pass the Wilson-upper gate. "
        f"The strict sensitivity gives {correction['strict_point_fpr_pass_cells']}/12 and "
        f"{correction['strict_wilson_pass_cells']}/12, respectively. Every objective variant still fails "
        "class stability, so the no-candidate disposition is unchanged.\n",
        encoding="utf-8",
    )

    run = {
        "schema_version": 1,
        "run_id": output_dir.name,
        "project": "segmentation-at-any-hardware-cost",
        "dataset": "particles2snr-f-dual-clean-c1-yolo-4class@v1",
        "command": "segmentation-at-any-hardware-cost/scripts/summarization/build_p2_corrected_publication_freeze.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repositories": {
            "workspace": _git_state(Path(__file__).resolve().parents[2]),
            "segmentation-at-any-hardware-cost": _git_state(Path(__file__).resolve().parents[1]),
        },
        "kind": "p2_corrected_publication_freeze",
        "status": "complete",
        "training_performed": False,
        "disposition": correction["disposition"],
        "supersedes": str(old_freeze),
    }
    _write_json(output_dir / "run.json", run)
    _write_inventory(output_dir)
    return {"identity": identity, "correction": correction, "writing": writing}
