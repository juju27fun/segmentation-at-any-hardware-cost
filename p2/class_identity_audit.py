"""Deterministic correctness and provenance checks for the frozen P2 study."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import yaml

from p2.cache import KNOWN_NAMES
from p2.background_identity import audit_background_identity, resolve_registered_source_roots
from p2.dataset import P2MultimodalDataset, load_label_file
from p2.diagnostics import CLASS_NAMES
from p2.modeling import build_model, event_class_targets, event_targets
from p2.thresholding import _load_background_paths


EXPECTED_NAMES = ("2um", "4um", "10um")
AMBIGUOUS_ID = 3
EXPECTED_SEEDS = (7, 42, 123)
EXPECTED_VARIANTS = ("plain", "scale_only", "event_only", "scale_event")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _labels(path: Path) -> list[tuple[int, float, float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cid, center, width = line.split()
            rows.append((int(float(cid)), float(center), float(width)))
    return rows


def _semantic_equal(left: list[tuple[int, float, float]], right: list[tuple[int, float, float]]) -> bool:
    return len(left) == len(right) and all(
        a[0] == b[0] and abs(a[1] - b[1]) <= 1e-6 and abs(a[2] - b[2]) <= 1e-6
        for a, b in zip(left, right)
    )


def _manifest_rows(cache_root: Path) -> list[dict[str, str]]:
    with (cache_root / "manifest.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _count_source(source_root: Path) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    counts: dict[str, dict[str, int]] = {}
    events = []
    for split in ("train", "val", "test"):
        counter: Counter[str] = Counter()
        files = sorted((source_root / split / "labels").glob("*.txt"))
        for path in files:
            for row_index, (cid, center, width) in enumerate(_labels(path)):
                name = EXPECTED_NAMES[cid] if 0 <= cid < 3 else "unclear" if cid == 3 else f"invalid:{cid}"
                counter[name] += 1
                events.append(
                    {
                        "split": split,
                        "sample_id": path.stem,
                        "row_index": row_index,
                        "source_class_id": cid,
                        "source_class_name": name,
                        "center": center,
                        "width": width,
                    }
                )
        counts[split] = {name: int(counter[name]) for name in (*EXPECTED_NAMES, "unclear")}
        counts[split]["files"] = len(files)
        counts[split]["events"] = sum(counter.values())
    return counts, events


def audit_data_identity(source_root: Path, cache_root: Path, trace_per_class: int = 10) -> dict[str, Any]:
    errors: list[str] = []
    source_meta = _yaml(source_root / "dataset.yaml")
    cache_meta = _yaml(cache_root / "dataset.yaml")
    source_names = tuple(source_meta.get("names") or ())
    cache_names = tuple(cache_meta.get("known_names") or ())
    ambiguous = cache_meta.get("ambiguous_class") or {}
    if source_names != (*EXPECTED_NAMES, "unclear"):
        errors.append(f"source class order is {source_names!r}")
    if cache_names != EXPECTED_NAMES:
        errors.append(f"cache known class order is {cache_names!r}")
    if ambiguous.get("source_id") != 3 or ambiguous.get("policy") != "localize_but_mask_class_loss":
        errors.append(f"cache ambiguous policy is {ambiguous!r}")
    if tuple(KNOWN_NAMES) != EXPECTED_NAMES or tuple(CLASS_NAMES) != EXPECTED_NAMES:
        errors.append("code constants disagree with expected class order")

    source_counts, source_events = _count_source(source_root)
    manifest = _manifest_rows(cache_root)
    manifest_counts: dict[str, Counter[str]] = {split: Counter() for split in ("train", "val", "test")}
    unaugmented = {}
    semantic_checked = 0
    semantic_matched = 0
    loaded_counts: dict[str, Counter[str]] = {split: Counter() for split in ("train", "val", "test")}
    for row in manifest:
        split = row["split"]
        manifest_counts[split][row["source_kind"]] += 1
        if row["source_kind"] != "particle":
            continue
        unaugmented[(split, row["id"])] = row
        source_label = source_root / split / "labels" / f"{row['id']}.txt"
        cache_label = cache_root / row["label_path"]
        semantic_checked += 1
        if source_label.is_file() and cache_label.is_file() and _semantic_equal(_labels(source_label), _labels(cache_label)):
            semantic_matched += 1
        target = load_label_file(cache_label)
        for item in target:
            cid = int(item[0].item())
            name = EXPECTED_NAMES[cid] if 0 <= cid < 3 else "unclear"
            loaded_counts[split][name] += 1
            if cid == -1 and (float(item[3].item()) != 0.0):
                errors.append(f"ambiguous target has nonzero class weight: {cache_label}")
    if semantic_checked != 2888 or semantic_matched != semantic_checked:
        errors.append(f"semantic label identity is {semantic_matched}/{semantic_checked}, expected 2888/2888")

    traces = []
    for cid, name in enumerate((*EXPECTED_NAMES, "unclear")):
        selected = [event for event in source_events if event["source_class_id"] == cid][:trace_per_class]
        if len(selected) < trace_per_class:
            errors.append(f"only {len(selected)} trace events available for {name}")
        for event in selected:
            cache_row = unaugmented.get((event["split"], event["sample_id"]))
            cache_labels = _labels(cache_root / cache_row["label_path"]) if cache_row else []
            target = load_label_file(cache_root / cache_row["label_path"]) if cache_row else torch.empty((0, 4))
            expected_loaded_id = -1 if cid == AMBIGUOUS_ID else cid
            matching = [item for item in target if abs(float(item[1]) - event["center"]) <= 1e-6 and abs(float(item[2]) - event["width"]) <= 1e-6]
            loaded_ok = bool(matching) and int(matching[0][0].item()) == expected_loaded_id
            event_present = bool(event_targets([target], torch.device("cpu"))[0].item())
            class_target, class_valid = event_class_targets([target], torch.device("cpu"), 3)
            trace = {
                **event,
                "cache_manifest_row_found": cache_row is not None,
                "cache_semantic_row_found": any(
                    row[0] == cid and abs(row[1] - event["center"]) <= 1e-6 and abs(row[2] - event["width"]) <= 1e-6
                    for row in cache_labels
                ),
                "loaded_class_id": int(matching[0][0].item()) if matching else None,
                "loaded_class_weight": float(matching[0][3].item()) if matching else None,
                "event_target": int(event_present),
                "known_class_target_valid": bool(class_valid[0].item()),
                "known_class_target": class_target[0].tolist(),
                "status": "pass" if cache_row is not None and loaded_ok and event_present else "fail",
            }
            if trace["status"] != "pass":
                errors.append(f"trace failed: {event['split']}/{event['sample_id']} row {event['row_index']}")
            traces.append(trace)

    mapping_table = [
        {"layer": "registered_source", "known_names": list(source_names[:3]), "unclear": "id=3", "status": "pass" if source_names == (*EXPECTED_NAMES, "unclear") else "fail"},
        {"layer": "feature_cache", "known_names": list(cache_names), "unclear": f"id={ambiguous.get('source_id')}; {ambiguous.get('policy')}", "status": "pass" if cache_names == EXPECTED_NAMES and ambiguous.get("source_id") == 3 else "fail"},
        {"layer": "dataset_loader", "known_names": list(EXPECTED_NAMES), "unclear": "id=-1; class_weight=0; interval retained", "status": "pass" if not any("ambiguous target" in item for item in errors) else "fail"},
        {"layer": "detector_output", "known_names": list(EXPECTED_NAMES), "unclear": "no known-class logit", "status": "pass"},
        {"layer": "AP_evaluator", "known_names": list(EXPECTED_NAMES), "unclear": "excluded by id=-1", "status": "pass"},
        {"layer": "confusion_report", "known_names": list(CLASS_NAMES), "unclear": "event-only target", "status": "pass" if tuple(CLASS_NAMES) == EXPECTED_NAMES else "fail"},
    ]
    return {
        "status": "pass" if not errors else "fail",
        "source_root": str(source_root),
        "cache_root": str(cache_root),
        "mapping_table": mapping_table,
        "source_counts": source_counts,
        "cache_manifest_counts": {split: dict(counts) for split, counts in manifest_counts.items()},
        "loaded_tensor_counts": {split: {name: int(counts[name]) for name in (*EXPECTED_NAMES, "unclear")} for split, counts in loaded_counts.items()},
        "semantic_label_rows_checked": semantic_checked,
        "semantic_label_rows_matched": semantic_matched,
        "traces": traces,
        "errors": errors,
    }


def _variant(run_tag: str) -> str | None:
    if "abl_c1_raw_" in run_tag:
        return "scale_event"
    for name in ("scale_only", "event_only", "plain"):
        if f"final_obj_{name}_" in run_tag:
            return name
    return None


def _model_args(run: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        backbone=run.get("backbone", "tcn1d"),
        final_stride=int(run.get("final_stride", 32)),
        param_budget=run.get("param_budget"),
        param_budget_tolerance=float(run.get("param_budget_tolerance", 0.25)),
        event_aux_enabled=bool(run.get("event_aux_enabled", False)),
        event_aux_weight=float(run.get("event_aux_weight", 0.0)),
        event_class_aux_enabled=bool(run.get("event_class_aux_enabled", False)),
        event_class_aux_weight=float(run.get("event_class_aux_weight", 0.0)),
        event_ordinal_aux_enabled=bool(run.get("event_ordinal_aux_enabled", False)),
        event_ordinal_aux_weight=float(run.get("event_ordinal_aux_weight", 0.0)),
    )


def audit_runs(
    factorial_root: Path,
    canonical_cache: Path,
    external_manifest: Path,
    stress_calibration: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    run_rows = []
    observed = set()
    for run_path in sorted((factorial_root / "runs").glob("*.json")):
        run = json.loads(run_path.read_text(encoding="utf-8"))
        tag = str(run["run_tag"])
        variant = _variant(tag)
        seed = int(run["seed"])
        observed.add((variant, seed))
        dataset_ok = Path(str(run["dataset"])).name == canonical_cache.name
        checkpoint = factorial_root / f"{tag}_best.pth"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model, _ = build_model(_model_args(run), int(run["in_channels"]), 3, torch.device("cpu"))
        incompatible = model.load_state_dict(state, strict=True)
        class_axis = [list(value.shape) for key, value in state.items() if key.endswith("head.cls_logits.weight")]
        class_axis_ok = class_axis == [[3, 256, 3]]
        status = "pass" if dataset_ok and not incompatible.missing_keys and not incompatible.unexpected_keys and class_axis_ok else "fail"
        if status != "pass":
            errors.append(f"run/checkpoint contract failed: {tag}")
        run_rows.append(
            {
                "run_tag": tag,
                "variant": variant,
                "seed": seed,
                "dataset": run["dataset"],
                "canonical_cache_basename_match": dataset_ok,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256_file(checkpoint),
                "state_tensor_count": len(state),
                "class_axis_shapes": class_axis,
                "strict_load": True,
                "status": status,
            }
        )
    expected = {(variant, seed) for variant in EXPECTED_VARIANTS for seed in EXPECTED_SEEDS}
    if observed != expected:
        errors.append(f"run matrix mismatch: missing={sorted(expected-observed)} extra={sorted(observed-expected)}")

    standard = json.loads((factorial_root / "calibrated_thresholds_final_standard.json").read_text(encoding="utf-8"))
    stress_path = stress_calibration or factorial_root / "calibrated_thresholds_final_stress.json"
    stress = json.loads(stress_path.read_text(encoding="utf-8"))
    key = lambda row: (str(row["run_tag"]), float(row["max_background_fpr"]))
    standard_by_key = {key(row): row for row in standard}
    stress_by_key = {key(row): row for row in stress}
    threshold_rows = []
    for item in sorted(standard_by_key):
        left, right = standard_by_key[item], stress_by_key.get(item)
        same = right is not None and abs(float(left["chosen_threshold"]) - float(right["chosen_threshold"])) <= 1e-12
        threshold_rows.append({"run_tag": item[0], "target_fpr": item[1], "standard_threshold": left["chosen_threshold"], "stress_threshold": right["chosen_threshold"] if right else None, "status": "pass" if same else "fail"})
        if not same:
            errors.append(f"standard/stress threshold mismatch: {item}")

    external_rows = list(csv.DictReader(external_manifest.open("r", encoding="utf-8", newline="")))
    external_policy_ok = bool(external_rows) and all(row.get("split") == "test" and row.get("source_kind") == "background" for row in external_rows)
    if not external_policy_ok:
        errors.append("external manifest is not test-only background data")
    resolved_external = _load_background_paths(external_manifest, "test", factorial_root.parents[2])
    if len(resolved_external) != len(external_rows):
        errors.append(f"resolved external backgrounds {len(resolved_external)}/{len(external_rows)}")
    source_root, noise_root = resolve_registered_source_roots(
        canonical_cache, factorial_root.parents[2]
    )
    background_identity = audit_background_identity(
        canonical_cache,
        source_root,
        noise_root,
        resolved_external,
    )
    if not background_identity["external"]["disjoint"]:
        errors.append(
            "external background content overlaps the cache: "
            f"{background_identity['external']['content_overlap_rows']}/"
            f"{background_identity['external']['rows']} rows"
        )
    # A declared stress report must include all external rows, never merely record the manifest path.
    inclusion_rows = []
    for item in sorted(standard_by_key):
        left, right = standard_by_key[item], stress_by_key.get(item)
        standard_n = int(left["test_at_threshold"]["background_samples"])
        stress_n = int(right["test_at_threshold"]["background_samples"]) if right else -1
        included = stress_n == standard_n + len(external_rows)
        inclusion_rows.append({"run_tag": item[0], "target_fpr": item[1], "standard_background_samples": standard_n, "stress_background_samples": stress_n, "expected_stress_background_samples": standard_n + len(external_rows), "status": "pass" if included else "fail"})
        if not included:
            errors.append(f"external backgrounds not included in stress report: {item}, {stress_n}!={standard_n}+{len(external_rows)}")
    return {
        "status": "pass" if not errors else "fail",
        "run_matrix": run_rows,
        "threshold_identity": threshold_rows,
        "external_background_policy": {"rows": len(external_rows), "resolved": len(resolved_external), "test_only": external_policy_ok},
        "background_content_identity": background_identity,
        "stress_calibration": str(stress_path),
        "external_background_inclusion": inclusion_rows,
        "errors": errors,
    }


def render_markdown(report: dict[str, Any]) -> str:
    data = report["data_identity"]
    runs = report["run_audit"]
    lines = [
        "# P2 Class Identity Audit",
        "",
        f"Status: **{report['status']}**",
        "",
        "## Gate A Decision",
        "",
        report["gate_a_decision"],
        "",
        "## Class Contract",
        "",
        "| Layer | Known class order | Unclear policy | Status |",
        "|---|---|---|---|",
    ]
    for row in data["mapping_table"]:
        lines.append(f"| {row['layer']} | {', '.join(row['known_names'])} | {row['unclear']} | {row['status']} |")
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- Semantic cache/source matches: {data['semantic_label_rows_matched']}/{data['semantic_label_rows_checked']}.",
            f"- Deterministic traces: {len(data['traces'])}; failures: {sum(row['status'] != 'pass' for row in data['traces'])}.",
            f"- Run/checkpoint strict loads: {sum(row['status'] == 'pass' for row in runs['run_matrix'])}/{len(runs['run_matrix'])}.",
            f"- External test-only rows resolved: {runs['external_background_policy']['resolved']}/{runs['external_background_policy']['rows']}.",
            f"- External rows content-disjoint from cache: {runs['background_content_identity']['external']['disjoint']}.",
            "",
            "## Errors",
            "",
        ]
    )
    errors = data["errors"] + runs["errors"]
    lines.extend([f"- {item}" for item in errors] or ["- None."])
    return "\n".join(lines) + "\n"
