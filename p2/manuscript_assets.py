"""Generate publication-facing P2 figures and deterministic study schemas."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


VARIANT_ORDER = ("plain", "scale_only", "event_only", "scale_event")
VARIANT_LABELS = {
    "plain": "Plain",
    "scale_only": "Scale ordinal",
    "event_only": "Event presence",
    "scale_event": "Scale + event",
}
VARIANT_COLORS = {
    "plain": "#264653",
    "scale_only": "#2A9D8F",
    "event_only": "#C58A00",
    "scale_event": "#D55E00",
}
VARIANT_MARKERS = {
    "plain": "o",
    "scale_only": "s",
    "event_only": "^",
    "scale_event": "D",
}
SEED_MARKERS = {7: "o", 42: "s", 123: "^"}
CLASS_ORDER = ("2um", "4um", "10um")
CLASS_LABELS = {"2um": "2 um", "4um": "4 um", "10um": "10 um"}


CAPTIONS = {
    "figure_01_representation_tradeoff": (
        "Confirmed input-representation quality and online latency. Points show three-seed mean "
        "known-class mAP@0.5; vertical bars show one standard deviation across seeds (n=3). "
        "Both arms used scale-ordinal loss 0.1, event loss 0.5, and product scoring. Latency is "
        "the median of 150 batch-one online measurements on an NVIDIA A30, after warm-up and "
        "CUDA synchronization. Raw+Hilbert+STFT changed mean mAP by +0.0038 and median latency "
        "by +2.0 ms per signal."
    ),
    "figure_02_objective_factorial": (
        "Final objective-factorial quality and paired effects. (A) Seed-level known-class "
        "mAP@0.5 with three-seed means and 95% t-intervals. (B) Paired factorial contrasts with "
        "95% t-intervals. Every displayed known-class mAP interval includes zero; every variant "
        "fails the class-stability gate. Intervals are descriptive because n=3 and the test split "
        "was reused across the internally staged study."
    ),
    "figure_03_class_stability": (
        "Per-class AP@0.5 across objective variants and seeds. Each marker is one frozen checkpoint; "
        "horizontal bars show three-seed means. The 2 um class collapses in every variant, whereas "
        "the majority 4 um class remains substantially stronger. Pooled supports across twelve "
        "checkpoints are 720, 3,348, and 528 ground-truth/checkpoint rows for 2, 4, and 10 um."
    ),
    "figure_04_background_control": (
        "Background false-positive control at each validation-selected global threshold. Filled "
        "markers and solid intervals use all 425 canonical test rows; hollow markers and dotted "
        "intervals are a sensitivity analysis over 402 content-unique backgrounds absent from "
        "training and validation. Lines terminate at Wilson 95% upper bounds. Eleven of twelve "
        "cells pass point FPR in both analyses; four of twelve canonical and three of twelve strict "
        "intervals pass the 0.10 upper-bound gate."
    ),
    "figure_05_root_cause": (
        "Post-hoc frozen-checkpoint root-cause analysis. (A) Independent correct-class candidate coverage at "
        "score 0.01 and at each checkpoint's frozen operating threshold; denominators are pooled "
        "ground-truth/checkpoint rows. (B) Failure composition within each physical class, excluding "
        "correct matches. Below-threshold correct-class candidates dominate, but validation-selected "
        "recovery policies rescue no checkpoint."
    ),
    "figure_s01_event_head_auroc": (
        "Sample-level event-head discrimination in the six event-objective checkpoints. Filled "
        "markers use all 208 event-containing test samples, including seven unclear-only samples, "
        "against 425 canonical background rows; hollow markers use the same positives against 402 "
        "content-disjoint unique backgrounds. These internal, repeatedly used test-set estimates "
        "are diagnostic and are not localization-aware physical-class detection."
    ),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _int(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def configure_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "svg.hashsalt": "p2-manuscript-assets",
        }
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("png", "svg", "pdf"):
        path = output_dir / f"{stem}.{suffix}"
        metadata: dict[str, Any] = {"Creator": "P2 manuscript asset generator"}
        if suffix == "pdf":
            metadata.update({"CreationDate": None, "ModDate": None})
        elif suffix == "svg":
            metadata["Date"] = None
        fig.savefig(path, bbox_inches="tight", metadata=metadata, facecolor="white", transparent=False)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")


def plot_representation_tradeoff(rows: list[dict[str, str]], output_dir: Path) -> list[str]:
    labels = {
        "ablation_raw": "Raw",
        "ablation_raw_hilbert_stft": "Raw + Hilbert + STFT",
    }
    markers = {"ablation_raw": "o", "ablation_raw_hilbert_stft": "s"}
    colors = {"ablation_raw": "#264653", "ablation_raw_hilbert_stft": "#D55E00"}
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    for row in sorted(rows, key=lambda item: _float(item, "online_ms")):
        variant = row["variant"]
        x = _float(row, "online_ms")
        y = _float(row, "mAP_mean")
        yerr = _float(row, "mAP_std")
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=markers[variant],
            markersize=7,
            capsize=4,
            color=colors[variant],
            markerfacecolor="white" if variant == "ablation_raw_hilbert_stft" else colors[variant],
            markeredgewidth=1.5,
            label=labels[variant],
        )
        ax.annotate(labels[variant], (x, y), xytext=(7, 6 if variant == "ablation_raw" else -13), textcoords="offset points")
    ax.set_xlim(14.0, 17.8)
    ax.set_ylim(0.0, 0.35)
    ax.set_xlabel("Online latency per signal (ms)")
    ax.set_ylabel("Known-class mAP@0.5")
    ax.text(0.01, 0.98, "Three seeds; target FPR = 0.10", transform=ax.transAxes, va="top", color="#444444")
    fig.tight_layout()
    return save_figure(fig, output_dir, "figure_01_representation_tradeoff")


def _run_level_map(class_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for row in class_rows:
        grouped[(row["variant"], _int(row, "seed"), row["run_tag"])].append(_float(row, "ap_at_050"))
    return [
        {"variant": variant, "seed": seed, "run_tag": run_tag, "mAP": float(np.mean(values))}
        for (variant, seed, run_tag), values in grouped.items()
    ]


def plot_objective_factorial(
    candidate_rows: list[dict[str, str]],
    effect_rows: list[dict[str, str]],
    class_rows: list[dict[str, str]],
    output_dir: Path,
) -> list[str]:
    run_rows = _run_level_map(class_rows)
    candidates = {row["variant"]: row for row in candidate_rows}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw={"width_ratios": [1.05, 1.35]})

    ax = axes[0]
    for index, variant in enumerate(VARIANT_ORDER):
        values = [row for row in run_rows if row["variant"] == variant]
        for offset, row in zip((-0.09, 0.0, 0.09), sorted(values, key=lambda item: item["seed"])):
            ax.scatter(
                index + offset,
                row["mAP"],
                marker=SEED_MARKERS[row["seed"]],
                s=34,
                facecolor=VARIANT_COLORS[variant],
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
        summary = candidates[variant]
        mean = _float(summary, "mean_mAP@0.5")
        half = _float(summary, "mAP_ci95_half")
        ax.errorbar(index, mean, yerr=half, fmt="_", markersize=16, capsize=4, color="black", linewidth=1.2, zorder=4)
    ax.set_xticks(range(4), [VARIANT_LABELS[v] for v in VARIANT_ORDER], rotation=20, ha="right")
    ax.set_ylabel("Known-class mAP@0.5")
    ax.set_ylim(0.0, 0.62)
    seed_handles = [
        plt.Line2D([0], [0], marker=SEED_MARKERS[s], color="black", linestyle="none", markersize=5, label=f"Seed {s}")
        for s in (7, 42, 123)
    ]
    ax.legend(handles=seed_handles, frameon=False, loc="upper left", ncol=3, handletextpad=0.3, columnspacing=0.7)
    _panel_label(ax, "A")

    ax = axes[1]
    effect_labels = {
        "scale_without_event": "Scale effect\n(event absent)",
        "event_without_scale": "Event effect\n(scale absent)",
        "scale_with_event": "Scale effect\n(event present)",
        "event_with_scale": "Event effect\n(scale present)",
        "interaction": "Interaction",
    }
    selected = [row for row in effect_rows if row["metric"] == "known_mAP@0.5"]
    for index, row in enumerate(selected):
        ax.errorbar(
            index,
            _float(row, "mean"),
            yerr=_float(row, "ci95_half"),
            fmt="o",
            markersize=5,
            capsize=4,
            color="#264653",
        )
    ax.axhline(0, color="#666666", linewidth=1, linestyle="--")
    ax.set_xticks(range(len(selected)), [effect_labels[row["effect"]] for row in selected], rotation=20, ha="right")
    ax.set_ylabel("Paired change in mAP@0.5")
    ax.set_ylim(-0.28, 0.25)
    _panel_label(ax, "B")
    fig.tight_layout(w_pad=2.2)
    return save_figure(fig, output_dir, "figure_02_objective_factorial")


def plot_class_stability(class_rows: list[dict[str, str]], output_dir: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    group_width = 0.72
    variant_offsets = np.linspace(-group_width / 2, group_width / 2, len(VARIANT_ORDER))
    seed_offsets = (-0.035, 0.0, 0.035)
    for class_index, class_name in enumerate(CLASS_ORDER):
        for variant_index, variant in enumerate(VARIANT_ORDER):
            rows = sorted(
                [row for row in class_rows if row["class_name"] == class_name and row["variant"] == variant],
                key=lambda row: _int(row, "seed"),
            )
            center = class_index + variant_offsets[variant_index]
            for offset, row in zip(seed_offsets, rows):
                ax.scatter(
                    center + offset,
                    _float(row, "ap_at_050"),
                    marker=SEED_MARKERS[_int(row, "seed")],
                    s=31,
                    facecolor=VARIANT_COLORS[variant],
                    edgecolor="black",
                    linewidth=0.45,
                    zorder=3,
                )
            mean = float(np.mean([_float(row, "ap_at_050") for row in rows]))
            ax.hlines(mean, center - 0.07, center + 0.07, color="black", linewidth=1.4, zorder=4)
    variant_handles = [
        plt.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=VARIANT_COLORS[v],
            markeredgecolor="black", markersize=6, label=VARIANT_LABELS[v]
        )
        for v in VARIANT_ORDER
    ]
    seed_handles = [
        plt.Line2D([0], [0], marker=SEED_MARKERS[s], color="black", linestyle="none", markersize=5, label=f"Seed {s}")
        for s in (7, 42, 123)
    ]
    ax.set_xticks(range(3), [CLASS_LABELS[name] for name in CLASS_ORDER])
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(-0.025, 0.86)
    first_legend = ax.legend(handles=variant_handles, frameon=False, ncol=2, loc="upper left", title="Objective variant")
    ax.add_artist(first_legend)
    ax.legend(handles=seed_handles, frameon=False, ncol=3, loc="upper right", title="Marker shape")
    fig.tight_layout()
    return save_figure(fig, output_dir, "figure_03_class_stability")


def plot_background_control(rows: list[dict[str, str]], output_dir: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    seed_offsets = {7: -0.16, 42: 0.0, 123: 0.16}
    for variant_index, variant in enumerate(VARIANT_ORDER):
        selected = sorted([row for row in rows if row["variant"] == variant], key=lambda row: _int(row, "seed"))
        for row in selected:
            seed = _int(row, "seed")
            x = variant_index + seed_offsets[seed]
            point = _float(row, "canonical_point_fpr")
            upper = _float(row, "canonical_wilson95_high")
            ax.vlines(x, point, upper, color=VARIANT_COLORS[variant], linewidth=1.8)
            ax.scatter(
                x,
                point,
                marker=SEED_MARKERS[seed],
                s=38,
                facecolor=VARIANT_COLORS[variant],
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
            ax.scatter(x, upper, marker="_", s=60, color=VARIANT_COLORS[variant], zorder=3)
            strict_point = _float(row, "strict_point_fpr")
            strict_upper = _float(row, "strict_wilson95_high")
            strict_x = x + 0.045
            ax.vlines(strict_x, strict_point, strict_upper, color="#555555", linewidth=1.2, linestyle=":")
            ax.scatter(
                strict_x,
                strict_point,
                marker=SEED_MARKERS[seed],
                s=34,
                facecolor="white",
                edgecolor="#333333",
                linewidth=0.8,
                zorder=4,
            )
            ax.scatter(strict_x, strict_upper, marker="_", s=55, color="#333333", zorder=4)
    ax.axhline(0.10, color="#B22222", linewidth=1.2, linestyle="--", label="Prespecified gate (0.10)")
    seed_handles = [
        plt.Line2D([0], [0], marker=SEED_MARKERS[s], color="black", linestyle="none", markersize=5, label=f"Seed {s}")
        for s in (7, 42, 123)
    ]
    ax.set_xticks(range(4), [VARIANT_LABELS[v] for v in VARIANT_ORDER])
    ax.set_ylabel("Background false-positive rate")
    population_handles = [
        plt.Line2D([0], [0], marker="o", color="#264653", markerfacecolor="#264653", linestyle="-", label="Canonical rows (n=425)"),
        plt.Line2D([0], [0], marker="o", color="#555555", markerfacecolor="white", linestyle=":", label="Content-disjoint (n=402)"),
        plt.Line2D([0], [0], color="#B22222", linestyle="--", label="Gate 0.10"),
    ]
    ax.set_ylim(0.0, 0.155)
    ax.legend(handles=seed_handles + population_handles, frameon=False, ncol=3, loc="upper center")
    fig.tight_layout()
    return save_figure(fig, output_dir, "figure_04_background_control")


def _failure_group(category: str) -> str:
    if category == "below_threshold_correct_candidate":
        return "Correct candidate\nbelow threshold"
    if category in {"matched_wrong_class_iou050", "below_threshold_wrong_class_candidate"}:
        return "Wrong-class\ncandidate"
    if category in {"localized_iou010_to_050", "no_overlap_prediction"}:
        return "Localization\nfailure"
    if category == "no_prediction":
        return "No prediction"
    return "Other"


def plot_root_cause(
    coverage_rows: list[dict[str, str]],
    event_rows: list[dict[str, str]],
    output_dir: Path,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    selected = [next(row for row in coverage_rows if row["class_name"] == name) for name in CLASS_ORDER]
    x = np.arange(3)
    width = 0.34
    low = [_float(row, "correct_class_candidate_coverage_at_001") for row in selected]
    frozen = [_float(row, "correct_class_candidate_coverage_frozen") for row in selected]
    ax.bar(x - width / 2, low, width, label="Score >= 0.01", color="#457B9D", edgecolor="black", linewidth=0.5)
    ax.bar(x + width / 2, frozen, width, label="Frozen threshold", color="white", edgecolor="#D55E00", hatch="///", linewidth=1.2)
    for index, row in enumerate(selected):
        ax.text(index, 1.06, f"n={_int(row, 'n_gt')}", ha="center", va="bottom", fontsize=7)
        ax.text(index - width / 2, low[index] - 0.045, f"{low[index]:.2f}", ha="center", va="top", fontsize=7, color="white", fontweight="bold")
        ax.text(index + width / 2, max(frozen[index], 0.0) + 0.025, f"{frozen[index]:.2f}", ha="center", va="bottom", fontsize=7, color="#A84500")
    ax.set_xticks(x, [CLASS_LABELS[name] for name in CLASS_ORDER])
    ax.set_ylabel("Independent correct-class candidate coverage")
    ax.set_ylim(0.0, 1.13)
    ax.legend(frameon=False, loc="lower center")
    _panel_label(ax, "A")

    ax = axes[1]
    group_order = (
        "Correct candidate\nbelow threshold",
        "Wrong-class\ncandidate",
        "Localization\nfailure",
        "No prediction",
        "Other",
    )
    group_colors = {
        "Correct candidate\nbelow threshold": "#457B9D",
        "Wrong-class\ncandidate": "#D55E00",
        "Localization\nfailure": "#E9C46A",
        "No prediction": "#777777",
        "Other": "#C7C7C7",
    }
    group_hatches = {
        "Correct candidate\nbelow threshold": "",
        "Wrong-class\ncandidate": "///",
        "Localization\nfailure": "\\\\",
        "No prediction": "xx",
        "Other": "..",
    }
    left = np.zeros(3)
    for group in group_order:
        shares = []
        for class_name in CLASS_ORDER:
            failures = [row for row in event_rows if row["class_name"] == class_name and row["error_category"] != "matched_correct_class_iou050"]
            counts = Counter(_failure_group(row["error_category"]) for row in failures)
            shares.append(counts[group] / len(failures) if failures else 0.0)
        ax.barh(
            range(3),
            shares,
            left=left,
            label=group.replace("\n", " "),
            color=group_colors[group],
            hatch=group_hatches[group],
            edgecolor="#333333",
            linewidth=0.4,
        )
        left += np.asarray(shares)
    ax.set_yticks(range(3), [CLASS_LABELS[name] for name in CLASS_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Share of failed ground-truth/checkpoint rows")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.34))
    _panel_label(ax, "B")
    fig.tight_layout(w_pad=2.5)
    return save_figure(fig, output_dir, "figure_05_root_cause")


def plot_event_head_auroc(rows: list[dict[str, str]], output_dir: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    variants = ("event_only", "scale_event")
    seed_offsets = {7: -0.10, 42: 0.0, 123: 0.10}
    for index, variant in enumerate(variants):
        selected = sorted([row for row in rows if row["variant"] == variant], key=lambda row: _int(row, "seed"))
        for row in selected:
            seed = _int(row, "seed")
            ax.scatter(
                _float(row, "event_head_sample_auroc"),
                index + seed_offsets[seed],
                marker=SEED_MARKERS[seed],
                s=46,
                facecolor=VARIANT_COLORS[variant],
                edgecolor="black",
                linewidth=0.5,
            )
            ax.scatter(
                _float(row, "strict_event_head_sample_auroc"),
                index + seed_offsets[seed] + 0.035,
                marker=SEED_MARKERS[seed],
                s=38,
                facecolor="white",
                edgecolor="black",
                linewidth=0.7,
            )
        mean = float(np.mean([_float(row, "event_head_sample_auroc") for row in selected]))
        ax.vlines(mean, index - 0.19, index + 0.19, color="black", linewidth=1.5)
    ax.set_yticks(range(2), [VARIANT_LABELS[v] for v in variants])
    ax.set_xlabel("Sample-level event-head AUROC")
    ax.axvline(0.5, color="#777777", linestyle="--", linewidth=1)
    ax.set_xlim(0.48, 1.0)
    ax.set_ylim(-0.42, 1.42)
    seed_handles = [
        plt.Line2D([0], [0], marker=SEED_MARKERS[s], color="black", linestyle="none", markersize=5, label=f"Seed {s}")
        for s in (7, 42, 123)
    ]
    population_handles = [
        plt.Line2D([0], [0], marker="o", color="black", markerfacecolor="#777777", linestyle="none", label="Canonical n=425"),
        plt.Line2D([0], [0], marker="o", color="black", markerfacecolor="white", linestyle="none", label="Strict n=402"),
    ]
    ax.legend(handles=seed_handles + population_handles, frameon=False, ncol=3, loc="lower center")
    fig.tight_layout()
    return save_figure(fig, output_dir, "figure_s01_event_head_auroc")


def graphviz_sources() -> dict[str, str]:
    common = """digraph G {
  graph [rankdir=LR, bgcolor=\"white\", pad=\"0.12\", nodesep=\"0.35\", ranksep=\"0.55\", fontname=\"DejaVu Sans\"];
  node [shape=box, style=\"rounded,filled\", fillcolor=\"#F7F7F7\", color=\"#264653\", penwidth=1.2, fontname=\"DejaVu Sans\", fontsize=10, margin=\"0.12,0.08\"];
  edge [color=\"#555555\", penwidth=1.1, arrowsize=0.7, fontname=\"DejaVu Sans\", fontsize=9];
"""
    return {
        "schema_01_data_and_representation": common
        + """  source [label=\"Registered dual-clean sources\\n2,888 particle + 305 noise traces\", fillcolor=\"#EAF2F8\"];
  split [label=\"Source-identity train / validation / test split\"];
  augment [label=\"Train only\\ngain + offset/drift + composition\", fillcolor=\"#FFF3CD\"];
  untouched [label=\"Validation and test\\nunaugmented\", fillcolor=\"#FFFFFF\"];
  features [label=\"Time-aligned cache\\nraw, Hilbert, local spectral channels\"];
  select [label=\"Final representation\\nnormalized raw channel only\", fillcolor=\"#DDF2E9\"];
  labels [label=\"Known classes: classification + localization\\nunclear: localization, class weight 0\", fillcolor=\"#FDEDEC\"];
  source -> split;
  split -> augment [label=\"train\"];
  split -> untouched [label=\"validation / test\"];
  augment -> features;
  untouched -> features;
  features -> select;
  source -> labels;
}""",
        "schema_02_model_architecture": common
        + """  input [label=\"Normalized raw signal\\n1 x 16,384\", fillcolor=\"#EAF2F8\"];
  tcn [label=\"TCN backbone\\ndilated residual features\\n400,336 parameters\"];
  fpn [label=\"1D feature pyramid\\nstrides 8 / 16 / 32\"];
  head [label=\"FCOS-1D head\"];
  cls [label=\"Physical-class logits\\n2 um / 4 um / 10 um\", fillcolor=\"#DDF2E9\"];
  reg [label=\"Left/right distances\"];
  ctr [label=\"Centerness\"];
  pool [label=\"Per-level mean/max pooling\\nclass logits + centerness\", fillcolor=\"#FFF3CD\"];
  event [label=\"Optional global event head\\nevent probability\", fillcolor=\"#FFF3CD\"];
  decode [label=\"Decode floor 0.01; top 200/level\\nmax 100/signal; optional product; NMS\", fillcolor=\"#FDEDEC\"];
  output [label=\"Scored physical-class intervals\", fillcolor=\"#EAF2F8\"];
  input -> tcn -> fpn -> head;
  head -> cls;
  head -> reg;
  head -> ctr;
  cls -> decode;
  reg -> decode;
  ctr -> decode;
  cls -> pool;
  ctr -> pool;
  pool -> event;
  event -> decode [style=dashed, label=\"event variants\"];
  decode -> output;
}""",
        "schema_03_experiment_and_decision_loop": common
        + """  factorial [label=\"2 x 2 objective factorial\\nplain / scale / event / scale+event\", fillcolor=\"#EAF2F8\"];
  seeds [label=\"Seeds 7, 42, 123\\n10 epochs; fixed protocol\"];
  validation [label=\"Validation only\\nselect global threshold at target FPR 0.10\", fillcolor=\"#FFF3CD\"];
  quality [label=\"Canonical test split\\nclass AP + event metrics\"];
  background [label=\"425 canonical background rows\\n402-content-disjoint sensitivity\\npoint FPR + Wilson upper bound\"];
  gate [shape=diamond, label=\"All seeds pass FPR,\\nclass stability and evidence gates?\", fillcolor=\"#FDEDEC\"];
  confirm [label=\"Five-seed confirmation\", fillcolor=\"#DDF2E9\"];
  reject [label=\"Reject all candidates\\nfreeze checkpoints\", fillcolor=\"#FDEDEC\"];
  diagnose [label=\"Post-hoc mechanism tests\\ncandidate coverage, per-class thresholds, raw scores\"];
  conclusion [label=\"0 checkpoints rescued\\nclass-score ranking/calibration unstable\", fillcolor=\"#EAF2F8\"];
  factorial -> seeds -> validation;
  validation -> quality;
  validation -> background;
  quality -> gate;
  background -> gate;
  gate -> confirm [label=\"yes\"];
  gate -> reject [label=\"no\"];
  reject -> diagnose -> conclusion;
}""",
    }


def _draw_schema(
    output_dir: Path,
    stem: str,
    *,
    nodes: dict[str, tuple[float, float, float, float, str, str]],
    edges: Iterable[tuple[str, str, str, str]],
    figsize: tuple[float, float],
) -> list[str]:
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    for source, target, label, style in edges:
        sx, sy, sw, sh, _sl, _sf = nodes[source]
        tx, ty, tw, th, _tl, _tf = nodes[target]
        arrow = FancyArrowPatch(
            (sx + sw / 2, sy + sh / 2),
            (tx + tw / 2, ty + th / 2),
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.1,
            linestyle=style,
            color="#555555",
            shrinkA=18,
            shrinkB=18,
            zorder=1,
        )
        ax.add_patch(arrow)
        if label:
            mx = (sx + sw / 2 + tx + tw / 2) / 2
            my = (sy + sh / 2 + ty + th / 2) / 2
            ax.text(mx, my + 0.025, label, fontsize=7, ha="center", va="center", color="#444444")
    for _name, (x, y, width, height, label, fill) in nodes.items():
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            linewidth=1.2,
            edgecolor="#264653",
            facecolor=fill,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, label, fontsize=8, ha="center", va="center", zorder=3)
    fig.tight_layout(pad=0.2)
    return save_figure(fig, output_dir, stem)


def render_schemas(output_dir: Path, dot_binary: str = "dot") -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for stem, source in graphviz_sources().items():
        dot_path = output_dir / f"{stem}.dot"
        dot_path.write_text(source + "\n", encoding="utf-8")
        outputs.append(dot_path.name)
    data_nodes = {
        "source": (0.01, 0.40, 0.15, 0.20, "Registered sources\n2,888 particle traces\n+ 305 explicit noise traces", "#EAF2F8"),
        "split": (0.21, 0.40, 0.14, 0.20, "Source-identity\ntrain / validation / test split", "#F7F7F7"),
        "augment": (0.40, 0.68, 0.15, 0.20, "Train only\ngain + offset/drift\n+ composition", "#FFF3CD"),
        "untouched": (0.40, 0.12, 0.15, 0.20, "Validation and test\nunaugmented", "#FFFFFF"),
        "features": (0.60, 0.40, 0.15, 0.20, "Time-aligned cache\nraw, Hilbert and\nlocal spectral channels", "#F7F7F7"),
        "select": (0.81, 0.40, 0.17, 0.20, "Final representation\nnormalized raw channel only", "#DDF2E9"),
        "labels": (0.18, 0.04, 0.19, 0.18, "Known: class + localization\nunclear: localization, class weight 0", "#FDEDEC"),
    }
    data_edges = (
        ("source", "split", "", "solid"),
        ("split", "augment", "train", "solid"),
        ("split", "untouched", "validation / test", "solid"),
        ("augment", "features", "", "solid"),
        ("untouched", "features", "", "solid"),
        ("features", "select", "", "solid"),
        ("source", "labels", "label policy", "solid"),
    )
    outputs.extend(_draw_schema(output_dir, "schema_01_data_and_representation", nodes=data_nodes, edges=data_edges, figsize=(12.0, 4.0)))

    model_nodes = {
        "input": (0.01, 0.42, 0.10, 0.16, "Raw signal\n1 x 16,384", "#EAF2F8"),
        "tcn": (0.15, 0.40, 0.12, 0.20, "TCN backbone\ndilated residual features\n400,336 parameters", "#F7F7F7"),
        "fpn": (0.31, 0.42, 0.11, 0.16, "1D feature pyramid\nstrides 8 / 16 / 32", "#F7F7F7"),
        "head": (0.46, 0.42, 0.09, 0.16, "FCOS-1D\nhead", "#F7F7F7"),
        "cls": (0.60, 0.72, 0.12, 0.16, "Physical-class logits\n2 / 4 / 10 um", "#DDF2E9"),
        "reg": (0.60, 0.42, 0.12, 0.16, "Left/right\ndistances", "#F7F7F7"),
        "ctr": (0.60, 0.12, 0.12, 0.16, "Centerness", "#F7F7F7"),
        "pool": (0.76, 0.72, 0.12, 0.16, "Mean/max pooling\nclass + centerness", "#FFF3CD"),
        "event": (0.90, 0.72, 0.09, 0.16, "Optional global\nevent head", "#FFF3CD"),
        "decode": (0.76, 0.32, 0.15, 0.24, "Decode >= 0.01\ntop 200 / level; max 100\noptional product; NMS 0.5", "#FDEDEC"),
        "output": (0.92, 0.34, 0.07, 0.20, "Scored\nintervals", "#EAF2F8"),
    }
    model_edges = (
        ("input", "tcn", "", "solid"), ("tcn", "fpn", "", "solid"), ("fpn", "head", "", "solid"),
        ("head", "cls", "", "solid"), ("head", "reg", "", "solid"), ("head", "ctr", "", "solid"),
        ("cls", "decode", "", "solid"), ("reg", "decode", "", "solid"), ("ctr", "decode", "", "solid"),
        ("cls", "pool", "", "solid"), ("ctr", "pool", "", "solid"), ("pool", "event", "", "solid"),
        ("event", "decode", "event variants", "dashed"), ("decode", "output", "", "solid"),
    )
    outputs.extend(_draw_schema(output_dir, "schema_02_model_architecture", nodes=model_nodes, edges=model_edges, figsize=(14.0, 4.8)))

    decision_nodes = {
        "factorial": (0.01, 0.40, 0.13, 0.20, "2 x 2 factorial\nplain / scale / event\n/ scale + event", "#EAF2F8"),
        "seeds": (0.18, 0.40, 0.11, 0.20, "Seeds 7, 42, 123\n10 epochs", "#F7F7F7"),
        "validation": (0.33, 0.40, 0.14, 0.20, "Validation only\nselect threshold\ntarget FPR 0.10", "#FFF3CD"),
        "quality": (0.52, 0.68, 0.12, 0.18, "Canonical test\nclass AP + event metrics", "#F7F7F7"),
        "background": (0.51, 0.12, 0.14, 0.23, "425 canonical rows\n402 content-disjoint\nsensitivity\nFPR + Wilson", "#F7F7F7"),
        "gate": (0.69, 0.40, 0.13, 0.20, "FPR, class stability\nand evidence gates", "#FDEDEC"),
        "confirm": (0.86, 0.68, 0.12, 0.18, "Five-seed\nconfirmation", "#DDF2E9"),
        "reject": (0.84, 0.36, 0.14, 0.18, "Reject candidates\nfreeze checkpoints", "#FDEDEC"),
        "diagnose": (0.66, 0.06, 0.16, 0.18, "Post-hoc mechanism tests\ncoverage / per-class\nthresholds / raw scores", "#FFF3CD"),
        "conclusion": (0.84, 0.05, 0.14, 0.18, "0 checkpoints rescued\nunstable class ranking\nand calibration", "#EAF2F8"),
    }
    decision_edges = (
        ("factorial", "seeds", "", "solid"), ("seeds", "validation", "", "solid"),
        ("validation", "quality", "", "solid"), ("validation", "background", "", "solid"),
        ("quality", "gate", "", "solid"), ("background", "gate", "", "solid"),
        ("gate", "confirm", "pass", "solid"), ("gate", "reject", "fail", "solid"),
        ("reject", "diagnose", "", "solid"), ("diagnose", "conclusion", "", "solid"),
    )
    outputs.extend(_draw_schema(output_dir, "schema_03_experiment_and_decision_loop", nodes=decision_nodes, edges=decision_edges, figsize=(14.0, 4.8)))
    return outputs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(path: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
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
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def build_manuscript_assets(
    freeze_dir: Path,
    output_dir: Path,
    *,
    render_graphviz: bool = True,
    dot_binary: str = "dot",
) -> dict[str, Any]:
    configure_publication_style()
    figure_dir = output_dir / "figures"
    schema_dir = output_dir / "schemas"
    table_dir = freeze_dir / "paper" / "tables"

    inputs = {
        "candidate_quality": table_dir / "03_candidate_quality_fpr_uncertainty.csv",
        "objective_effects": table_dir / "04_objective_factorial_map_effects.csv",
        "per_class_ap": table_dir / "05_per_class_ap_collapse.csv",
        "background_control": table_dir / "08_background_control.csv",
        "representation": table_dir / "09_representation_quality_latency.csv",
        "candidate_coverage": freeze_dir / "final_analysis" / "candidate_coverage.csv",
        "event_head": freeze_dir / "final_analysis" / "event_head_summary.csv",
        "event_rows": freeze_dir / "class_collapse" / "collapse_event_rows.csv",
    }
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing manuscript inputs: {missing}")

    candidate_rows = read_csv(inputs["candidate_quality"])
    effect_rows = read_csv(inputs["objective_effects"])
    class_rows = read_csv(inputs["per_class_ap"])
    background_rows = read_csv(inputs["background_control"])
    representation_rows = read_csv(inputs["representation"])
    coverage_rows = read_csv(inputs["candidate_coverage"])
    event_head_rows = read_csv(inputs["event_head"])
    event_rows = read_csv(inputs["event_rows"])

    outputs: list[str] = []
    for files in (
        plot_representation_tradeoff(representation_rows, figure_dir),
        plot_objective_factorial(candidate_rows, effect_rows, class_rows, figure_dir),
        plot_class_stability(class_rows, figure_dir),
        plot_background_control(background_rows, figure_dir),
        plot_root_cause(coverage_rows, event_rows, figure_dir),
        plot_event_head_auroc(event_head_rows, figure_dir),
    ):
        outputs.extend(f"figures/{name}" for name in files)

    schema_sources = graphviz_sources()
    for stem, source in schema_sources.items():
        schema_dir.mkdir(parents=True, exist_ok=True)
        path = schema_dir / f"{stem}.dot"
        path.write_text(source + "\n", encoding="utf-8")
    outputs.extend(f"schemas/{stem}.dot" for stem in schema_sources)
    if render_graphviz:
        rendered = render_schemas(schema_dir, dot_binary=dot_binary)
        outputs = [item for item in outputs if not item.endswith(".dot")]
        outputs.extend(f"schemas/{name}" for name in rendered)

    captions = ["# P2 Manuscript Figure Captions", ""]
    for index, (stem, caption) in enumerate(CAPTIONS.items(), start=1):
        label = f"Figure S{index - 5}" if stem.startswith("figure_s") else f"Figure {index}"
        captions.extend([f"## {label}", "", caption, ""])
    (output_dir / "CAPTIONS.md").write_text("\n".join(captions), encoding="utf-8")
    outputs.append("CAPTIONS.md")

    generated_at = datetime.now(timezone.utc).isoformat()
    freeze_manifest_path = freeze_dir / "run.json"
    freeze_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8")) if freeze_manifest_path.is_file() else {}
    project_dir = Path(__file__).resolve().parents[1]
    workspace_dir = project_dir.parent
    manifest = {
        "schema_version": 1,
        "run_id": output_dir.name,
        "project": "segmentation-at-any-hardware-cost",
        "dataset": freeze_manifest.get("dataset", "particles2snr-f-dual-clean-c1-yolo-4class@v1"),
        "command": (
            "segmentation-at-any-hardware-cost/scripts/summarization/build_p2_manuscript_assets.py "
            f"--freeze-dir {freeze_dir} --output-dir {output_dir}"
        ),
        "created_at": generated_at,
        "repositories": {
            "workspace": _git_state(workspace_dir),
            "segmentation-at-any-hardware-cost": _git_state(project_dir),
        },
        "kind": "p2_manuscript_assets",
        "status": "complete",
        "scope": "P2-only; no P1/P2 comparison claims",
        "generated_at": generated_at,
        "source_freeze": str(freeze_dir),
        "inputs": {name: {"path": str(path), "sha256": _sha256(path)} for name, path in inputs.items()},
        "outputs": sorted(outputs),
        "figure_count": len(CAPTIONS),
        "schema_count": len(schema_sources),
        "inventory_entries": len(outputs) + 2,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    inventory_paths = sorted(path for path in output_dir.rglob("*") if path.is_file() and path.name != "artifact_inventory.sha256")
    inventory = "\n".join(f"{_sha256(path)}  {path.relative_to(output_dir)}" for path in inventory_paths) + "\n"
    (output_dir / "artifact_inventory.sha256").write_text(inventory, encoding="utf-8")
    return manifest
