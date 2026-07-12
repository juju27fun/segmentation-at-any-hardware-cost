# P2 Detection Pipeline Plan

Date: 2026-06-09

Status: implemented methodology and historical design record. Active study
closure, candidate selection, and stop rules are defined in
`docs/P2_FINALIZATION_PLAN.md`.

## Objective

Build the first complete P2 detection pipeline, regardless of FPGA cost, to
prove that simultaneous event detection and particle classification is feasible.
Once the proof works, later work can compress, quantize, prune, or redesign for
FPGA.

P2 v0 should answer one question:

> With a richer input representation and a correct ambiguous-label policy, can a
> single compact TCN-style detector reliably localize particles and classify
> `2um`, `4um`, and `10um`?

## Why P2 Exists

P1 already contains a mature detection/segmentation benchmark stack:

- YOLO/FCOS/DETR-style 1D detection heads.
- TCN, ConvNeXt, Swin, ResNet, Inception, FCN, and Conv1DGAP backbones.
- Audits for single-segment datasets, long-sequence joins, and decimation.
- Leaderboards, TIDE, per-class AP, collar F1, latency, MACs, and OOD outputs.

The important lesson is not "the code is missing." The issue is that the hard
C1/Particles2SNR_Fer dataset still exposes data and representation limits:

- P1 `tcn1d+yolo` on
  `yolo_dataset_Particles2SNR_F_c1_4class_lim10_trainval` reached
  mAP@0.5 = 0.4836 overall.
- Known classes are much better than the overall score:
  `2um` AP = 0.5849, `4um` AP = 0.7415, `10um` AP = 0.5873.
- `unclear` AP = 0.0207, which is expected if `unclear` means low-confidence
  or low-SNR label rather than a real physical class.
- The same P1 machinery can reach about 0.88 to 0.90 mAP@0.5 with TCN/ConvNeXt
  plus FCOS on the easier/canonical single-segment setup.

So P2 v0 should not start by adding a bigger zoo. It should fix the target
definition, add missing information channels, then run one model carefully.

## Core Design

### 1. Dataset Policy

Corrected registered source used for final hard-C1 P2 experiments:

```text
datasets/processed/particles2snr-f-dual-clean-c1-yolo-4class/v1
```

This source dataset is not the direct training input for P2. P2 training uses
feature caches built from it.

Sanity/calibration dataset:

```text
../P1/yolo_dataset_v3
```

P2 creates new cached datasets under:

```text
datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0
datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_gate_v0
datasets/interim/segmentation-at-any-hardware-cost/p2_v3_multimodal_sanity_dual_clean_candidate_v0
```

The reference hard dataset registers four labels: `2um`, `4um`, `10um`, and
`unclear`, with split counts train = 1848, val = 462, and test = 578. It is a
three-known-class evaluation because `unclear` follows the masked policy below.
Older runs against the P1
canonical C1 dataset are historical only and should not be used as the baseline
for new P2 experiments. The standard training cache is
`datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0`; the gate cache is
`datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_gate_v0`. P2 must not edit P0 or
P1 datasets in place.

### 2. Label Policy

The physical particle classes are:

```text
2um, 4um, 10um
```

The current `unclear` label is not a fourth particle type. In P2 v0 it has this
contract:

- It is a real event for localization/objectness.
- It is ignored for class loss.
- It is included in class-agnostic event detection metrics.
- It is excluded from known-class mAP.
- It has its own localization recall metric.

This avoids training the classifier to learn an artificial low-SNR class while
still teaching the detector that an event is present.

### 3. Background Policy

The hard C1 dataset currently has no background/no-event samples in its YAML
counts. That is a major risk for false positives.

P2 v0 must add hard negatives:

- Preferred source: real no-particle/noise recordings under `datasets/processed/noise/v1`
  when shape and provenance are acceptable.
- Fallback source: non-event regions cropped from longer source files, with a
  guard margin around every label.
- Every background file gets an empty label file.
- Backgrounds are split by source identity, not by crop, to avoid leakage.

The first proof is not valid unless the operating-threshold false-positive rate
is reported on no-event windows.

## Multimodal Feature Stack

The feature stack should remain time-aligned so the detector can localize
events. A global FFT alone is not enough for detection because it destroys
where the event happened. P2 therefore uses local spectral features, not only a
whole-window spectrum.

V0 channels:

1. `signal_z`
   z-scored input signal from the selected dataset.
2. `signal_clip_z`
   robustly clipped signal, useful when residual saturation survives cleaning.
3. `hilbert_envelope_z`
   magnitude of the analytic signal.
4. `log_hilbert_envelope_z`
   log envelope with epsilon stabilization.
5. `envelope_derivative_z`
   first derivative of the Hilbert envelope.
6. `stft_band_energy_5_10k_z`
7. `stft_band_energy_10_20k_z`
8. `stft_band_energy_20_40k_z`
9. `stft_band_energy_40_80k_z`
10. `stft_band_energy_80_120k_z`
11. `spectral_centroid_z`
12. `spectral_bandwidth_z`

Optional v0.1 channels:

- real and imaginary analytic-signal components;
- instantaneous frequency after robust smoothing;
- matched-filter response from the particles2SNR detector;
- global FFT summary as a conditioning vector, not as the only spectral input.

Implementation notes:

- Cache features offline as float32 `(C, L)` arrays.
- Store train-split channel means/stds and reuse them for val/test.
- Store all transform parameters in the P2 dataset YAML.
- Keep feature generation deterministic and auditable.

## Model V0

Use one model:

```text
multimodal input adapter -> TCN backbone -> FCOS-1D head
```

Recommended initial shape:

- Input: `(C, 16384)` where `C` is the number of cached channels.
- Input adapter: `Conv1d(C, 32, kernel_size=1) + BatchNorm + ReLU`.
- Backbone: TCN with dilated residual blocks.
- Head: FCOS-1D with FPN enabled first.
- Budget target: small first, roughly 250k to 500k backbone parameters.
- Full detector cost is allowed to be high in P2 v0.

Why FCOS over YOLO for P2 v0:

- FCOS is anchor-free and already supported in P1.
- P1 FCOS runs were much stronger than early YOLO runs on favorable data.
- Multi-scale FCOS is a better fit for variable event widths.

YOLO remains useful as a smoke baseline, not as the main proof path.

## Loss Contract

For known-class targets:

- train classification;
- train localization;
- train centerness/objectness.

For `unclear` targets:

- do not train classification;
- do train localization;
- do train centerness/objectness.

For background windows:

- train no-object/no-centerness;
- no classification or localization target.

If the first implementation cannot support class-masked FCOS cleanly, create
two evaluation datasets as a temporary bridge:

- known-class-only labels for mAP;
- class-agnostic all-event labels for detection recall.

But the real P2 implementation should support ignored class targets directly.

## Training Plan

Stage A - sanity:

```text
dataset = datasets/interim/segmentation-at-any-hardware-cost/p2_v3_multimodal_sanity_dual_clean_candidate_v0
model   = TCN + FCOS
seed    = 42
epochs  = 10 then 50
```

Pass condition:

- Reaches roughly the P1 FCOS sanity range, target mAP@0.5 >= 0.85.

Stage B - hard C1 single seed:

```text
dataset = datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0
model   = TCN + FCOS
seed    = 42
epochs  = 50
```

Run these ablations with the same model:

1. raw/bandpass only;
2. raw + Hilbert envelope;
3. raw + Hilbert envelope + STFT band energies;
4. full feature stack + background + masked `unclear`.

Stage C - proof run:

```text
seeds   = 42, 123, 7
epochs  = 100
```

Only run Stage C if Stage B improves over the P1 baseline and does not show a
background false-positive failure.

## Metrics

Primary proof metrics:

- known-class mAP@0.5 over `2um`, `4um`, `10um`;
- known-class mAP@[0.5:0.95];
- class-agnostic event AP@0.5 including `unclear`;
- class-agnostic event recall at the selected operating threshold;
- background false-positive rate at the selected threshold.

Required diagnostics:

- per-class AP@0.5;
- macro/micro F1;
- collar F1, tight and loose;
- TIDE counts and DeltaAP;
- AP by duration bin;
- AP/recall by SNR bin if SNR metadata is available;
- predictions visualization PDF for each split/class.

Efficiency metrics are still logged for reference:

- parameters;
- MACs;
- CPU latency median/p95;
- model size;
- peak RAM.

They are not gating metrics in P2 v0.

## Acceptance Gates

P2 v0 is considered a valid proof only if all of these hold:

1. Sanity dataset mAP@0.5 >= 0.85 with TCN+FCOS.
2. Hard C1 known-class mAP@0.5 >= 0.74.
3. Full multimodal features improve hard C1 known-class mAP@0.5 by at least
   0.05 absolute over raw/bandpass-only with the same model.
4. Class-agnostic event recall including `unclear` >= 0.85 at the selected
   operating threshold.
5. Background false-positive rate <= 5 percent at the selected operating
   threshold.
6. No split leakage or metadata audit failure is accepted silently.

Stretch goals:

- hard C1 known-class mAP@0.5 >= 0.80;
- per-known-class AP@0.5 >= 0.70 for all three classes;
- known-class mAP@[0.5:0.95] >= 0.55.

## Implementation Order

1. Create P2 feature-cache builder.
2. Create P2 multimodal dataset loader.
3. Add `in_channels` and class-ignore support to the training path.
4. Run raw-only TCN+FCOS on the sanity dataset.
5. Run multimodal TCN+FCOS on the sanity dataset.
6. Run hard C1 raw-only baseline.
7. Run hard C1 multimodal.
8. Generate ablation leaderboard and diagnostics.
9. Promote to 3 seeds only after the single-seed result passes the gate.
10. Write a short P2 result note with claims, failures, and next compression
    options.

## Later FPGA Path

Only after the proof works:

- remove expensive channels one by one;
- replace STFT bands with fixed filter-bank envelopes;
- distill multimodal TCN into raw/bandpass-only TCN;
- reduce channels/depth with the same acceptance metrics;
- quantize and export ONNX;
- estimate FPGA resource cost.

Until then, P2 should optimize for evidence quality, not hardware cost.
