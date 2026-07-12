# P2 Augmentation Roadmap

Date: 2026-07-06

Status: historical and superseded for active work by
`docs/P2_FINALIZATION_PLAN.md`. Retain this document as the augmentation design
and experiment record; do not launch new augmentation work from its proposed
ladder.

This document tracks the P2 data augmentation work for 1D self-mixing signals.
It is both an implementation roadmap and an experiment log. Each augmentation
theme should get its own implementation plan before code changes, then its
results should be recorded here so decisions stay comparable across runs.

## Objective

Improve hard-C1 detection and classification by increasing robustness to
realistic signal variability without corrupting event localization labels.

Primary expected gains:

- higher class-agnostic event recall;
- fewer missed events, especially long or partial events;
- lower seed-to-seed instability;
- better operating points under background FPR <= 0.05;
- improved class separation for `2um`, `4um`, and `10um` under low SNR.

Non-goals for the first augmentation pass:

- architecture search;
- proof claims without the evidence gate;
- synthetic augmentations that are not physically plausible for self-mixing;
- augmentations that require silent label approximations.

## Current Gap Summary

| Area | Current gap | Expected impact | Priority |
|---|---|---:|---:|
| Position robustness | No systematic shift/crop augmentation. | Recall, localization stability. | P0 |
| Realistic noise | Backgrounds exist, but no online real-noise mixing/SNR curriculum. | FPR/recall tradeoff, seed stability. | P0 |
| SNR variability | No controlled event-vs-background SNR augmentation. | Low-SNR recall, `unclear` handling. | P0 |
| Long/partial events | No targeted augmentation for truncated or very-long events. | Missed events, very-long mAP. | P0 |
| Gain/calibration | No explicit random gain/offset/baseline drift augmentation. | Domain robustness. | P1 |
| Event-background composition | No controlled paste of labeled events onto real backgrounds. | Rare class/event coverage. | P1 |
| Time-scale variability | No light stretch/compression with label width updates. | Duration robustness. | P1 |
| Frequency response | No random band-limited noise or filter perturbation. | Sensor-chain robustness. | P2 |
| Advanced literature methods | No DTW/shapelet/generative/manifold augmentations yet. | Unknown; later exploration. | P3 |

## Constraints for 1D Self-Mixing Signals

Augmentations must preserve the physical meaning of the signal and the label
contract:

- labels are event intervals in normalized YOLO format: class id, center,
  width;
- `unclear` events remain localization/objectness targets but do not train
  known-class classification;
- any temporal transform must update label center and width exactly;
- events shifted outside the crop must be clipped or dropped by a documented
  rule;
- real noise should be split-safe and source-aware to avoid leakage;
- augmentations should be deterministic when given a run seed;
- cache-time and online augmentation decisions must be recorded in run JSONs.

Risky transforms need explicit validation before use:

- polarity flip: only if sign symmetry is physically valid;
- heavy frequency warping: can create non-physical self-mixing traces;
- aggressive time stretch: can change the particle-size signature;
- event paste: can create impossible overlaps or boundary artifacts.

## Implementation Tracks

Each track should get a short design note before code changes:

- target failure mode;
- transform definition;
- label update rule;
- parameter ranges;
- physical plausibility assumptions;
- run matrix;
- acceptance/rejection criteria.

### Track A - Temporal Position Augmentation

Candidate transforms:

- random global shift with zero, reflection, or real-noise padding;
- random crop/re-window from a longer source window;
- event-centered crop with random event offset;
- partial-event crop for edge robustness.

Label rules:

- update centers after shift/crop;
- clip intervals at window boundaries;
- drop events whose retained width falls below a minimum fraction;
- record counts of clipped and dropped labels.

Initial parameter ideas:

| Parameter | Starting range |
|---|---|
| shift samples | +/- 5 percent of input length |
| event offset in crop | uniform over central 70 percent |
| min retained event fraction | 0.40 |
| padding mode | real_noise preferred, zero fallback |

### Track B - Real Noise and SNR Augmentation

Candidate transforms:

- mix real no-event noise from `datasets/processed/noise/v1`;
- target-SNR scaling of event windows;
- easy-to-hard SNR curriculum;
- hard negative sampling from background windows with detector-like artifacts.

Label rules:

- labels unchanged for additive noise;
- if event amplitude is locally scaled, labels unchanged but transform metadata
  must record the scaling factor;
- source identity for noise must not cross contaminate splits.

Initial parameter ideas:

| Parameter | Starting range |
|---|---|
| noise mix probability | 0.50 |
| target SNR bins | easy, medium, hard |
| hard-SNR oversampling | disabled first, then enabled if recall improves |
| background artifact mining | after first diagnostic pass |

### Track C - Gain, Offset, and Baseline Drift

Candidate transforms:

- global gain scaling;
- additive offset;
- slow baseline drift using low-frequency sinusoids or low-order polynomial;
- local drift around event-free regions.

Label rules:

- labels unchanged;
- normalization order must be explicit: augment before feature computation, then
  apply train-split feature normalization.

Initial parameter ideas:

| Parameter | Starting range |
|---|---|
| gain | 0.7 to 1.4 |
| offset | small fraction of train signal std |
| drift period | longer than event duration |
| drift amplitude | low enough not to dominate event envelope |

### Track D - Event-Background Composition

Candidate transforms:

- paste a known event segment onto a real background window;
- paste multiple non-overlapping events;
- oversample rare class/duration/SNR bins;
- blend event edges to reduce splice artifacts.

Label rules:

- transfer class id and updated interval;
- reject overlaps unless multi-event training is explicitly supported;
- record synthetic composition provenance;
- preserve `unclear` handling if unclear events are pasted.

Initial parameter ideas:

| Parameter | Starting range |
|---|---|
| paste probability | 0.20 |
| max pasted events | 1 initially |
| edge blend length | 1 to 3 percent of event width |
| class sampling | balanced over known classes, optional unclear |

### Track E - Duration and Time-Scale Augmentation

Candidate transforms:

- light global time stretch/compression;
- local event-only stretch/compression;
- duration-bin balancing for short, medium, long, and very-long events.

Label rules:

- update label center and width after resampling;
- keep final input length fixed;
- reject transforms that move an event below the detector resolution.

Initial parameter ideas:

| Parameter | Starting range |
|---|---|
| global stretch | 0.90 to 1.10 |
| local event stretch | 0.80 to 1.25 |
| very-long oversampling | enabled only after baseline diagnostics |

### Track F - Frequency and Sensor-Chain Perturbations

Candidate transforms:

- band-limited additive noise;
- random mild low-pass/high-pass/band-pass filtering;
- small STFT-band energy perturbation if done before cached features;
- sensor response simulation.

Label rules:

- labels unchanged;
- perturbations must be weak enough to preserve event class identity.

Initial parameter ideas:

| Parameter | Starting range |
|---|---|
| affected bands | 5-10k, 10-20k, 20-40k, 40-80k, 80-120k |
| filter strength | mild only in first pass |
| probability | 0.10 to 0.30 |

### Track G - Advanced Methods and Literature Backlog

Methods to review later:

- jittering, scaling, magnitude warping, time warping for time series;
- permutation/window slicing/window warping;
- DTW-guided augmentation;
- shapelet-based augmentation;
- frequency-domain augmentation;
- mixup/cutmix variants for 1D detection;
- generative augmentation with diffusion, VAE, or GAN models;
- self-supervised pretraining augmentations for 1D signals;
- physics-informed self-mixing simulation.

Literature notes should be recorded in the table below.

| Date | Reference | Method | Relevance to P2 | Action |
|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD |

## Implementation Goals by Track

This section is the implementation contract for each theme. Before code starts,
turn the relevant track into a concrete task list and keep the invariants below
visible in the PR or experiment notes.

### Global Pipeline Contract

The current P2 path builds offline feature caches from raw 1D signals, then the
training dataset loads cached `(C, L)` arrays from `manifest.csv`. Most
physically meaningful augmentations should therefore happen before
`compute_features`, either through an augmented-cache builder or a train-only
online path that can recompute all derived channels consistently.

Required adaptations:

- add augmentation config under the P2 config or CLI without changing existing
  default behavior;
- apply stochastic augmentation to train split only unless a deliberate stress
  test split is being built;
- keep validation/test deterministic and unaugmented for proof metrics;
- store transform family, parameters, seed, and aggregate counters in
  `dataset.yaml`, `manifest.csv`, run JSONs, or a companion audit JSON;
- keep feature channel semantics consistent: if raw signal changes, Hilbert,
  STFT bands, centroid, bandwidth, and normalization must be recomputed;
- preserve the existing ambiguous-label policy: `unclear` remains an event for
  localization/objectness and is masked for known-class classification;
- add unit tests for label transforms before training tests;
- add visual audit samples for every transform family that changes waveform
  shape or event placement.

Default implementation recommendation:

- build label-safe raw-signal transform primitives in a new reusable module;
- expose a train-only augmented-cache mode first, because it keeps cached
  feature channels internally consistent and makes audits reproducible;
- add online feature-space augmentation only for transforms that are provably
  safe after feature computation, such as mild channel dropout experiments;
- keep every track switchable independently so ablations remain interpretable.

Global caveats:

- do not use augmented validation/test metrics as evidence-gate proof metrics;
- do not let the same real noise source identity appear in train and validation
  through augmentation;
- do not silently drop labels; every drop/clip must be counted;
- do not let augmentation inflate class counts without reporting effective
  class, duration, and source distributions;
- do not tune augmentation ranges directly on test results.

### Track A Goal - Temporal Position Augmentation

Goal:

Make the detector insensitive to where an event lands inside the 16384-sample
window while preserving exact interval labels.

Pipeline adaptation:

- implement raw-signal shift/crop functions that accept signal length and YOLO
  interval labels;
- apply before feature computation so all derived channels remain aligned;
- support deterministic transform sampling from `(global_seed, source_id,
  augmentation_index)`;
- add manifest columns or audit counters for shift samples, crop start, clipped
  labels, dropped labels, and retained event fraction.

Smoke metrics:

| Metric | Expected smoke behavior |
|---|---|
| output length | always exactly `input_length` |
| label center range | all centers in `[0, 1]` |
| label width range | all widths in `(0, 1]` |
| label drop rate | near 0 for simple shifts; explicitly bounded for crops |
| clipped label rate | non-zero only for partial-event tests |
| feature finiteness | 100 percent finite after recompute |
| visual audit | events visibly move without class/width corruption |

Self-mixing caveats:

- padding with zeros can create artificial edges; prefer real-noise padding when
  split-safe noise is available;
- crop transforms can convert complete events into partial events, which is
  useful only if the retained fraction is tracked;
- large shifts should not create a fixed padding artifact that the event
  auxiliary head can exploit.

First calibration knobs:

- maximum shift fraction;
- padding mode;
- minimum retained event fraction;
- crop probability;
- edge-event oversampling rate.

### Track B Goal - Real Noise and SNR Augmentation

Goal:

Teach the model the real operating range of background/noise and event SNR
without increasing background leakage or destroying class identity.

Pipeline adaptation:

- index real noise sources with split assignment before mixing;
- mix noise into raw train signals before feature computation;
- support target-SNR mode using a documented local event-energy estimate;
- record noise source id hash, noise gain, event gain, measured pre/post SNR
  bins, and whether the sample was hard-SNR augmented;
- keep background-only samples eligible for hard negative augmentation, but
  never relabel them as events.

Smoke metrics:

| Metric | Expected smoke behavior |
|---|---|
| split leakage audit | no train noise id appears in val/test |
| measured SNR bin counts | match requested coarse distribution within tolerance |
| event label count | unchanged for additive noise |
| background label count | remains zero for background-only windows |
| signal finite rate | 100 percent finite |
| saturation/clipping rate | below documented threshold |
| feature z-score drift | visible but not explosive versus unaugmented cache |

Self-mixing caveats:

- Gaussian noise alone is too weak as a proxy; real background should be the
  default;
- event-local SNR is sensitive to how the event interval is estimated, so the
  SNR estimator must be stable for short and very-long events;
- adding too much noise can turn known-class labels into effectively
  `unclear` observations without changing their class id;
- noise snippets can contain unlabeled particle-like artifacts, so hard
  background mining needs visual checks.

First calibration knobs:

- noise mix probability;
- target SNR bins and sampling weights;
- maximum event attenuation;
- maximum noise amplification;
- curriculum schedule by epoch or cache version.

### Track C Goal - Gain, Offset, and Baseline Drift

Goal:

Improve robustness to acquisition gain, DC offset, and slow self-mixing baseline
variation while keeping event morphology recognizable.

Pipeline adaptation:

- apply gain/offset/drift to raw signal before feature computation;
- make normalization order explicit in cache metadata: augment raw signal, then
  compute features, then train-split z-score;
- record gain, offset, drift type, drift amplitude, and drift period;
- add optional train-only distribution audits comparing raw and augmented
  signal mean/std/low-frequency energy.

Smoke metrics:

| Metric | Expected smoke behavior |
|---|---|
| label count | unchanged |
| feature finite rate | 100 percent finite |
| raw mean/std range | within configured guardrails |
| low-frequency energy ratio | within configured guardrails |
| event envelope visibility | not collapsed in visual audit |
| validation/test behavior | unchanged because transform is train-only |

Self-mixing caveats:

- strong baseline drift can mimic slow or long events;
- global gain may be partially removed by z-score normalization, so event-local
  amplitude changes may need separate testing;
- offset after z-score may have little effect if applied too late, which is why
  raw-signal placement matters.

First calibration knobs:

- gain range;
- offset scale relative to train std;
- drift amplitude;
- drift smoothness/period;
- transform probability.

### Track D Goal - Event-Background Composition

Goal:

Increase event diversity and class balance by placing real event snippets on
split-safe real backgrounds without creating non-physical splice artifacts.

Pipeline adaptation:

- extract event snippets from train split only, with context margins;
- paste onto train background windows assigned to the same split;
- blend boundaries and recompute all features;
- update YOLO labels from pasted interval coordinates;
- reject overlaps unless multi-event windows are explicitly enabled;
- record donor source id, background source id, pasted class, pasted width,
  target position, blend length, and rejection counts.

Smoke metrics:

| Metric | Expected smoke behavior |
|---|---|
| generated label count | equals accepted pasted events |
| overlap rejection count | reported and bounded |
| class distribution | moves toward requested sampling weights |
| splice edge energy | below configured artifact threshold if measured |
| source split leakage | no donor/background crossing into val/test |
| visual audit | boundaries not obviously synthetic |
| background FPR smoke | does not explode on one-epoch smoke |

Self-mixing caveats:

- self-mixing events may interact with local baseline; naive paste can create
  impossible phase or envelope transitions;
- snippets need enough context to avoid cutting the physical event signature;
- oversampling weak classes can improve mAP while making the train distribution
  unrealistic, so effective class priors must be logged;
- pasted `unclear` events must not become known-class labels.

First calibration knobs:

- paste probability;
- max pasted events per window;
- context margin;
- blend length;
- class sampling weights;
- minimum background quietness around paste site.

### Track E Goal - Duration and Time-Scale Augmentation

Goal:

Improve short, long, and very-long event handling by exposing the detector to
controlled duration variation and partial-window cases.

Pipeline adaptation:

- implement resampling transforms that update interval center and width;
- keep final signal length fixed after stretch/compression;
- track duration bins before and after augmentation;
- reject transforms that make width smaller than the detector stride
  resolution or larger than the usable window;
- keep local event-only stretch separate from global stretch in metadata.

Smoke metrics:

| Metric | Expected smoke behavior |
|---|---|
| output length | exactly `input_length` |
| label width update error | zero in synthetic unit tests |
| duration-bin counts | shift according to requested sampling |
| too-small rejection count | reported |
| very-long retained fraction | reported |
| mAP smoke sanity | no catastrophic collapse after one epoch |
| visual audit | stretched events remain plausible |

Self-mixing caveats:

- duration can encode particle dynamics, so aggressive stretching can blur
  class identity;
- global time scaling changes spectral content, not just width;
- local event-only scaling can create boundary artifacts unless blended;
- very-long events may already exceed the detector head's comfortable scale,
  so augmentation alone may not solve them.

First calibration knobs:

- global stretch range;
- local stretch range;
- duration-bin sampling weights;
- minimum detector-cell width;
- partial-event probability.

### Track F Goal - Frequency and Sensor-Chain Perturbations

Goal:

Improve robustness to acquisition-chain frequency response and band-limited
interference without invalidating the multimodal feature stack.

Pipeline adaptation:

- apply filtering or band-limited noise on raw signals before feature
  computation;
- keep perturbation metadata aligned with configured STFT bands;
- add feature-distribution audits for STFT band channels, centroid, and
  bandwidth;
- keep strength mild for first pass and disabled for validation/test.

Smoke metrics:

| Metric | Expected smoke behavior |
|---|---|
| band energy ratio | within configured per-band limits |
| spectral centroid shift | bounded |
| spectral bandwidth shift | bounded |
| feature finite rate | 100 percent finite |
| class AP smoke | no single class is immediately suppressed |
| visual/spectral audit | perturbation is visible but not dominant |

Self-mixing caveats:

- some frequency signatures may be class-discriminative; perturbing them too
  much can erase the target signal;
- filtering after feature computation is not equivalent to sensor-chain
  variation and should not be used for proof runs;
- band noise can accidentally simulate event evidence if the detector relies on
  the same bands.

First calibration knobs:

- affected bands;
- filter type;
- perturbation probability;
- maximum gain/attenuation per band;
- band-noise amplitude.

### Track G Goal - Literature-Driven Advanced Augmentation

Goal:

Create a controlled path for newer technical methods without mixing speculative
techniques into the proof pipeline.

Pipeline adaptation:

- keep every literature method behind an explicit experimental flag;
- require a short reference note before implementation;
- require a P2-specific plausibility argument for self-mixing signals;
- compare against Tracks A-F before retaining a complex method;
- store method citation, implementation differences, and known limitations.

Smoke metrics:

| Metric | Expected smoke behavior |
|---|---|
| reproducibility | deterministic with seed |
| label invariant tests | pass before training |
| distribution shift audit | reported versus baseline |
| compute cost | measured versus baseline cache/training path |
| ablation value | beats or complements simpler tracks |

Self-mixing caveats:

- generic time-series augmentation papers may target classification, not
  interval detection;
- mixup/cutmix labels are non-trivial for FCOS interval targets;
- generative methods need strict leakage checks and physical plausibility
  audits;
- improvements from synthetic methods should not replace real-noise and
  source-aware validation.

First calibration knobs:

- method-specific strength;
- probability;
- class/duration/SNR conditioning;
- acceptance threshold versus simpler augmentation baseline.

## Smoke Test Dashboard

Every new augmentation implementation should produce a small smoke report before
any performance run. The report can be a JSON plus a short markdown summary.

Required sections:

| Section | Metrics |
|---|---|
| transform coverage | samples seen, samples augmented, transform probability by family |
| label integrity | invalid labels, clipped labels, dropped labels, retained fraction |
| source safety | train/val/test source ids, noise ids, donor ids, leakage violations |
| signal health | finite rate, min/max, mean/std, clipping/saturation rate |
| feature health | finite rate, per-channel mean/std drift, extreme quantiles |
| distribution | class counts, ambiguous counts, duration bins, SNR bins if available |
| visual audit | number of plots, failed renders, reviewer notes |
| one-epoch train smoke | train loss finite, val loss finite, prediction count, FPR rough check |

Suggested smoke gates:

- invalid label count must be 0;
- feature finite rate must be 100 percent;
- leakage violations must be 0;
- dropped label rate must be below the track-specific bound;
- one-epoch train loss must be finite;
- visual audit must include at least one augmented example per active transform.

## Proposed Experiment Ladder

Use the smallest run that can reject bad augmentations before launching larger
matrices.

### Stage 0 - Unit and Cache Safety

Acceptance:

- label transform tests pass;
- no non-finite features;
- cache audit passes;
- visual audit shows plausible augmented examples.

### Stage 1 - CPU/GPU Smoke

Purpose:

- validate plumbing and run JSON metadata.

Suggested run:

```bash
P2_ALLOW_CPU=1 EPOCHS=1 SEEDS="42" bash segmentation-at-any-hardware-cost/scripts/experiments/run_p2_hard_c1_ablation.sh
```

Use only for code validation, not performance claims.

### Stage 2 - Short Hard-C1 Screening

Purpose:

- compare each augmentation track against the current full-event-aux baseline.

Suggested dimensions:

| Dimension | Values |
|---|---|
| seeds | 42, 123 |
| epochs | 10 |
| channels | all |
| baseline | full_event_aux or latest retained candidate |
| calibration | background FPR <= 0.05 |

### Stage 3 - Combined Candidate

Purpose:

- combine the best non-conflicting augmentations.

Decision rule:

- promote only if mean mAP@0.5, recall, and seed gap improve without FPR
  regression.

### Stage 4 - Evidence Gate (Historical Reproduction)

Before the full gate, run the required GPU preflight:

```bash
.venv/bin/python segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py --require-cuda
```

Then run from the repository root:

```bash
bash segmentation-at-any-hardware-cost/scripts/experiments/run_p2_evidence_gate.sh
```

## Metrics to Track

Primary:

- known-class mAP@0.5;
- known-class mAP@[0.5:0.95] if available;
- class-agnostic event recall;
- class-agnostic event AP@0.5;
- background false-positive rate;
- seed gap.

Failure diagnostics:

- missed events;
- class errors;
- duplicates;
- very-long mAP;
- per-class AP for `2um`, `4um`, `10um`;
- `unclear` localization recall if available;
- duration-binned AP/recall;
- SNR-binned AP/recall if metadata exists.

Augmentation diagnostics:

- transformed sample count;
- transformed label count;
- clipped label count;
- dropped label count;
- class distribution after augmentation;
- duration distribution after augmentation;
- SNR distribution after augmentation;
- noise-source split provenance.

## Result Log

Add one row per candidate family. Link run JSONs, summaries, and diagnostics.

| Date | Candidate | Tracks | Seeds | Epochs | mAP@0.5 | Recall | FPR | Seed gap | Missed | Very-long mAP | Decision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| TBD | baseline_current | none | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | reference |
| 2026-07-06 | short_screen_baseline | none | 42,123 | 3 | 0.420 mean | TBD | 0.681 mean | 0.467 | TBD | TBD | bounded reference only |
| 2026-07-06 | short_screen_temporal | A | 42,123 | 3 | 0.644 mean | TBD | 0.819 mean | 0.016 | TBD | TBD | hold; mAP improves but FPR worsens |
| 2026-07-06 | short_screen_real_noise_snr | B | 42,123 | 3 | 0.672 mean | TBD | 0.543 mean | 0.072 | TBD | TBD | promote to next short candidate |
| 2026-07-06 | short_screen_gain_offset_drift | C | 42,123 | 3 | 0.728 mean | TBD | 0.388 mean | 0.027 | TBD | TBD | strongest promote candidate |
| 2026-07-06 | short_screen_composition | D | 42,123 | 3 | 0.666 mean | TBD | 0.241 mean | 0.087 | TBD | TBD | retest with stronger composition exposure |
| 2026-07-06 | short_screen_duration | E | 42,123 | 3 | 0.764 mean | TBD | 0.629 mean | 0.026 | TBD | TBD | retest with FPR calibration focus |
| 2026-07-06 | short_screen_frequency | F | 42,123 | 3 | 0.748 mean | TBD | 0.681 mean | 0.044 | TBD | TBD | retest; high mAP but FPR unstable |
| 2026-07-06 | short_screen_all_tracks | A-F | 42,123 | 3 | 0.670 mean | TBD | 0.810 mean | 0.060 | TBD | TBD | do not promote as-is |
| 2026-07-06 | stage3_baseline | none | 42,123 | 3 | 0.664 mean | 0.655 mean | 0.279 mean | 0.144 | 60.0 mean | 0.125 mean | Stage 3 bounded reference |
| 2026-07-06 | stage3_gain_noise | B+C | 42,123 | 3 | 0.621 mean | 0.713 mean | 0.577 mean | 0.061 | 50.0 mean | 0.155 mean | reject for FPR regression |
| 2026-07-06 | stage3_gain_duration_low | C+E low | 42,123 | 3 | 0.730 mean | 0.741 mean | 0.673 mean | 0.029 | 45.0 mean | 0.144 mean | reject for FPR regression |
| 2026-07-06 | stage3_gain_frequency_low | C+F low | 42,123 | 3 | 0.782 mean | 0.833 mean | 0.548 mean | 0.020 | 29.0 mean | 0.186 mean | high mAP/recall, reject for FPR regression |
| 2026-07-06 | stage3_gain_composition_strong | C+D strong | 42,123 | 3 | 0.765 mean | 0.836 mean | 0.356 mean | 0.055 | 28.5 mean | 0.162 mean | best balanced retest, still reject for FPR regression |
| 2026-07-06 | calibrated_stage3_baseline_fpr005 | none | 42,123 | 3 | 0.384 mean | 0.345 mean | 0.029 mean | 0.213 | 114.0 mean | 0.024 mean | calibrated reference at gate FPR |
| 2026-07-06 | calibrated_stage3_gain_composition_strong_fpr005 | C+D strong | 42,123 | 3 | 0.614 mean | 0.555 mean | 0.010 mean | 0.062 | 77.5 mean | 0.108 mean | promote as calibrated Stage 3 candidate |
| 2026-07-06 | calibrated_stage3_gain_frequency_low_fpr005 | C+F low | 42,123 | 3 | 0.310 mean | 0.282 mean | 0.058 mean | 0.556 | 125.0 mean | 0.052 mean | reject; seed-123 collapse and FPR above target |
| 2026-07-06 | evidence_gate_gain_composition_strong_fpr005 | C+D strong | 42,123 | 10 | 0.554 mean | 0.725 mean | 0.039 mean | 0.043 | 246.5 mean | 0.095 mean | reject for evidence gate; FPR passes but mAP/recall proof fails |
| 2026-07-06 | missed_long_recovery_screen_fpr005 | C+D fixes | 42,123 | 3 | 0.436 ref; best 0.439 duration-ref | 0.606 ref; best 0.609 duration-ref/long-sampler | 0.024 ref; all except no-aux <=0.05 mean | 0.026 ref; long-sampler 0.136 | 352.5 ref; best 349.5 | 0.053 ref; best 0.055 | reject; no fix improves mAP, recall, missed events, and very-long mAP together |

## Per-Track Decision Log

| Track | Status | Best candidate | Evidence | Decision | Next step |
|---|---|---|---|---|---|
| A temporal position | screened | raw shift with exact interval clipping | unit tests + cache smoke + short screen | hold; mAP gain but FPR worse than baseline | revisit only in lower-probability combinations |
| B real noise and SNR | screened | split-safe background noise pool + target SNR | unit tests + cache smoke + short screen + Stage 3 B+C | do not promote B+C as-is; seed-specific FPR failure | revisit only with calibration/threshold sweep or lower probability |
| C gain/offset/drift | screened | gain + offset + sinusoidal slow drift | unit tests + cache smoke + short screen + Stage 3 combinations | remains useful as combination anchor, but no combo is gate-ready | keep as anchor for calibrated/FPR-controlled retests |
| D event-background composition | evidence-gate rejected | one event pasted on train backgrounds | unit tests + cache smoke + short screen + stronger Stage 3 exposure + fixed-FPR calibration + evidence gate | C+D strong passes calibrated FPR <= 0.05 but does not meet proof mAP/recall; missed very-long events remain dominant | redesign around missed/very-long sensitivity before any new gate |
| E duration/time-scale | screened | mild global stretch with label width updates | unit tests + cache smoke + short screen + low-probability Stage 3 retest | mAP improves but FPR regresses badly | hold until calibration explains background hallucination |
| F frequency perturbation | screened | mild band-limited additive noise | unit tests + cache smoke + short screen + low-probability Stage 3 retest + fixed-FPR calibration | reject current C+F low; calibrated seed 123 collapses and FPR remains above 0.05 | redesign probability/strength before retesting |
| G literature methods | backlog | TBD | TBD | TBD | collect references |

## Implementation Notes

Implemented first pass (2026-07-06):

- `p2/augmentation.py` provides deterministic raw-signal primitives for Tracks
  A-F: temporal shift with label clipping, real-noise/SNR mixing,
  gain/offset/baseline drift, event-background paste, global time stretch, and
  band-limited sensor-chain noise.
- `build_feature_cache.py` accepts `--augmentation-config`,
  `--augmentation-variants-per-sample`, and `--augmentation-seed`. Augmentation
  is train-only and opt-in; default cache builds remain unaugmented.
- Augmented features are recomputed from transformed raw signals, then included
  in train-split z-score statistics. Validation/test rows are deterministic and
  unaugmented.
- Cache outputs record provenance in `manifest.csv`, `dataset.yaml`,
  `feature_stats.json`, and `augmentation_audit.json`.
- Training run JSONs include dataset augmentation/provenance/split metadata
  from `dataset.yaml`.
- `configs/p2_augmentation_gain_composition_strong_candidate.yaml` is the
  retained calibrated Stage 3 candidate config, but it is not evidence-gate
  accepted.
- `run_p2_evidence_gate.sh` accepts `HARD_AUGMENTATION_CONFIG`,
  `HARD_AUGMENTATION_VARIANTS_PER_SAMPLE`, and `HARD_AUGMENTATION_SEED` so a
  hard-C1 augmented cache can be built and summarized inside the full gate.
- `tests/test_p2_augmentation.py` covers label clipping, deterministic shift,
  SNR/noise invariants, event paste labels, configured augmenter execution, and
  an end-to-end augmented cache build.
- Stage 1 validation completed on the now-deleted local smoke cache
  `datasets/interim/segmentation-at-any-hardware-cost/p2_c1_aug_all_tracks_coverage_smoke`: `verify_feature_cache.py`
  passed on 200 rows, invalid labels = 0, nonfinite signals = 0, and all
  implemented families applied at least once.
- Short bounded hard-C1 screening completed under
  `artifacts/segmentation-at-any-hardware-cost/p2_aug_short_screening`. Summary artifacts:
  `augmentation_screening_summary.json` and
  `augmentation_screening_summary.md`.
- Screening used `--max-per-split 128`, one augmented train variant per source
  row, seeds 42/123, 3 epochs, all channels, background sample weight 2,
  scale-ordinal regularization, and event auxiliary product scoring. This is a
  directional screen, not evidence-gate proof.
- Stage 3 bounded candidate refinement completed under
  `artifacts/segmentation-at-any-hardware-cost/p2_aug_stage3_screening`. Summary artifacts:
  `augmentation_stage3_summary.json`, `augmentation_stage3_summary.md`, and
  per-run diagnostics under `diagnostics/`.
- Stage 3 compared baseline, B+C (`gain_noise`), C+low E
  (`gain_duration_low`), C+low F (`gain_frequency_low`), and C+strong D
  (`gain_composition_strong`) over seeds 42/123 and 3 epochs.
- Stage 3 caches were built from
  `datasets/processed/particles2snr-f-dual-clean-c1-yolo-3class/v1` with
  `datasets/processed/noise/v1`, `--max-per-split 128`, and verified with
  `verify_feature_cache.py`: all five caches passed with 0 errors and
  0 warnings.
- Stage 3 augmentation audits all had invalid labels = 0 and nonfinite signals
  = 0. Applied transform counts were: B+C real-noise 69 / gain 87; C+low E
  gain 69 / stretch 23; C+low F gain 69 / frequency 12; C+strong D gain 146 /
  paste 45. Strong composition fixed the earlier underexposure issue.
- Stage 3 decision: no candidate is evidence-gate ready. `gain_frequency_low`
  and `gain_composition_strong` improved mAP, recall, missed-event count, seed
  gap, and very-long mAP versus baseline, but both regressed background FPR.
  `gain_noise` did not improve mAP and had seed-specific FPR failure.
- Fixed-FPR Stage 3 calibration completed under
  `artifacts/segmentation-at-any-hardware-cost/p2_aug_stage3_screening`. Calibration artifacts:
  `calibrated_thresholds_stage3_fpr005.{json,csv,md}`, calibrated diagnostics
  under `diagnostics/`, and aggregate
  `augmentation_calibration_summary.{json,csv,md}`.
- At the gate target FPR <= 0.05, `gain_composition_strong` is the first
  calibrated candidate that preserves sensitivity gains: mAP@0.5 0.614 vs
  baseline 0.384, recall 0.555 vs 0.345, FPR 0.010 vs 0.029, missed events
  77.5 vs 114.0, and very-long mAP 0.108 vs 0.024. It should be promoted to
  pre-gate confirmation, not directly to the full evidence gate.
- `gain_frequency_low` does not survive fixed-FPR calibration. At FPR <= 0.05
  it averages mAP@0.5 0.310, recall 0.282, FPR 0.058, missed events 125.0,
  and has a seed-123 collapse. Redesign probability/strength before retesting.
- Full evidence gate with `gain_composition_strong` completed under a now
  historical gain-composition evidence output, using the corresponding
  generated augmented cache. CUDA/source/cache/test
  preflights passed, the hard cache had 5,247 rows, and the augmentation audit
  passed with invalid labels = 0, nonfinite signals = 0, clipped labels = 0,
  and dropped labels = 0. The candidate was train-only: 2,054 augmented train
  rows, 0 augmented val/test rows.
- Evidence-gate calibration selected thresholds 0.42 for seed 42 and 0.50 for
  seed 123. Calibrated background FPR passed the gate target: 0.042 and 0.036.
  The candidate still failed promotion/proof because seed-42 calibrated
  mAP@0.5 was 0.576 versus required >= 0.74, recall was 0.751 versus required
  >= 0.85, and the full-minus-raw calibrated mAP delta was 0.034 versus
  required >= 0.05.
- Evidence-gate diagnostics identify `missed_events` as the dominant blocker:
  missed event counts were 223 for seed 42 and 270 for seed 123, and the worst
  duration bin was `very_long` with mAP@0.5 around 0.10 and 0.09. This means
  operating-point calibration controlled hallucinations, but the current
  augmentation/training recipe still suppresses too many true events at the
  gate target.
- Missed/very-long recovery screen completed under
  `artifacts/segmentation-at-any-hardware-cost/p2_missed_long_recovery_screen`. The screen compared the
  `gain_composition_strong` reference against weaker event-aux scoring
  (`w010`, `sqrt_product`, no score), duration-aware sampling
  (`--long-event-sample-weight 2.0`), predicted-duration-bin threshold
  calibration, and a conservative gain+composition+low-stretch cache.
- The screen passed CUDA preflight, cache verification for both caches, focused
  tests, 12 short training runs, global FPR calibration, duration-bin
  calibration, and 24 calibrated diagnostics. No candidate promoted under the
  stricter rule requiring FPR <= 0.05 plus mAP, recall, missed-event, and
  very-long-mAP improvement over the gain+composition reference.
- The best fixed-FPR values were only marginal operating-point gains over the
  short reference: duration-calibrated reference mAP@0.5 0.439 vs 0.436,
  recall 0.609 vs 0.606, missed events 349.5 vs 352.5, and very-long mAP 0.055
  vs 0.053. Long-event sampling improved seed-42 mAP but did not carry to
  seed 123, giving a large seed gap and lower very-long mAP. No-aux scoring had
  no feasible seed-123 threshold and test FPR above target.
- The negative-result narrative and plots are summarized in
  `docs/P2_AUGMENTATION_NEGATIVE_RESULTS.md`.

Historical convention: the experiments in this section used the old
`particles2snr-f-dual-clean-c1-yolo-3class@v1` registration and its derived
caches. The finalized corrected factorial used
`particles2snr-f-dual-clean-c1-yolo-4class@v1`, with `unclear` masked from
known-class scoring, and ended with no eligible candidate. The old
gain-composition paths below are reproduction records, not active defaults or
instructions for a new cache build.

Historical candidate-cache reproduction command (not promoted):

```bash
.venv/bin/python segmentation-at-any-hardware-cost/scripts/data/build_feature_cache.py \
  --source datasets/processed/particles2snr-f-dual-clean-c1-yolo-3class/v1 \
  --output datasets/interim/segmentation-at-any-hardware-cost/p2_c1_dual_clean_stage3_gain_composition_strong \
  --config segmentation-at-any-hardware-cost/configs/p2_v0_tcn_fcos_multimodal.yaml \
  --background-source datasets/processed/noise/v1 \
  --background-fraction 0.20 \
  --augmentation-config segmentation-at-any-hardware-cost/configs/p2_augmentation_gain_composition_strong_candidate.yaml \
  --augmentation-variants-per-sample 1 \
  --augmentation-seed 42 \
  --visual-audit-samples 12 \
  --overwrite
```

Open design questions:

- Online feature-space augmentation remains open for channel-dropout style
  experiments only.
- Acceptable augmented-cache size still needs empirical measurement beyond the
  first smoke setting of one augmented variant per train row.
- Per-sample transform parameters are stored in `manifest.csv`; run JSONs store
  aggregate dataset-level provenance from `dataset.yaml`.
- Event paste currently targets background rows only and pastes at most one
  event per augmented row; multi-event composition remains disabled until
  overlap/rejection diagnostics justify it.
- Next broad goal: missed-event and very-long-event recovery at fixed FPR.
  The first recovery screen rejected duration-aware sampling, weaker event-aux
  scoring, duration-bin thresholds, and low-probability stretch as sufficient
  fixes. The next implementation should move below augmentation knobs into the
  detector/objective: inspect why very-long events are missed at FCOS assignment
  and decoding time, then test long-event-aware positive assignment/range
  coverage, localization loss weighting, or an explicit eventness objective that
  does not depend on suppressive score multiplication. Do not run another full
  evidence gate until a shorter calibrated screen beats the current gate failure
  on very-long mAP and missed-event count.

Cleanup decisions recorded before deleting local artifacts:

- Stage 0/1 all-track smoke proved augmentation plumbing, label validity,
  finite signals, train-only augmentation, audit distributions, visual
  plausibility, and one-epoch training path. It is not a candidate proof; keep
  the conclusion here, delete generated caches/runs/configs.
- Short single-track screening was directional only. It identified C as the
  best anchor, B and D as promising, and E/F/all-tracks as FPR-risky; keep the
  result table, delete generated screen caches/runs/configs.
- Stage 3 rejected B+C (`gain_noise`), C+low E (`gain_duration_low`), and
  C+low F (`gain_frequency_low`) for FPR regression. Fixed-FPR calibration
  specifically rejected C+low F because seed 123 collapsed and mean FPR stayed
  above 0.05. Keep the conclusion and aggregate summaries, delete failed
  candidate caches/checkpoints/diagnostics/configs.
- Fixed-FPR 0.10 and 0.20 sweeps were exploratory. They confirmed that only
  C+D strong is interesting, and only the 0.05 gate-target proof is retained.
  Keep `augmentation_calibration_summary.*` and the 0.05 calibrated artifacts;
  delete 0.10/0.20 detailed artifacts.
- Evidence-gate `gain_composition_strong` artifacts should be kept as the
  negative gate reference because they prove the current candidate can meet
  calibrated FPR but not proof mAP/recall. Delete only after a successor
  evidence-gate run supersedes `evidence_gate_summary.*`,
  `calibrated_thresholds_fpr005.*`, and the diagnostics directory.

Preferred first implementation direction:

- implement label-safe transform primitives with unit tests;
- start with online or cache-time raw-signal transforms before feature
  computation;
- record aggregate augmentation metadata in dataset/cache manifests;
- add visual audits for augmented samples;
- keep each track separately switchable by CLI/config.

## Acceptance Criteria for a Useful Augmentation

A candidate is useful only if it satisfies all of the following:

- no data audit, cache audit, or label transform failure;
- calibrated background FPR remains <= 0.05;
- mean hard-C1 mAP@0.5 improves or recall improves without a large mAP drop;
- seed gap does not worsen materially;
- failure diagnostics identify fewer missed events or better target failure
  modes;
- visual audits remain physically plausible for self-mixing data.

Reject or redesign if:

- FPR improves only by suppressing recall;
- class AP shifts by sacrificing one class completely;
- gains are seed-specific;
- many labels are clipped/dropped silently;
- augmented signals look non-physical.
