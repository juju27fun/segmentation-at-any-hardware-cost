# P2 Complete Study Report

**Working title:** Robust one-dimensional particle-event detection under a
background false-positive constraint

**Status:** Study-complete scientific report and pedagogical manuscript source

**Corrected evidence freeze:** 2026-07-13

**Definitive disposition:** `reject_no_eligible_candidate_at_gate2`

**Canonical evidence:**
`artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`

**Publication assets:**
`artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713`

> **Publication correction.** A 2026-07-13 content-identity audit established
> that all 305 rows previously described as external were the same noise pool
> already distributed across cache training (206), validation (44), and test
> (55) rows. That population is withdrawn as external evidence. The corrected
> background analysis uses 425 canonical test rows and reports a prespecified
> sensitivity analysis over 402 content-unique backgrounds absent from training
> and validation. No checkpoint, training result, class-AP result, or final
> no-candidate disposition changed. The 2026-07-12 bundle remains preserved only
> as a superseded audit trail.

> **Scope boundary.** This report is the authoritative P2-only account. The
> controlled P1/P2/MOMENT comparison is now frozen in the separate
> [`PARTICLE_DETECTION_PIPELINE_COMPARISON.md`](../../docs/manuscript/PARTICLE_DETECTION_PIPELINE_COMPARISON.md).
> This P2 report remains authoritative for P2-only candidate selection; the
> cross-project report imports only protocol-aligned rows and does not replace
> P2's final no-candidate disposition.

The registered source-data contract is maintained in the
[`dual-clean dataset card`](../../particles2SNR-pipeline/DATASET_CARD_DUAL_CLEAN_C1.md).
For architecture teaching across P1, P2, and MOMENT, use the
[`pedagogical architecture guide`](../../docs/architecture/detection-classification-architectures.md).
The complete editorial authority order is in the
[`manuscript study map`](../../docs/manuscript/README.md).

---

## How to Use This Document

This document has two purposes.

1. It is a nearly paper-ready account of P2: motivation, methods, controlled
   experiments, results, negative results, interpretation, limitations, and
   conclusion.
2. It is a defense guide. Sections marked **Pedagogical note** explain concepts
   that should be understood before reusing the scientific text in a paper or
   presenting it orally.

The scientific claims follow the frozen evidence. Historical results are
identified as historical, post-hoc analyses are identified as diagnostic, and
no diagnostic is presented as a new selected model. Numbers should be copied
from this report only when their stated protocol is also retained.

Local figures are embedded with relative Markdown paths. They render in a
workspace-aware Markdown viewer while the artifact bundles remain at their
canonical locations. Publication figures and schemas are also available as
SVG and PDF in the manuscript-assets bundle. The superseded freeze was not
modified; corrected evidence is stored in a new versioned bundle.

## Contents

1. [Place of P2 in the wider study](#1-place-of-p2-in-the-wider-study)
2. [Research objective and questions](#2-research-objective-and-questions)
3. [Detection task](#3-detection-task)
4. [Dataset and label policy](#4-dataset-and-label-policy)
5. [Representation study](#5-representation-study)
6. [Final model architecture](#6-final-model-architecture)
7. [Final objective factorial](#7-final-objective-factorial)
8. [Training, calibration, and decision protocol](#8-training-calibration-and-decision-protocol)
9. [Metrics and statistical interpretation](#9-metrics-and-statistical-interpretation)
10. [Experiment chronology](#10-experiment-chronology)
11. [Final results](#11-final-results)
12. [What worked, what failed, and why](#12-what-worked-what-failed-and-why)
13. [Final scientific decision](#13-final-scientific-decision)
14. [Integration into the wider manuscript](#14-integration-into-the-wider-manuscript)
15. [Paper-ready Methods](#15-paper-ready-methods-draft)
16. [Paper-ready Results](#16-paper-ready-results-draft)
17. [Paper-ready Discussion](#17-paper-ready-discussion-draft)
18. [Limitations](#18-limitations)
19. [Defense notes](#19-defense-notes-and-likely-questions)
20. [Publication selection and formatting](#20-figure-and-table-selection-for-publication)
21. [Evidence and reproducibility](#21-evidence-and-reproducibility-map)
22. [References](#22-references)
23. [Wider-paper conclusion](#23-one-paragraph-conclusion-for-the-wider-paper)
24. [Final takeaway](#24-final-takeaway)

## Compact Glossary

| Term | Meaning in P2 |
|---|---|
| AP | Average precision for one physical class after ranked one-to-one interval matching. |
| mAP | Mean AP across 2 µm, 4 µm, and 10 µm. |
| IoU | Intersection over union between predicted and ground-truth temporal intervals. |
| FPR | Fraction of no-event samples containing at least one retained prediction. |
| TCN | Temporal convolutional network used as the final backbone. |
| FPN | Feature pyramid network providing multiple temporal resolutions. |
| FCOS | Anchor-free detector predicting class, interval distances, and centerness per location. |
| STFT | Short-time Fourier transform used to construct local spectral channels. |
| NMS | Non-maximum suppression used to remove overlapping duplicate predictions. |
| AUROC | Area under the receiver-operating-characteristic curve; used only for the global event-head diagnostic. |
| Candidate coverage | Independent per-ground-truth availability diagnostic; not metric recall or AP. |
| Frozen operating point | Validation-selected global threshold used by a final checkpoint. |

---

## Abstract

This study investigated whether a compact one-dimensional detector could
jointly localize particle events and classify their physical size while
controlling false detections on background signals. The initial hypothesis was
that time-aligned Hilbert and short-time spectral channels, combined with a
temporal convolutional network (TCN), a one-dimensional feature pyramid, and an
anchor-free FCOS detection head, would improve separability over raw-signal
detection. A controlled representation comparison showed only a small quality
change for raw+Hilbert+STFT features relative to raw input (mean mAP@0.5
increase 0.0038 and event-recall increase 0.0133) at approximately 2.0 ms higher
online latency. The final experiment therefore used the simpler raw
representation while retaining the same fixed train-only gain/composition
augmentation for every objective variant.

Four objective variants were evaluated in a 2x2 factorial design crossing
scale-ordinal supervision and event-presence supervision. Each variant was
trained for ten epochs with seeds 7, 42, and 123 on the corrected dual-clean
dataset. Validation-selected global score thresholds targeted background false
positive rate (FPR) at or below 0.10. At those frozen thresholds, 11/12
checkpoints met point FPR on 425 canonical test background rows, but only 4/12
had Wilson 95% upper bounds at or below 0.10. A stricter 402-background,
content-disjoint sensitivity analysis gave 11/12 and 3/12 passes,
respectively. Every objective variant also contained at least one seed/class
cell with AP@0.5 at or below 0.01. Thus no variant was eligible.

Frozen-checkpoint analysis showed that correct-class, IoU-qualified candidates
were commonly present at a diagnostic score of 0.01: independent per-ground-
truth candidate coverage was 0.9569 overall and 0.9014 for 2 µm. Coverage fell
to 0.6310 overall and 0.0000 for 2 µm at the frozen global operating points.
However, validation-selected per-class thresholds rescued zero of twelve
checkpoints, and removing event-score multiplication rescued zero of six
event-objective checkpoints. Mean 2 µm AP remained between 0.000 and 0.002.
The final conclusion is therefore not that the detector failed to propose
events, nor that one threshold alone caused failure. Rather, physical-class
scores were not sufficiently separable, ranked, and calibrated across classes
and seeds to sustain localization-aware AP under background control. No P2
candidate was retained.

---

## 1. Place of P2 in the Wider Study

The wider project asks how particle events in one-dimensional flow-cytometry
signals can be represented, detected, and classified under practical resource
and false-alarm constraints. The project contains three complementary strands:

```mermaid
flowchart LR
    Q[Particle analysis from 1D signals]
    P1[P1: supervised detector benchmark<br/>architecture and hardware trade-offs]
    P2[P2: richer representation and objectives<br/>robust low-FPR detection]
    P3[P3: self-supervised and pretrained<br/>representation learning]
    S[Integrated study]

    Q --> P1
    Q --> P2
    Q --> P3
    P1 --> S
    P2 --> S
    P3 --> S
```

- **P1** supplies the broad supervised detector benchmark and the principal
  architecture/resource comparison.
- **P2** asks whether richer time-aligned inputs, ambiguous-label handling,
  event-aware objectives, and strict threshold calibration can produce a robust
  detector on the hard C1 data.
- **P3** studies learned and pretrained representations. Its event-crop probes
  are representation evidence, not full-trace detection evidence.

P2 must not be described as a CNN-versus-transformer experiment. Its final
detector is TCN+FCOS, and P2 changes the representation, label policy,
objectives, augmentation, and operating-point calibration. Consequently, a
P1/P2 difference cannot be attributed causally to architecture alone.

### P2's scientific contribution

P2 contributes a bounded negative result and a mechanism analysis:

- richer handcrafted channels did not justify their added complexity;
- event and ordinal auxiliary objectives did not produce stable class-aware
  gains;
- point FPR was usually below 0.10, but Wilson uncertainty remained a blocker
  for most checkpoints after correcting background identity;
- event sensitivity and physical-class detection were empirically distinct;
- the dominant limitation was unstable class-score separability and
  calibration, especially for the minority 2 µm class.

This is useful to the wider paper because it prevents a misleading conclusion
based only on aggregate event recall or unconstrained mAP.

---

## 2. Research Objective and Questions

### Primary objective

Determine whether one compact, time-localized detector can reliably identify
particle intervals and classify them as 2 µm, 4 µm, or 10 µm while
maintaining a prespecified false-positive rate on no-event windows.

### Final research questions

1. Do engineered Hilbert and local spectral channels improve enough over the
   raw signal to justify online computation?
2. Does explicit scale-ordinal supervision improve physical-size
   discrimination?
3. Does a global event-presence objective improve sensitivity without damaging
   class-aware ranking?
4. Do any gains remain stable across independent seeds and under validation-
   selected FPR control?
5. If the final candidates fail, is the failure due to data/evaluator defects,
   missing localization proposals, class confusion, threshold suppression, or
   unstable score calibration?

### Hypotheses and final status

| Hypothesis | Test | Final status |
|---|---|---|
| Multimodal channels add useful local information | Raw versus raw+Hilbert+STFT confirmation | Not supported strongly enough to justify complexity |
| Scale-ordinal loss improves ordered size classes | 2x2 objective factorial | Not supported; confidence interval spans zero |
| Event supervision improves usable detection | 2x2 objective factorial and event-head audit | Partially descriptive for event sensitivity, not class-aware detection |
| Background FPR uncertainty is a blocker | Canonical 425-row test and strict 402-background sensitivity | Supported for most cells: 8/12 canonical and 9/12 strict Wilson bounds exceed 0.10 |
| Events are not localized | Low-score frozen-checkpoint candidate audit | Rejected as a general explanation |
| One global threshold causes the class collapse | Validation-selected per-class recovery | Insufficient explanation; no checkpoint rescued |
| Event-score multiplication causes collapse | Raw-score recovery in applicable checkpoints | Exacerbating factor only; no checkpoint rescued |
| Class mapping/evaluator order is wrong | Gate-A identity and reconstruction audit | Rejected |
| Class-score ranking/calibration is unstable | AP collapse, recovery tests, score diagnostics, seed variation | Best-supported bounded explanation |

---

## 3. Detection Task

Each input is a one-dimensional signal of length 16,384 samples. The detector
must output zero or more intervals:

```text
(physical class, confidence score, left boundary, right boundary)
```

The three evaluated physical classes are 2 µm, 4 µm, and 10 µm. A fourth
source label, `unclear`, marks a real event whose particle-size class is not
reliable enough for supervised classification.

### Localization and classification are separate requirements

A prediction is a correct physical-class detection only if:

1. its temporal interval overlaps a ground-truth interval sufficiently, using
   intersection over union (IoU); and
2. its predicted physical class is correct.

At IoU threshold 0.5, an interval prediction is localization-correct when:

```text
IoU = intersection_length / union_length >= 0.5
```

A model can therefore detect that *something happened* while failing to
identify the particle size. This distinction is central to P2.

<details>
<summary><strong>Pedagogical note: detection, segmentation, and classification</strong></summary>

Classification assigns one label to an entire sample. Detection predicts one
or more labeled intervals. Segmentation predicts a label at each temporal
sample. P2 uses interval detection because events have temporal extent and a
trace can contain multiple events. The project name uses "segmentation" in a
broad sense, but the final P2 model and metrics are detection-based.

</details>

---

## 4. Dataset and Label Policy

### Registered source

The final dataset is:

```text
particles2snr-f-dual-clean-c1-yolo-4class@v1
```

Signals contain 16,384 samples acquired at 2 MHz, corresponding to 8.192 ms per
window. Registered preprocessing applies a fourth-order 7-80 kHz band-pass
filter and replaces saturated regions according to the source policy. Source
annotation generation retains passage times of 0.07-0.65 ms and final interval
widths of 0.08-1.5 ms. Events with source SNR below -10 dB receive the
`unclear` label. `C1` and `dual-clean` are frozen provenance identifiers for
this data-generation branch, not factors varied inside the final P2 factorial.

The registered particle source contains 2,888 traces:

| Split | Files | 2 µm events | 4 µm events | 10 µm events | `unclear` events |
|---|---:|---:|---:|---:|---:|
| Train | 1,848 | 150 | 973 | 149 | 60 |
| Validation | 462 | 49 | 248 | 42 | 9 |
| Test | 578 | 60 | 279 | 44 | 18 |

The class distribution is strongly imbalanced. In the training set, 4 µm
events outnumber either 2 µm or 10 µm events by more than six to one. This
does not prove that imbalance caused the collapse, but it makes minority-class
stability an essential acceptance criterion.

The detector cache additionally contains 305 explicit recorded-noise traces.
Its actual loader populations are:

| Split | Particle source rows | Explicit noise rows | Deterministic augmented rows | Loader rows |
|---|---:|---:|---:|---:|
| Train | 1,848 | 206 | 2,054 | 4,108 |
| Validation | 462 | 44 | 0 | 506 |
| Test | 578 | 55 | 0 | 633 |

Thus 2,888 is the particle-source count, not the detector-cache or loader
count. Of the 633 test rows, 208 contain at least one event and 425 contain no
event. The no-event population comprises 370 unlabeled particle-source windows
and 55 explicit noise rows. Seven of the 208 event rows contain only `unclear`
events and therefore contribute to event-presence, but not known-class, metrics.

### Ambiguous-label contract

`unclear` is handled as follows:

- its interval remains a localization and event-presence target;
- it is mapped to class ID `-1` in the loaded P2 target;
- its classification weight is zero;
- it is excluded from known-class mAP;
- it is included in class-agnostic event evaluation.

```mermaid
flowchart TD
    L[Source interval label]
    K{Known physical class?}
    C[Class target: 2 µm, 4 µm, or 10 µm<br/>Localization target retained<br/>Classification weight 1]
    U[Class ID -1<br/>Localization target retained<br/>Classification weight 0]
    L --> K
    K -->|yes| C
    K -->|unclear| U
```

This policy avoids teaching the classifier that uncertainty is a fourth
physical particle type while preserving evidence that an event occurred.

### Background data

Threshold selection used the 334 no-event validation rows. Final background
testing uses two explicitly different estimands:

- **canonical row analysis:** all 425 no-event test rows;
- **strict content-disjoint sensitivity:** one row per raw-signal SHA-256,
  excluding content seen in training or validation, leaving 402 backgrounds.

The former preserves the frozen dataset contract. The latter addresses 22 test
noise rows whose contents also occur in training or validation and one duplicate
content pair within test. The historical 305-row stress manifest is not an
external population: it resolves to the complete cache noise pool (206 train,
44 validation, 55 test) and contains only 247 unique byte contents. It is
withdrawn from all inferential claims.

### Identity audit

A post-study label audit matched all 2,888 unaugmented particle cache labels to their
registered source labels. Ten events per source class, including `unclear`,
were traced through source labels, cached labels, and loaded targets. All 40
traces passed. The twelve checkpoints reconstructed strictly and all used the
class order 2 µm, 4 µm, 10 µm.

The subsequent content-identity audit hashed every unaugmented raw source. All
cross-split exact duplicates were explicit noise rows; no event-containing
particle trace was duplicated across splits. Future use of an external manifest
now fails before inference if any raw content overlaps the cache.

![P2 data, augmentation, and final representation](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/schemas/schema_01_data_and_representation.png)

**Schema caption:** **P2 data and representation path.** The source-identity
split precedes all cache generation. Gain/offset/drift and composition
augmentation are applied only to training signals; validation and test signals
remain unaugmented. The cache stores time-aligned candidate channels, while the
final factorial selects only the normalized raw channel. Known and `unclear`
events follow different classification weights but retain localization targets.

---

## 5. Representation Study

### Original multimodal hypothesis

The initial P2 design proposed twelve time-aligned channels. Unlike a global
FFT, these channels preserve temporal location so an interval detector can use
them.

```mermaid
flowchart LR
    X[Raw signal]
    R[Raw group<br/>signal<br/>robustly clipped signal]
    H[Hilbert group<br/>envelope<br/>log envelope<br/>envelope derivative]
    F[Local spectral group<br/>five STFT band energies<br/>spectral centroid<br/>spectral bandwidth]
    T[Aligned tensor<br/>channels x 16384]

    X --> R
    X --> H
    X --> F
    R --> T
    H --> T
    F --> T
```

The intended roles were:

- **raw signal:** preserve the complete measured waveform;
- **robust clipping:** reduce sensitivity to residual saturation or outliers;
- **Hilbert envelope:** expose local amplitude modulation and event shape;
- **envelope derivative:** emphasize event boundaries and transitions;
- **STFT band energy:** expose frequency content while retaining time;
- **spectral centroid/bandwidth:** summarize the local spectral distribution.

<details>
<summary><strong>Pedagogical note: Hilbert envelope and STFT</strong></summary>

The Hilbert transform constructs an analytic signal from a real waveform. The
magnitude of that analytic signal is an amplitude envelope, which can make the
slow event outline clearer than the rapidly oscillating carrier.

The short-time Fourier transform (STFT) divides the signal into overlapping
local frames and estimates their frequency content. Summing energy within
frequency bands creates time-aligned spectral channels. A whole-signal FFT
could reveal which frequencies are present but would discard where an event
occurred, making it unsuitable as the sole input to an interval detector [4].

</details>

### Representation is not augmentation

The final factorial used one input channel, but it did **not** use an
unaugmented training cache. The canonical cache retained the selected
gain/composition recipe as a train-only intervention:

- gain/offset/drift transform probability: 0.50;
- gain range: 0.7-1.4;
- offset standard-deviation fraction: 0.05;
- drift-amplitude fraction: 0.05;
- composition probability on eligible event-free particle windows: 0.80;
- composition blend fraction: 0.02;
- one deterministic augmented variant per training sample, cache seed 42;
- validation and test signals unaugmented.

Composition inserts an event snippet from the training donor pool into an
eligible no-label particle window; it is not applied to already labeled
particle traces. Of 2,054 deterministic augmented variants, 1,852 received at
least one transform and 163 received composition. A deterministic variant can
remain unchanged when no configured transform is applied.

The processing order was augmentation of the raw training signal, feature
computation, then train-split channel normalization applied consistently to all
splits. Thus **raw representation** means that the detector consumed only the
normalized raw-derived channel; it does not mean that training examples were
free of train-only augmentation. The earlier augmentation program failed to
promote augmentation as a sufficient solution, but its selected conservative
recipe remained fixed in the final cache for all objective variants.

### Controlled representation result

The corrected three-seed, ten-epoch comparison at target FPR 0.10 found the
following **conditional on both arms sharing scale-ordinal loss 0.1, event loss
0.5, and event-probability product scoring**:

| Representation | Mean mAP@0.5 | Event AP@0.5 | Event recall@0.5 | Mean test FPR | Online latency |
|---|---:|---:|---:|---:|---:|
| Raw | 0.2618 | 0.5539 | 0.6783 | 0.0729 | 14.924 ms |
| Raw + Hilbert + STFT | 0.2656 | 0.6092 | 0.6916 | 0.0925 | 16.923 ms |

The richer representation changed mean mAP by only +0.0038 and event recall by
+0.0133 while adding approximately 2.0 ms online latency. This was not enough
to justify the additional computation and representation complexity. The final
objective factorial therefore used the normalized raw channel only.

![Representation quality-latency trade-off](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/figures/figure_01_representation_tradeoff.png)

**Paper-ready caption:** **Figure 1. Confirmed input-representation quality and
online latency.** Points show three-seed mean known-class mAP@0.5 and vertical
bars show one standard deviation across seeds (`n=3`) at the target-FPR 0.10
policy. Both representation arms used scale-ordinal loss 0.1, event loss 0.5,
and product scoring. Latency is the median of 150 synchronized, batch-one online
measurements on an NVIDIA A30 (5th-95th percentiles: raw 13.86-17.15 ms;
multichannel 15.47-20.07 ms). Adding time-aligned Hilbert and STFT channels changed mean mAP by
+0.0038 while adding approximately 2.0 ms per signal; the simpler raw
representation was retained for the final objective factorial.

---

## 6. Final Model Architecture

### Core detector

The final model combines:

1. a parameter-scaled temporal convolutional network (TCN) backbone;
2. a one-dimensional feature pyramid network (FPN);
3. a one-dimensional FCOS detection head;
4. an optional sample-level event-presence head.

![Final P2 model architecture](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/schemas/schema_02_model_architecture.png)

**Schema caption:** **Final P2 model architecture.** The normalized raw signal
passes through the TCN backbone, one-dimensional feature pyramid, and FCOS
head. Class logits, interval distances, and centerness produce scored
intervals. Event-objective variants additionally pool class and centerness
outputs into a global event head whose probability multiplies interval scores
before thresholding and NMS.

<details>
<summary><strong>Editable Mermaid source for the architecture</strong></summary>

```mermaid
flowchart LR
    X[Normalized raw signal<br/>1 x 16384]
    T[TCN backbone<br/>dilated temporal residual features<br/>400,336 parameters]
    P[1D feature pyramid<br/>multiple temporal scales]
    F[FCOS-1D head at each scale]
    C[Class logits<br/>2 µm, 4 µm, 10 µm]
    B[Left/right distances]
    N[Centerness]
    D[Decode + NMS<br/>scored intervals]
    G[Per-level mean/max pooling<br/>class logits + centerness]
    E[Optional global event head<br/>event/no-event probability]

    X --> T --> P --> F
    F --> C --> D
    F --> B --> D
    F --> N --> D
    C --> G
    N --> G --> E --> D
```

</details>

The backbone contains 400,336 trainable parameters. The complete detector has
approximately 2.77 million trainable parameters because the nominal parameter
budget applies to the backbone, not the FPN, detection head, and optional
auxiliary head combined.

The scaled TCN has eight residual blocks with kernel size 3, dropout 0.1,
dilations `1,2,4,8,16,32,64,128`, and channel widths
`40,40,40,60,60,80,80,80`. It exposes three 256-channel feature levels at
strides 8, 16, and 32. The FPN uses 256-channel lateral and smoothing
convolutions. Separate FCOS classification and regression towers each contain
four 256-channel, kernel-3 convolution/GroupNorm/ReLU blocks; output layers
predict three class logits, two interval distances, and centerness.

### Why a TCN?

A TCN uses one-dimensional convolutions, usually with dilation and residual
connections, to enlarge its temporal receptive field without recurrent state.
It is suitable for long signals because it can combine local waveform detail
with broader temporal context and can be evaluated in parallel [1].

### Why an FPN?

Particle events have different durations. The FPN provides feature sequences
at multiple temporal resolutions. Fine levels preserve short-event detail,
while coarse levels offer larger receptive fields for long events [2].

### Why FCOS?

FCOS is anchor-free. At each temporal location and pyramid level, it predicts
class confidence, distances to the left and right interval boundaries, and a
centerness value [3]. This avoids manually defining a set of anchor intervals and
is naturally compatible with events of varying duration.

<details>
<summary><strong>Pedagogical note: centerness, decoding, and NMS</strong></summary>

Many temporal locations inside one event can predict nearly the same interval.
Centerness gives higher quality to locations near the center of a target and
helps reduce low-quality boundary predictions. Decoding converts predicted
left/right distances into intervals. Non-maximum suppression (NMS) then removes
highly overlapping duplicates, retaining the highest-scoring predictions.

The frozen root-cause audit distinguishes candidates before and after score
thresholding. This matters because an interval can be geometrically good yet
removed before metric evaluation if its score is too low.

</details>

### Optional event head

For event-objective variants, mean and maximum statistics from FCOS class and
centerness outputs at each pyramid level are concatenated. A layer-normalized
linear head predicts whether the entire sample contains any event.

During the final event-objective runs:

```text
training loss = detector loss + 0.5 * event-presence BCE loss
final interval score = detector interval score * event probability
```

The event head is global: it can say that a sample likely contains an event,
but it does not itself localize the event or determine its physical class.

---

## 7. Final Objective Factorial

The final controlled experiment crossed two binary factors:

- scale-ordinal loss absent or present (`lambda = 0.1`);
- event-presence loss absent or present (`weight = 0.5`).

```mermaid
flowchart TD
    M[Fixed raw TCN+FPN+FCOS model]
    P[plain<br/>no scale loss<br/>no event loss]
    S[scale_only<br/>scale loss 0.1]
    E[event_only<br/>event loss 0.5<br/>product scoring]
    SE[scale_event<br/>both objectives<br/>product scoring]
    R[Seeds 7, 42, 123<br/>10 epochs each]

    M --> P
    M --> S
    M --> E
    M --> SE
    P --> R
    S --> R
    E --> R
    SE --> R
```

| Variant | Scale-ordinal objective | Event objective | Event score mode |
|---|---:|---:|---|
| `plain` | 0 | 0 | none |
| `scale_only` | 0.1 | 0 | none |
| `event_only` | 0 | 0.5 | product |
| `scale_event` | 0.1 | 0.5 | product |

### Scale-ordinal rationale

The particle classes have a physical order: `2 µm < 4 µm < 10 µm`. Standard
categorical classification treats every wrong class as simply wrong. The
ordinal objective was intended to add information about the ordered size
relationship and discourage physically distant confusions.

### Factorial rationale

A factorial design estimates each objective's effect both with and without the
other objective. This is more informative than comparing only one complex
model to one baseline because it can expose interaction: an objective might be
helpful alone but harmful in combination.

---

## 8. Training, Calibration, and Decision Protocol

### Fixed training protocol

- representation: normalized raw channel;
- cache: train-only gain/composition augmentation, unaugmented validation/test;
- detector: TCN + 1D FPN + FCOS;
- epochs: 10;
- seeds: 7, 42, 123;
- optimizer: AdamW, learning rate `2e-3`, weight decay `1e-4`;
- batch size: 16; gradient clipping norm: 1.0;
- loss weights: classification 0.5, interval regression 1.0, centerness 1.0;
- background sampling weight: 2.0;
- final backbone stride: 32;
- FCOS regression ranges: `[0,1024)`, `[1024,1536)`, `[1536,infinity)` samples;
- calibration decode: raw floor 0.01, top 200 candidates per pyramid level,
  maximum 100 predictions per signal, per-class NMS IoU 0.5;
- objective variants: four factorial cells;
- threshold selection: validation data only;
- standard quality evaluation: canonical test split;
- background evaluation: 425 canonical test rows plus a separate 402-background
  content-disjoint sensitivity analysis.

Scale-ordinal variants used objective weight 0.1, margin 0.5, and physical-class
weights `1,1,2`. Event-objective variants used binary-cross-entropy weight 0.5
and product scoring. The best checkpoint in each run was selected by validation
mAP@0.5 before calibrated threshold selection. Training ran on an NVIDIA A30
MIG 1g.6gb partition and took 1,102-1,112 seconds per run (mean 1,107 seconds).

Ten epochs were retained because this was the predeclared internal comparison
budget used for all cells. The goal was controlled comparison, not unbounded
convergence tuning. Nine factorial checkpoints were newly trained. The three
`scale_event` checkpoints were copied from the immediately preceding corrected
representation comparison only after complete run/configuration/checkpoint
fingerprint equivalence was verified. Five-seed confirmation was conditional
on a candidate passing Gate 2; none did.

### Compact reproducibility specification

| Component | Frozen specification |
|---|---|
| TCN/FPN/head | Eight TCN residual blocks; dilations 1-128; channels 40/60/80; FPN strides 8/16/32 and width 256; four-layer 256-wide FCOS towers |
| Detection loss | Sigmoid focal loss `alpha=0.25`, `gamma=2.0`; class/bbox/centerness weights 0.5/1/1 |
| Optimization | AdamW, fixed learning rate `2e-3`, weight decay `1e-4`, no scheduler, standard PyTorch precision, default module initialization, gradient norm 1.0 |
| Decode | Pre-threshold floor 0.01; top 200 per level; maximum 100 per signal; class-wise NMS IoU 0.5 |
| Threshold grid | `0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.10,0.15,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90` |
| Threshold choice | Among validation-feasible thresholds, maximize event recall, then event AP, then known-class mAP; ties retain grid order |
| AP | Predictions are first filtered at the operating threshold, then evaluated with one-to-one IoU matching and VOC-2010 all-points AP integration |
| Latency | NVIDIA A30, CUDA, batch 1, 150 measured online rows per arm, synchronized stages; medians reported with 5th-95th percentiles |

Frozen source revision and exact run manifests are recorded in the corrected
artifact. The implementation uses PyTorch and NumPy versions from the workspace
lock/environment snapshot; these must accompany an archival release rather than
being inferred from this prose.

### Calibration loop

![Final experiment and decision loop](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/schemas/schema_03_experiment_and_decision_loop.png)

**Schema caption:** **Final experiment, calibration, and decision loop.** Four
objective variants were evaluated over three seeds. Thresholds were selected
on validation data only. Canonical test quality, 425-row background control,
and the 402-background content-disjoint sensitivity jointly informed the
eligibility audit. Failure of class stability
stopped five-seed confirmation; all later mechanism tests used frozen
checkpoints and did not alter the primary decision.

<details>
<summary><strong>Editable Mermaid source for the decision loop</strong></summary>

```mermaid
flowchart LR
    TR[Train split<br/>fit model]
    V[Validation split<br/>select score threshold]
    G{Background FPR target<br/>and quality gate}
    T[Test split<br/>estimate detection quality]
    B[425 canonical background rows<br/>402 content-disjoint sensitivity<br/>estimate FPR + Wilson bound]
    D{All seeds and classes<br/>eligible?}
    C[Five-seed confirmation]
    X[Reject and diagnose<br/>frozen checkpoints only]

    TR --> V --> G
    G --> T
    G --> B
    T --> D
    B --> D
    D -->|yes| C
    D -->|no| X
```

</details>

### Eligibility rule

A candidate had to satisfy all of the following across seeds:

- point background FPR at or below 0.10;
- Wilson 95% upper confidence bound at or below 0.10;
- no known-class AP@0.5 cell at or below 0.01;
- complete protocol and provenance evidence;
- sufficiently stable quality to justify confirmation.

This is deliberately stricter than choosing the largest mean mAP. A model that
performs well on average but completely loses one physical class in one seed
is not a reliable multiclass detector.

---

## 9. Metrics and Statistical Interpretation

### Known-class AP and mAP

Average precision (AP) summarizes the precision-recall curve for one class as
the score threshold varies. A prediction must have the correct class and meet
the IoU criterion. Known-class mAP is the mean AP over 2 µm, 4 µm, and
10 µm [6].

<details>
<summary><strong>Pedagogical note: why AP is not accuracy</strong></summary>

Detection produces a ranked set of intervals rather than one label per sample.
AP evaluates both ranking and matching. High-scoring false intervals hurt
precision; missed ground truths hurt recall; duplicate predictions cannot all
claim the same event. This one-to-one matching is why simply finding a
low-score candidate near every event does not guarantee high AP.

</details>

### Event AP and event recall

For class-agnostic event metrics, all known and `unclear` intervals are treated
as one event class. These metrics answer whether the detector found an event,
not whether it recovered the physical particle size.

### Background FPR

P2 defines sample-level background FPR as:

```text
number of no-event samples with at least one retained prediction
---------------------------------------------------------------
                 number of no-event samples
```

The Wilson upper bound quantifies uncertainty around this binomial proportion
[5].
Requiring both the point estimate and its upper bound to pass prevents a small
background sample from creating false confidence.

Wilson coverage assumes independent Bernoulli observations. The canonical
425-row estimate follows the frozen dataset row contract but contains one
within-test duplicate content pair and 22 exact noise contents seen in training
or validation. The strict 402-background sensitivity removes those rows and is
therefore the cleaner uncertainty analysis. Neither population is external
deployment validation.

### Three-seed intervals

Objective effects were computed as paired seed-wise factorial contrasts with
95% t-intervals. With only three seeds these intervals are necessarily wide.
They can reject claims of a clear stable gain when they span zero, but they do
not precisely estimate small effects. The same test split was also reused
across historical screening, representation confirmation, factorial reporting,
and post-hoc diagnosis. Intervals are therefore descriptive internal
uncertainty summaries, not untouched confirmatory inference.

### Candidate coverage

The post-hoc root-cause audit asks, independently for each ground-truth event,
whether any correct-class prediction overlaps at IoU >= 0.5 above a specified
score. This is called **candidate coverage**, not recall.

It is diagnostically useful but optimistic because the same prediction may be
associated independently with more than one overlapping ground truth. The
recovery AP tables, not candidate coverage, enforce one-to-one metric matching.

---

## 10. Experiment Chronology

P2 was narrowed through a sequence of controlled failures rather than one final
run. The chronology matters because it explains why apparently plausible paths
were not continued.

| Stage | Idea | What happened | Decision |
|---|---|---|---|
| Initial pipeline | Multimodal channels + TCN/FCOS + masked `unclear` | End-to-end path and label policy worked, but quality/FPR trade-offs remained | Continue controlled ablations |
| Augmentation screen | Gain, noise, composition, duration, frequency, combined transforms | Several transforms raised sensitivity, usually with higher background FPR or seed instability | Reject broad augmentation search |
| Fixed-FPR augmentation gate | Promote `gain_composition_strong` | Failed hard-C1 mAP, event recall, and representation-delta gates | Do not promote |
| Recovery screen | Event-score modes, duration thresholds, sampling, mild stretching | No stable joint gain in mAP, recall, long-event quality, and FPR | Reject threshold/augmentation rescue |
| FCOS assignment audit | Test whether long events receive insufficient positives | No event lacked candidate or assigned positive locations; range changes regressed recall | Reject assignment-starvation hypothesis |
| Range/long-box screen | Change FCOS ranges and long-box loss | Small mean mAP changes, worse recall/very-long mAP, large seed variation | Reject |
| Decode/NMS sweeps | Increase top-k or alter post-processing | No large quality unlock | Stop decode search |
| Class disambiguation | Class weights and auxiliary class/ordinal supervision | No conclusive stable minority-class gain | Retain only factorially controlled objectives |
| Representation confirmation | Raw versus raw+Hilbert+STFT | +0.0038 mAP for richer input at about +2.0 ms | Choose raw for simplicity |
| Final objective factorial | Plain, scale, event, scale+event across three seeds | Every variant had class collapse; all known-class mAP effect intervals crossed zero | Gate-2 rejection |
| First Gate-A audit | Verify labels, class order, checkpoints, and stress loading | Fixed path resolution but did not test identity; incorrectly treated the cache noise pool as external | Superseded by content-identity audit |
| Publication identity audit | Hash cache train/validation/test and stress content | All 305 stress rows overlap the cache; canonical Wilson passes only 4/12 cells | Withdraw external claim; preserve no-candidate rejection |
| Frozen root-cause audit | Decompose failures before thresholding | Correct low-score candidates commonly existed | Test actual recovery policies |
| Recovery policies | Per-class validation thresholds and raw event-objective scoring | 0/12 and 0/6 checkpoints rescued | Reject threshold-only explanation and freeze study |

### Historical augmentation result

The strongest short-screen augmentation, `gain_composition_strong`, appeared
promising at FPR <= 0.05, with mAP 0.614 versus 0.384 for its screen baseline.
At the full evidence gate, however, it reached mAP 0.576 against a required
0.74, event recall 0.751 against a required 0.85, and a full-minus-raw mAP
delta of 0.034 against a required 0.05. The correct interpretation is that the
screen authorized a stronger test, not that the augmentation worked.

![Historical augmentation fixed-FPR screen](augmentation_postmortem_assets/stage3_fixed_fpr_metrics.png)

**Supplementary caption:** **Figure S5. Fixed-FPR augmentation screen.** Several
train-only perturbations improved short-screen sensitivity, but only the
gain-plus-composition candidate justified a full evidence gate. That candidate
subsequently failed the prespecified quality and recall criteria, illustrating
why screening results were not treated as final evidence.

---

## 11. Final Results

### 11.1 No objective variant was eligible

| Variant | Mean mAP@0.5 | 95% half-width | Mean event recall@0.5 | Max canonical FPR | Max canonical Wilson95 | Eligible? |
|---|---:|---:|---:|---:|---:|---|
| `plain` | 0.302 | 0.237 | 0.601 | 0.089 | 0.120 | No: class collapse; Wilson |
| `scale_only` | 0.259 | 0.120 | 0.568 | 0.101 | 0.134 | No: class collapse; point FPR; Wilson |
| `event_only` | 0.276 | 0.141 | 0.677 | 0.078 | 0.107 | No: class collapse; Wilson |
| `scale_event` | 0.262 | 0.091 | 0.678 | 0.080 | 0.110 | No: class collapse; Wilson |

`plain` had the largest mean known-class mAP, while event-objective variants
had higher descriptive event recall. Neither observation supports model
selection: uncertainty was wide, every paired **known-class mAP** effect
interval spanned zero, and every variant failed class stability. A historical
background-FPR contrast excluded zero, but that metric is not interpreted
because its population was affected by the identity defect.

![Final objective factorial and paired effects](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/figures/figure_02_objective_factorial.png)

**Paper-ready caption:** **Figure 2. Final objective-factorial quality and paired
effects.** **A,** Seed-level known-class mAP@0.5 with three-seed means and 95%
t-intervals. **B,** Paired known-class mAP factorial contrasts with 95%
t-intervals. Every displayed interval includes zero, and every variant fails
the class-stability gate. These three-seed intervals are descriptive internal
summaries rather than formal confirmatory inference.

### 11.2 Physical-class collapse was systematic

Every variant contained at least one seed/class AP cell at or below 0.01. Mean
2 µm AP was effectively zero for all variants. The majority 4 µm class was
detected much more reliably, while 10 µm was intermediate and unstable.

![Per-class seed stability](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/figures/figure_03_class_stability.png)

**Paper-ready caption:** **Figure 3. Per-class AP@0.5 across objective variants
and seeds.** Each colored marker is one frozen checkpoint, marker shape denotes
seed, and horizontal bars show three-seed means. The 2 µm class collapses in
every variant, whereas the majority 4 µm class remains substantially stronger
and 10 µm is unstable. Pooled supports across checkpoints are 720, 3,348, and
528 ground-truth/checkpoint rows for 2 µm, 4 µm, and 10 µm, respectively.

### 11.3 Background control did not pass uniformly

The original stress report first omitted its 305-row manifest because historical
paths did not resolve. A first correction loaded those rows but failed to test
their identity. The publication audit then established that all 305 are the
same noise pool already present in cache train/validation/test. The external
claim and 730-row denominator are therefore withdrawn.

On the 425 canonical test rows, point FPR ranges from 0.0376 to 0.1012 and
Wilson 95% upper bounds from 0.0603 to 0.1335. Eleven of twelve cells pass the
point gate, but only four pass the Wilson-upper gate. The 402-background strict
sensitivity gives point FPR 0.0398-0.1070 and Wilson upper bounds
0.0637-0.1410; eleven and three cells pass, respectively. Background
uncertainty is therefore an additional blocker, although class collapse alone
already rejects every variant.

![Corrected FPR and Wilson bounds](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/figures/figure_04_background_control.png)

**Paper-ready caption:** **Figure 4. Background false-positive control for all
twelve frozen checkpoints.** Filled markers and solid intervals show point FPR
and Wilson 95% upper bounds over 425 canonical test rows. Hollow markers and
dotted intervals show the 402-background content-disjoint sensitivity. Marker
shape denotes seed. Eleven cells pass point FPR in each analysis, while only
four canonical and three strict intervals pass the 0.10 upper-bound gate.

The historical standard-versus-"external" score-distribution panel is
withdrawn because its groups are not independent populations. Any replacement
must show canonical versus content-disjoint sensitivity and treat repeated
checkpoint measurements of the same sample as correlated descriptive rows.

### 11.4 Event detection did not imply class-aware detection

At the frozen operating points, 2,982 known-class events had an IoU >= 0.5
prediction of any class, while 2,900 had a correct-class match, an aggregate
gap of 82 across checkpoint-event rows. This gap alone understates the class
problem because score ranking and duplicate matching also affect AP.

Variant means show the same separation descriptively: the event-objective
variants reach mean event recall of 0.677-0.678 while known-class mAP remains
0.262-0.276. No separate aggregate scatter is used because four variant means
would obscure the twelve-checkpoint unit of replication.

### 11.5 Low-score candidates were common

Across twelve checkpoints, the audit reconciled 4,596 known-class event rows.
Independent per-ground-truth correct-class candidate coverage was:

| Scope | Score >= 0.01 | Frozen operating threshold |
|---|---:|---:|
| All known classes | 0.9569 | 0.6310 |
| 2 µm | 0.9014 | 0.0000 |

Among 1,696 event failures at frozen thresholds, 1,418 (83.6%) were assigned to
`below_threshold_correct_candidate`. This mechanism dominated all 15 zero-AP
run/class cells.

![Frozen-checkpoint root-cause analysis](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/figures/figure_05_root_cause.png)

**Paper-ready caption:** **Figure 5. Post-hoc frozen-checkpoint root-cause analysis.**
**A,** Independent correct-class candidate coverage at score 0.01 and at each
checkpoint's frozen operating threshold; denominators are pooled
ground-truth/checkpoint rows. **B,** Failure composition within each physical
class, excluding correct matches. Below-threshold correct-class candidates
dominate, but validation-selected recovery policies rescue no checkpoint.
Candidate coverage is diagnostic and is not metric-equivalent recall.

### 11.6 Threshold suppression was real but not a sufficient explanation

The candidate audit motivated a direct intervention test. One score threshold
per class was selected on validation data under the same canonical point-FPR
constraint, then evaluated on test data with normal one-to-one metric matching.

| Policy | Applicable checkpoints | Checkpoints rescued | Mean 2 µm AP |
|---|---:|---:|---:|
| Validation-selected per-class product thresholds | 12 | 0 | 0.000-0.002 by variant |
| Validation-selected per-class raw scores | 6 event-objective checkpoints | 0 | 0.000 |

Per-class thresholds could increase event recall in some variants, but every
variant retained at least one collapsed seed/class cell. Candidate availability
at a low floor therefore did not translate into stable ranked AP under metric
matching and background control.

Correct-versus-competing score distributions remain a descriptive post-hoc
diagnostic. Their 4,596 rows repeat test events across checkpoints and are not
independent observations; the metric-equivalent recovery experiment above,
not a pooled distribution, supports the conclusion.

### 11.7 Event-product scoring exacerbated suppression but was not the cause

For event-objective variants, disabling multiplication by the global event
probability recovered 304 correct matches diagnostically at frozen thresholds.
However:

- class collapse also occurred in `plain` and `scale_only`, which never used
  event-product scoring;
- validation-selected raw-score evaluation rescued 0/6 applicable
  checkpoints;
- mean raw-score 2 µm AP remained 0.000.

Thus product scoring worsened suppression in some cells but cannot be the
shared root cause.

### 11.8 The event head learned useful but insufficient information

Across the six event-objective checkpoints, sample-level event-head AUROC
ranges from 0.844 to 0.864 over all 208 event-containing test rows and 425
canonical backgrounds. The 402-background strict sensitivity ranges from
0.841 to 0.857. The head therefore learned useful internal event/background
discrimination. It did not solve interval localization and physical-class
ranking.

![Event-head sample-level AUROC](../../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/figures/figure_s01_event_head_auroc.png)

**Supplementary caption:** **Figure S1. Sample-level event-head discrimination
in the six event-objective checkpoints.** Filled markers show one seed over 208
event-containing test samples, including seven unclear-only rows, versus 425
canonical background rows; hollow markers use the same positives versus 402
content-disjoint backgrounds. Horizontal bars show canonical variant means.
This repeatedly used internal test-set diagnostic is not localization-aware
physical-class detection or external validation.

### 11.9 Representative outcomes

The historical six-panel montage is withdrawn because its purported external
false-positive panel was a training background and its annotations were too
small at publication size. Individual deterministic success, threshold-miss,
class-confusion, localization-failure, and no-prediction panels remain valid
internal illustrations, but no qualitative background panel is promoted.

---

## 12. What Worked, What Failed, and Why

### What worked

1. **The data and target pipeline became auditable.** The final source, cache,
   ambiguous-label policy, class order, and checkpoint reconstruction passed
   explicit identity checks.
2. **The detector learned the majority 4 µm class.** Mean AP was approximately
   0.62-0.73 depending on objective variant, showing that the end-to-end
   detector was functional rather than globally broken.
3. **Background identity is now fail closed.** Point FPR passed in 11/12 cells,
   but Wilson uncertainty remained above 0.10 in 8/12 canonical and 9/12 strict
   cells.
4. **The model learned event information.** Event-objective variants showed
   moderate event recall and global event-head AUROC of 0.844-0.864 on the
   canonical internal population.
5. **The raw representation was the pertinent simple choice.** It retained
   nearly all confirmed known-class mAP at lower latency and lower explanatory
   complexity than engineered channels.
6. **The stopping protocol worked.** It prevented five-seed confirmation and
   rescue tuning after no candidate met the predefined eligibility rule.

### What failed

1. **Multimodal handcrafted features failed the utility test.** Their small
   confirmed quality change did not compensate for online latency and added
   complexity.
2. **Broad augmentation failed robust promotion.** Sensitivity gains often
   increased background false positives or disappeared at fixed FPR.
3. **Long-event assignment modifications failed.** The audit found adequate
   FCOS positives; changed ranges and long-box weighting regressed recall and
   very-long mAP.
4. **Scale-ordinal supervision failed to stabilize physical classes.** Its
   paired effect interval crossed zero and class collapse remained.
5. **Event supervision failed to convert event awareness into class-aware AP.**
   Descriptive event recall increased, but known-class quality remained
   unstable.
6. **Global thresholding suppressed minority candidates.** This was a genuine
   observed mechanism, particularly for 2 µm.
7. **Per-class thresholds and raw scoring failed as remedies.** Their failure
   shows that candidate suppression was not the whole causal story.

### Best-supported explanation

The final evidence supports this bounded chain:

```mermaid
flowchart LR
    A[Correct-class localized candidates<br/>often exist at low score]
    B[Scores overlap with competing and<br/>background detections]
    C[Validation calibration raises<br/>operating thresholds]
    D[Minority-class candidates are<br/>strongly suppressed]
    E[Per-class and raw-score policies<br/>still fail metric AP]
    F[Class-score ranking/calibration is<br/>not separable and stable across seeds]

    A --> B --> C --> D --> E --> F
```

This conclusion is deliberately narrower than saying that the architecture
family cannot solve the task. It applies to this dataset, representation,
label policy, detector, objective set, training budget, and three-seed protocol.

---

## 13. Final Scientific Decision

No P2 candidate is retained.

The formal disposition is:

```text
reject_no_eligible_candidate_at_gate2
```

The `plain` variant had the highest descriptive mean mAP, and event-objective
variants had higher descriptive event recall, but neither is a valid winner.
Every variant failed the prespecified class-stability requirement. The
five-seed confirmation was therefore not authorized, and further tuning would
have changed a closed internally predeclared study into post-hoc model search.

### Definitive conclusion

Under the corrected dual-clean dataset, raw TCN+FPN+FCOS detector, ten-epoch
three-seed protocol, and validation-selected FPR control, localized particle
candidates were commonly generated but physical-class scores were not
sufficiently separable, ranked, and calibrated to yield stable known-class AP.
The failure was strongest for 2 µm. Neither scale-ordinal supervision,
event-presence supervision, per-class threshold calibration, nor removal of
event-score multiplication resolved the collapse. P2 therefore provides a
negative result with an identified model-output mechanism rather than a
successful detector candidate.

---

## 14. Integration into the Wider Manuscript

### Recommended role of P2

P2 should be presented as the study's **robust detection and failure-analysis
branch**, not as the overall winner and not as a transformer branch. Its main
value is to show what changes when false positives, class stability, and
ambiguous labels are treated as first-class scientific constraints.

### Claims that can be made

- A richer detection pipeline can retain moderate class-agnostic event
  sensitivity, but this experiment did not establish universal high-confidence
  background control.
- Operational FPR calibration changes how detector results should be read.
- Event sensitivity does not imply reliable physical-size classification.
- Engineered Hilbert/STFT channels did not offer a compelling quality-latency
  trade-off in the controlled P2 comparison.
- Auxiliary scale and event objectives did not yield stable known-class gains.
- Frozen-checkpoint analysis localized the final failure to class-score
  separability/ranking/calibration rather than a complete absence of proposals.

### Claims that must not be made

- P2 outperforms P1 in an architecture-controlled experiment.
- Transformers are better or worse than CNNs based on P2.
- Spectral information is generally useless.
- TCN or FCOS architectures cannot solve particle detection.
- Candidate coverage of 0.9569 is detector recall or AP.
- The global threshold alone caused the class collapse.
- Event-head AUROC is localization performance.

### Suggested paper narrative

1. Introduce P1 as the broad supervised detector and hardware benchmark.
2. Motivate P2 from two unresolved deployment issues: ambiguous events and
   false positives on no-event signals.
3. Show the P2 representation ablation and retain raw input on
   quality-latency grounds.
4. Present the final 2x2 objective factorial and corrected FPR gate.
5. Show per-class collapse, emphasizing that 4 µm performance masks 2 µm
   failure.
6. Use the frozen-checkpoint audit to explain why event sensitivity did not
   become robust physical-class detection.
7. Position P3 separately as representation/pretraining evidence unless a
   full-trace detector integration is available.
8. Conclude that robust low-FPR detection requires jointly stable localization,
   class ranking, and calibration, not only richer inputs or event objectives.

### Cross-project comparison boundary

The controlled comparison is complete in
[`PARTICLE_DETECTION_PIPELINE_COMPARISON.md`](../../docs/manuscript/PARTICLE_DETECTION_PIPELINE_COMPARISON.md).
It aligns canonical annotations, three seeds, calibration policy, target FPR
0.10, detector metrics, and A30 MIG latency. Its corrected P2 raw and
raw+Hilbert+STFT rows are benchmark evidence, not selected P2 candidates. The
P2 objective factorial and Gate-2 class-collapse rejection remain governed by
this report. The comparison also does not support a CNN-versus-transformer
claim because pretraining, capacity, detection head, and optimization differ.

---

## 15. Paper-Ready Methods Draft

The P2 study evaluated one-dimensional particle-event detection on a registered
corrected dual-clean particle source comprising 2,888 traces split into 1,848
training, 462 validation, and 578 test traces. The detector cache additionally
included 305 explicit recorded-noise traces (206/44/55 by split) and 2,054
deterministic training variants, yielding loaders of 4,108/506/633 rows. Source labels included
2 µm, 4 µm, 10 µm, and `unclear`. The first three labels were physical-class
targets. `unclear` intervals retained localization and event-presence
supervision but were mapped to class ID -1 with zero classification weight. A
post-study label audit matched all 2,888 unaugmented particle cache labels to
source labels and traced ten events per source class through the loaded
representation. Test data contained 208 event rows, including seven
unclear-only rows, and 425 no-event rows comprising 370 unlabeled particle
windows and 55 explicit noise rows.

The final representation used one normalized raw-derived channel. The
canonical cache nevertheless retained train-only gain/offset/drift and
composition augmentation, with one deterministic augmented variant per
unaugmented training row; validation and test signals were not augmented. Of
2,054 variants, 1,852 received at least one transform and 163 eligible no-label
particle windows received event-snippet composition. Augmentation
was applied to the raw training signal before feature computation, followed by
train-split channel normalization shared across splits. A preceding three-seed
controlled comparison evaluated raw input against time-aligned raw,
Hilbert-envelope, and short-time spectral channels while both arms used
scale-ordinal loss 0.1, event loss 0.5, and product scoring. The richer representation
changed mean mAP@0.5 by +0.0038 and event recall by +0.0133 while increasing
optimized online latency by approximately 2.0 ms, and was therefore not
retained. The detector combined a parameter-scaled temporal convolutional
backbone with eight dilated residual blocks (kernel 3; dilations 1-128;
channels 40-80), a 256-channel one-dimensional feature pyramid at strides
8/16/32, and four-layer 256-wide FCOS classification/regression towers. The backbone
contained 400,336 trainable parameters; the complete detector contained
approximately 2.77 million parameters including the feature pyramid,
detection head, and optional auxiliary head.

The final experiment used a 2x2 factorial design crossing scale-ordinal
supervision and sample-level event-presence supervision. The four variants were
`plain`, `scale_only`, `event_only`, and `scale_event`. Event-objective variants
used auxiliary loss weight 0.5 and multiplied decoded interval scores by the
global event probability. Scale-ordinal variants used objective weight 0.1,
margin 0.5, and class weights `1,1,2`. Each variant was trained for ten epochs
with seeds 7, 42, and 123 using batch size 16, AdamW with learning rate `2e-3`
and weight decay `1e-4`, and gradient clipping norm 1.0. Classification,
interval-regression, and centerness loss weights were 0.5, 1.0, and 1.0,
respectively. Background samples received sampling weight 2.0. The FCOS
regression ranges were `[0,1024)`, `[1024,1536)`, and `[1536,infinity)` samples,
with final backbone stride 32. The best checkpoint was selected by validation
mAP@0.5. Training used an NVIDIA A30 MIG 1g.6gb partition and required
approximately 18.4 minutes per run.

Nine factorial checkpoints were newly trained. Three `scale_event`
checkpoints were reused from the preceding corrected representation comparison
after exact protocol-fingerprint and checkpoint reconstruction audits.

Score thresholds were selected using validation data only under a target
sample-level background FPR of 0.10 over the grid 0.01, 0.02, 0.03, 0.04,
0.05, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
and 0.90. Among feasible thresholds, ties were resolved by event recall, event
AP, then known-class mAP. Known-class quality was evaluated on the canonical
test split. Background FPR used all 425 canonical no-event test rows; a
content-hash sensitivity analysis removed train/validation overlap and
within-test duplicates, leaving 402 unique backgrounds. Calibration decoded
at a raw floor of 0.01, retained up to 200 candidates per pyramid level and
100 per signal, and used per-class NMS at IoU 0.5. Reported AP was computed
after operating-threshold filtering with VOC-2010 all-points integration.
Eligibility required both point FPR and the
Wilson 95% upper bound to be at most 0.10 for every seed, no known-class AP@0.5
cell at or below 0.01, complete protocol evidence, and stable quality.
Objective effects were estimated as paired seed-wise factorial contrasts with
95% t-intervals.

After Gate-2 rejection, frozen checkpoints were analyzed without retraining.
Ground-truth events were assigned mutually exclusive error categories based on
class, IoU, and score. Independent per-ground-truth candidate coverage was
reported only as a diagnostic. To test whether threshold suppression was a
sufficient mechanism, one threshold per class was selected on validation under
the same background-FPR constraint and evaluated on test using normal metric
matching. Event-objective checkpoints were additionally reevaluated using raw
class scores without event-probability multiplication. These post-hoc analyses
tested mechanisms and did not replace the predeclared internal operating policy.

---

## 16. Paper-Ready Results Draft

All twelve final factorial checkpoints and corrected background evaluations
completed. No objective variant was eligible. `plain` had the highest mean
known-class mAP@0.5 (0.302), but its three-seed 95% half-width was 0.237 and it
exhibited known-class collapse. Mean event recall increased from 0.601 for
`plain` to 0.677 for `event_only`, but every paired known-class mAP effect
interval spanned zero.

Every variant contained at least one seed/class AP@0.5 cell at or below 0.01.
On 425 canonical background rows, 11/12 cells met point FPR <=0.10 and 4/12
met the Wilson-upper criterion; point estimates ranged 0.0376-0.1012 and upper
bounds 0.0603-0.1335. On 402 content-disjoint backgrounds, 11/12 and 3/12
cells passed, respectively. The 305-row population formerly called external
was identical to the cache noise pool and was withdrawn.

Frozen-checkpoint analysis reconciled 4,596 known-class event rows. Independent
correct-class candidate coverage at IoU >= 0.5 was 0.9569 overall and 0.9014
for 2 µm at score 0.01, decreasing to 0.6310 and 0.0000, respectively, at the
frozen global operating points. Below-threshold correct-class candidates
accounted for 1,418 of 1,696 failures (83.6%) and dominated all 15 collapsed
run/class cells.

Validation-selected per-class product thresholds nevertheless rescued none of
the twelve checkpoints. Mean 2 µm AP remained between 0.000 and 0.002 by
variant. Removing event-probability multiplication rescued none of the six
event-objective checkpoints and produced mean 2 µm AP of 0.000. The global
event head retained descriptive sample-level event/background discrimination,
with AUROC from 0.844 to 0.864 on 208 event rows versus 425 canonical
backgrounds, but did not solve localization-aware
physical-class detection.

---

## 17. Paper-Ready Discussion Draft

P2 retained useful class-agnostic event sensitivity, but event detection did
not translate into reliable particle-size classification. The distinction is
important: aggregate recall can remain moderate when the detector recognizes
that a waveform contains an event but does not rank the correct physical class
reliably enough for AP. The strong 4 µm result and collapsed 2 µm result also
show why mean metrics alone are insufficient for an imbalanced multiclass
task.

Global FPR calibration materially suppressed low-scoring minority-class
candidates. However, suppression was not a sufficient causal explanation.
Correct-class, IoU-qualified candidates were common at a low diagnostic score,
yet validation-selected per-class thresholds did not recover stable AP under
one-to-one matching and background control. Removing event-score
multiplication also failed, including in checkpoints where the event head
showed useful sample-level discrimination. Together, these results identify
insufficient class-score separability, ranking, and calibration as the most
defensible bounded mechanism.

The representation comparison leads to a separate simplicity result.
Time-aligned Hilbert and spectral features were technically valid and increased
some event metrics, but their confirmed mAP change was small relative to their
online cost. Retaining raw input reduced both latency and the number of
explanatory factors in the final factorial. This result does not imply that
spectral information is generally unhelpful; it only rejects this engineered
feature stack as a compelling addition under the tested protocol.

P2 should therefore be interpreted as a controlled negative result rather than
an unsuccessful search to hide. It rules out several plausible low-cost
changes, demonstrates the importance of identity-aware background and
per-class gates, and narrows future work toward class-aware representation learning,
additional minority-class evidence, or explicitly calibrated class ranking.
Such work would constitute a new externally registered or internally
predeclared study rather than rescue tuning
within P2.

---

## 18. Limitations

1. Only three factorial seeds were authorized before Gate 2. Uncertainty
   intervals are wide, and small objective effects cannot be estimated
   precisely. Five-seed confirmation was skipped by rule because no candidate
   was eligible.
2. The three physical classes are imbalanced, with substantially more 4 µm
   events. The study diagnoses minority-class instability but does not isolate
   imbalance causally from intrinsic waveform overlap or limited sample size.
3. No genuinely external background population was available. The 305-row
   stress manifest duplicated the cache noise pool and is withdrawn.
4. The canonical test contains one within-test duplicate noise content and 22
   noise rows whose contents occur in training or validation. The 402-row
   sensitivity is content-disjoint, but neither analysis substitutes for
   external deployment validation.
5. Candidate coverage is assigned independently per ground truth and is not AP
   or metric-equivalent recall.
6. Per-class thresholding and raw-score evaluation are post-hoc mechanism tests,
   not corrected primary operating policies.
7. Reliable event-level SNR metadata was unavailable, so the study makes no
   SNR-stratified causal claim.
8. P1 and P2 are not architecture-controlled. P2 cannot support a causal
   CNN-versus-transformer conclusion or a general P2-over-P1 claim.
9. Representative panels are deterministic examples of quantified categories,
   not a sample from which category prevalence can be inferred.
10. The conclusions apply to this dataset, representation, detector,
    objectives, and training budget. They do not establish an impossibility
    result for FCOS, TCNs, spectral representations, or event supervision.
11. The test split was reused adaptively across historical screening,
    representation confirmation, factorial reporting, and post-hoc diagnosis;
    three-seed intervals are descriptive and do not provide untouched
    confirmatory inference.

---

## 19. Defense Notes and Likely Questions

### Why not simply lower the threshold for 2 µm?

Because threshold selection must transfer from validation to test while
respecting background FPR and one-to-one detection matching. The final audit
did exactly this with per-class validation thresholds. It rescued 0/12
checkpoints and left mean 2 µm AP at 0.000-0.002. A low threshold reveals that
candidates exist; it does not guarantee that they are ranked above false or
duplicate predictions.

### Why is 0.9569 candidate coverage not a successful result?

Coverage independently asks whether each ground truth has any nearby
correct-class candidate above 0.01. AP also asks whether candidates are ranked
well, whether false positives precede true positives, and whether predictions
match ground truths one-to-one. Coverage is an oracle-like diagnostic, not an
operating metric.

### Did the background gates pass?

No. Eleven of twelve checkpoints passed the canonical point-FPR gate, but only
four passed its Wilson-upper gate; the strict content-disjoint analysis gave
eleven and three passes. Independently, every objective variant lost at least
one class in at least one seed. Either failure is sufficient for rejection.

### Did the event head work?

It worked at its narrow internal sample-level task: event/background AUROC was
0.844-0.864 on 208 event rows versus 425 canonical backgrounds. It did not provide localized physical-class predictions. Product
scoring also suppressed some otherwise correct intervals. Thus it learned
useful information but did not solve the target detection task.

### Why choose raw input if richer features slightly improved mAP?

The confirmed difference was +0.0038 mAP, with +0.0133 event recall and about
+2.0 ms online latency. With only three seeds, no strong stable advantage, and
the objective of a simple research-ready final model, the richer stack did not
justify additional transforms, latency, storage, and causal complexity.

### Why not train for more epochs or tune more hyperparameters?

The final comparison fixed ten epochs across all factorial cells. More training
after seeing the failed gate would be a new intervention, not confirmation of
the predeclared internal experiment. No surviving candidate or training defect
provided a principled reason to spend a five-seed or longer-training budget.

### Was the negative result caused by a software defect?

The audit found two sequential evaluation defects: the stress rows were first
omitted, then loaded without content-identity checking and mislabeled as
external. Correcting identity worsened the FPR conclusion but did not change
class AP, training, checkpoint selection, or the no-candidate disposition. Source/cache labels,
target masking, class order, checkpoint reconstruction, and evaluation class
axes passed their audits. The final rejection is therefore not attributed to a
known implementation defect.

### Is class imbalance the proven root cause?

No. The majority 4 µm class is much better learned, and 2 µm is a minority
class, so imbalance is a plausible contributor. P2 did not run an adequately
controlled data-volume or resampling experiment that isolates imbalance from
waveform separability and score calibration. The defensible wording is
"consistent with limited minority-class separability and stability," not
"caused by imbalance."

---

## 20. Figure and Table Selection for Publication

### Main-text recommendation

Use at most four P2 figures in the main paper:

1. **Representation quality-latency trade-off** to justify the raw input.
2. **Objective factorial and paired effects** for the controlled intervention.
   Use the separate **per-class seed stability** figure if class collapse is a
   central main-text result; otherwise place it in the supplement.
3. **Identity-corrected FPR with Wilson intervals** to show why background
   uncertainty remains a blocker.
4. **Frozen-checkpoint root-cause analysis** to support the final mechanism.

Use revised individual qualitative panels only if they are legible at final
size. The historical montage and standard-versus-"external" score plot are
withdrawn. Event-head diagnostics belong in the supplement.

### Main-text table recommendation

Combine the following into one compact P2 result table:

- objective variant;
- mean known-class mAP@0.5 and 95% interval;
- event recall@0.5;
- maximum corrected background FPR and Wilson upper bound;
- minimum seed/class AP or class-collapse indicator;
- eligibility.

### Supplementary recommendation

- complete per-class AP by seed;
- paired factorial contrasts;
- canonical and content-disjoint background counts by checkpoint;
- error decomposition by run and class;
- per-class and raw-score recovery policies;
- event-head AUROC;
- augmentation and FCOS rejected-hypothesis chronology;
- deterministic representative examples.

### Publication formatting rules

- Define `AP`, `mAP`, `IoU`, `FPR`, `TCN`, `FPN`, `FCOS`, `STFT`, `NMS`, and
  `AUROC` at first use.
- Use 2 µm, 4 µm, and 10 µm in typeset text; code and artifact identifiers
  retain `2um`, `4um`, and `10um`.
- State whether variability is standard deviation, confidence interval, or
  interval half-width in every caption.
- Keep the target FPR and actual measured FPR in separate columns.
- State whether the denominator is 425 canonical rows or 402 content-disjoint
  backgrounds wherever FPR uncertainty is discussed.
- Label diagnostic panels and policies as post hoc.
- Do not place historical screen metrics in the same table as final factorial
  metrics without an explicit evidence-status column.
- Export plots to vector PDF or SVG when possible; retain PNG only for waveform
  montages or raster-heavy panels.
- Use consistent class colors across every paper figure.
- Replace run tags with readable variant/seed labels in the main paper.

---

## 21. Evidence and Reproducibility Map

### Authoritative documents

- Publication correction and unchanged disposition:
  `p2_writing_freeze_corrected_20260713/PUBLICATION_CORRECTION.md`
- Content-identity evidence:
  `p2_writing_freeze_corrected_20260713/identity_audit/`
- Corrected canonical/strict background table:
  `p2_writing_freeze_corrected_20260713/background_control_by_run.csv`
- Corrected paper tables and recovery analysis:
  `p2_writing_freeze_corrected_20260713/paper/tables/` and
  `p2_writing_freeze_corrected_20260713/final_analysis/`
- Corrected P2-only figures, schemas, captions, source hashes, and vector
  exports:
  `p2_manuscript_assets_corrected_20260713/`
- Frozen training manifests, checkpoints, and primary quality evidence:
  `p2_final_objective_factorial_e10/`
- Superseded 2026-07-12 analysis, retained only as an audit trail:
  `p2_writing_freeze_20260712/`

All paths above are relative to:

```text
artifacts/segmentation-at-any-hardware-cost/
```

### Evidence hierarchy

When documents disagree, use this order:

1. corrected 2026-07-13 publication freeze for identity, FPR, event-head, and
   recovery claims;
2. final objective factorial for training and primary class-quality results;
3. 2026-07-12 freeze only for unaffected historical context;
4. earlier screening artifacts only when explicitly labeled historical.

All external-background claims and the 730 denominator are superseded.

### Frozen integrity state

- frozen checkpoints were not changed or retrained;
- canonical-only inference completed for all twelve checkpoints;
- content identity is recorded per source row by SHA-256;
- corrected presentation assets retain PNG/SVG/PDF and editable DOT exports;
- final test, checksum, link, and artifact-validation results are recorded in
  the corrected bundle and repository handoff.

### Regenerating the presentation assets

From the workspace root:

```bash
.venv/bin/python \
  segmentation-at-any-hardware-cost/scripts/summarization/build_p2_manuscript_assets.py \
  --freeze-dir artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713 \
  --output-dir artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713
```

The generator records source-table hashes, exports PNG/SVG/PDF, preserves
editable DOT schema sources, writes `run.json`, and creates a checksum
inventory. It does not modify the scientific freeze.

---

## 22. References

1. Bai S, Kolter JZ, Koltun V. [An Empirical Evaluation of Generic
   Convolutional and Recurrent Networks for Sequence
   Modeling](https://arxiv.org/abs/1803.01271). arXiv:1803.01271, 2018.
2. Lin T-Y, Dollar P, Girshick R, He K, Hariharan B, Belongie S. [Feature
   Pyramid Networks for Object
   Detection](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html).
   Proceedings of CVPR, 2017:2117-2125.
3. Tian Z, Shen C, Chen H, He T. [FCOS: Fully Convolutional One-Stage Object
   Detection](https://openaccess.thecvf.com/content_ICCV_2019/html/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.html).
   Proceedings of ICCV, 2019:9627-9636.
4. Oppenheim AV, Schafer RW. *Discrete-Time Signal Processing*. 3rd ed.
   Pearson; 2009.
5. Wilson EB. [Probable Inference, the Law of Succession, and Statistical
   Inference](https://doi.org/10.1080/01621459.1927.10502953). Journal of the
   American Statistical Association. 1927;22(158):209-212.
6. Everingham M, Van Gool L, Williams CKI, Winn J, Zisserman A. [The PASCAL
   Visual Object Classes (VOC)
   Challenge](https://doi.org/10.1007/s11263-009-0275-4). International Journal
   of Computer Vision. 2010;88:303-338.

These references support the general methods. Dataset provenance, code
revisions, and experiment-specific evidence are recorded in the artifact map
above and should be cited separately according to the final paper's data and
software policy.

### Archival records to cite with the paper

| Record | Frozen identifier |
|---|---|
| Particle dataset | `particles2snr-f-dual-clean-c1-yolo-4class@v1`; registry manifest SHA-256 `6264e132ae77ba3eaba8021826e0c524dd008ae331123e5bd2006c611c905345` |
| Recorded-noise corpus | `noise@v1`; registry manifest SHA-256 `92143b716a825cfc421e2901469c498bf063b4859bbea20d3e2a5511d61bf099` |
| P2 corrected evidence | `p2_writing_freeze_corrected_20260713` plus its inventory checksum |
| P2 software | Repository revision and correction patch recorded by the final artifact manifest; replace with the release commit after archival commit |

These are complete internal provenance identifiers, not persistent public
identifiers. A DOI/URL-backed dataset, software, and artifact release remains a
publication-packaging task and must not be fabricated in the manuscript.

---

## 23. One-Paragraph Conclusion for the Wider Paper

P2 tested whether richer time-aligned representations and event- or
scale-aware supervision could produce robust one-dimensional particle
detection under explicit background false-positive control. Engineered Hilbert
and spectral channels offered only a small confirmed quality change relative
to raw input at higher online cost, and neither auxiliary objective produced a
stable known-class improvement across three seeds. Eleven of twelve checkpoints
satisfied point background FPR on canonical and content-disjoint analyses, but
only four and three, respectively, satisfied the Wilson-upper criterion.
Low-score localized candidates were nevertheless common, and every objective
variant exhibited physical-class collapse, particularly for 2 µm.
Validation-selected per-class thresholds and
raw-score reevaluation failed to recover AP, indicating that the limiting
factor was not proposal absence or one global threshold alone, but insufficient
class-score separability, ranking, and calibration under metric matching and
background control. No P2 candidate was therefore retained.

---

## 24. Final Takeaway

The simplest accurate summary is:

> P2 learned to notice events and to detect the majority physical class, but
> background uncertainty remained unacceptable for most checkpoints and it did
> not learn physical-class
> scores that were stable enough across minority classes and random seeds. Rich
> input channels, auxiliary objectives, and threshold changes did not repair
> that limitation. The scientifically correct outcome is a documented negative
> result, not a selected model.
