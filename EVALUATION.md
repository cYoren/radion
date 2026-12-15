# Evaluation

Two different questions get asked about a system like this, and conflating them
is how unsafe claims get made:

1. **Engineering validation** - does the pipeline detect what is there, measure
   it correctly, keep provenance, and behave predictably? *This is what the
   repository can test.*
2. **Clinical validation** - does using it improve patient outcomes or match
   expert readers on a representative population? *This requires a labelled
   clinical cohort, a reference standard, a reader protocol, and regulatory
   oversight. This repository cannot do it.*

Everything below is (1). No number here supports a clinical claim.

---

## 1. What is implemented

`src/radion/evaluation/`

| Module | Contents |
|---|---|
| `metrics.py` | lesion matching, sensitivity/precision/F1, FP per study, diameter bias/MAE, localisation error, Dice, Jaccard, surface distance, AUROC (Mann-Whitney with ties), average precision, binary sensitivity/specificity at a threshold, calibration bins, ECE, disagreement and latency summaries |
| `runner.py` | runs the real pipeline on a labelled cohort, matches predictions to references, stratifies by size, applies engineering gates, emits JSON |

Run it:

```bash
python -m radion.evaluation --variants nodules,healthy,emphysema --seeds 20261025 \
    --out eval-report.json
```

Exit code is 1 if an engineering gate fails, so it works as a regression check.

### Matching rule (state this whenever quoting sensitivity)

A prediction matches a reference if its centroid is within
`max(5 mm, 0.5 × reference diameter + 2 mm)`. Greedy nearest-neighbour, one
prediction per reference lesion. Detection numbers are meaningless without this
rule, so it lives in code and in the report.

### Size stratification

Detection is gated at **≥ 6 mm**, which both detectors are declared to cover.
Sub-6 mm lesions are reported but not required: at 4 mm, partial-volume effects
dominate and one detector's declared minimum diameter (5 mm) excludes them by
design. Reporting a single aggregate number would hide that.

---

## 2. Current results (synthetic phantom, 2026-10-25)

Cohort: three phantom variants (nodules / healthy / severe emphysema), one seed
each. Hardware: 12-core CPU, no GPU (4 GB VRAM machine, GPU path unused).

| Metric | Value |
|---|---|
| Studies | 3 |
| Sensitivity (≥ 6 mm) | **1.00** (5/5) |
| False positives per study | **0.00** |
| Diameter MAE | **0.40 mm** |
| Segmentation Dice vs idealised sphere | **0.92 - 0.93** |
| Wall time, p50 / p95 | **37.1 s / 39.0 s** |
| GPU-seconds per study | 0 (CPU configuration) |
| Estimated compute cost per study | **$0.0004** |
| Emphysema grading | correct in all three variants (none / none / severe) |

Per variant:

| Variant | TP / reference | FP | Dice | Grades produced |
|---|---|---|---|---|
| nodules (8, 12, 18 mm) | 3 / 3 | 0 | 0.924 | 5×B, 2×C |
| healthy | 0 / 0 | 0 | n/a | 2×B, 2×C |
| emphysema (4, 7 mm + severe LAA) | 2 / 2 | 0 | 0.930 | 3×B, 3×C |

### How to read this

* Sensitivity 1.00 on idealised spheres in synthetic anatomy is **not** a
  detection-performance claim. Spheres are the easiest possible lesion; real
  nodules are irregular, adjacent to vessels and pleura, and variable in
  density. The value of this number is regression detection: if a change makes
  the pipeline miss a planted 8 mm nodule, the gate fails.
* Dice 0.92 against a *rasterised sphere* mostly measures voxelisation and
  partial-volume edge effects at 0.78 × 0.78 × 1.5 mm. It is a geometric sanity
  check, not a segmentation-quality benchmark.
* The grade distribution is the interesting engineering signal: nothing reaches
  A (no calibrated probability exists), measured anatomy reaches B, and
  rule-based judgements stay at C. That is the grading policy working.

---

## 3. What a real evaluation would require

The runner is structured so this is additive, not a rewrite:

```python
# supply a cohort instead of the phantom
for study in cohort:                     # de-identified, licence-checked
    result = analyse(source(study), settings)
    match = match_lesions(study.reference_lesions, predictions(result.bundle))
```

| Requirement | Why it is not optional |
|---|---|
| A declared cohort | LIDC-IDRI / LUNA16 / NLST subset, with licence and retrieval date |
| A reference standard | multi-reader annotations with an aggregation rule (LIDC has 4 readers) |
| A pinned model set | weights digests recorded in every bundle |
| Size and density strata | aggregate sensitivity hides the failures that matter |
| Per-lesion FP attribution | "1 FP/study" is useless without knowing what it was |
| Calibration data | a probability claim without a reliability curve is a score |
| Report-fact precision/recall | narrative and structured statements checked against reference |
| Reader study | the only way to answer question (2) |

Metrics already implemented for that work: AUROC, average precision, calibration
bins, ECE, Dice, Jaccard, surface distance, per-study FP, disagreement rate,
latency and cost.

---

## 4. Reproducibility

Every analysis stores, in the evidence bundle:

* pipeline version, adapters and tool versions,
* weights digests (when weights exist),
* tool parameters,
* preprocessing steps,
* input series UID, instance count, spacing and shape,
* device, wall/CPU/GPU seconds, peak memory,
* derived mask digests.

Re-running an unchanged study reproduces the same bundle id (content-addressed),
and re-analysis is skipped rather than recomputed. A result can therefore be tied
to the exact code and inputs that produced it - the minimum requirement for any
evaluation that claims to be reproducible.

---

## 5. Regression gates in CI

| Gate | Threshold | Rationale |
|---|---|---|
| Detect every planted nodule ≥ 6 mm | 100% | catches pipeline and geometry regressions |
| Diameter MAE | ≤ 2.0 mm | ~1 voxel of slice thickness plus partial volume |
| False positives per study | ≤ 2 | catches threshold drift |
| Emphysema grade | exact match to phantom label | catches LAA threshold drift |
| Grade A count | 0 without calibrated tools | catches accidental over-claiming |
| Heuristic rendered as probability | never | enforced by model validation |

The last two are policy invariants, not accuracy measurements, and they are the
ones that matter most for a system that must not overstate itself.
