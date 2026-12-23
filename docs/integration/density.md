# Lung density / emphysema quantification

Status: current. Owner: lung density and emphysema quantification integration. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the owning code, adapter or upstream version changes. Index entry: `../README.md`.

## Why it exists

There is no turnkey open-source emphysema model. The literature standard is a HU
threshold inside a lung mask, evaluated for decades:

* **LAA-950%** - percentage of lung voxels below -950 HU (the primary metric),
* LAA-910%, mean lung attenuation, 15th percentile HU,
* per-lung and total lung volume.

We implement the measurement and are explicit that the **severity bucket is
ours**, not a validated classifier.

## Severity bands (our choice, documented)

| LAA-950 | Grade |
|---|---|
| < 5% | none |
| 5-15% | mild |
| 15-30% | moderate |
| > 30% | severe |

Literature-inspired cut-points, applied deterministically. Because the
observation's `derivation` is `rule_based`, it can never exceed evidence grade C
- the grading refuses to let a threshold band look like a validated diagnosis.

## Lung mask

HU threshold (< -400) inside a body mask, morphological opening/closing, keep the
two largest components ≥ 150 mL, split laterality by patient-space x.

Two implementation details that were bugs first:

* the body mask pads the volume in z before 3-D hole filling, because a lung apex
  touching the first slice is a *border-connected* air region and would otherwise
  count as outside the body;
* laterality is decided in patient coordinates (DICOM LPS: +x is the patient's
  left), not by image column index.

The mask is emitted as a two-segment label volume (left = 1, right = 2), so it
exports as DICOM SEG and is visible in the viewer.

## Deliberate independence

This tool derives its own mask instead of consuming a segmentation model's. If it
borrowed the mask, agreement between "lung volume from HU thresholding" and "lung
volume from a segmentation network" would be circular. Independence is why
`derivation=measured` is defensible here.

## What it does not claim

* No texture analysis, no pattern classification (paraseptal vs centrilobular).
* No visual emphysema grade; radiologists grade visually and that remains the
  reference.
* Threshold statistics are sensitive to reconstruction kernel, slice thickness
  and inspiration. The acquisition quality tool records thickness; kernel and
  inspiratory effort are not corrected for, and the report says so implicitly by
  grading the finding C.
