# 0010. Export results as DICOM SEG and TID 1500 SR

Date: 2026-10-25
Status: Accepted

## Context

Our internal format is JSON. That is fine for us and useless to a PACS, another
viewer, or a downstream analytics team. AI results must outlive this project.

## Decision

When enabled, export writes evidence JSON and any supported DICOM objects:

1. **DICOM SEG** - one object per segment (see below), binary, all source frames
   referenced, `CompletionFlag=COMPLETE`, `SegmentedPropertyCategoryCodeSequence`
   / `SegmentedPropertyTypeCodeSequence` from PS3.16 codes, algorithm identified
   with family `123110` (DICOM "Artificial Intelligence").
2. **DICOM SR** - Comprehensive 3D SR whose root is TID 1500 (`126000`), because
   that is the only SR shape OHIF renders as measurements rather than a text
   tree. Measurement groups carry tracking identifier, finding type, finding
   site (with laterality), algorithm identification, UCUM units and a derivation
   code.

## Why one SEG per segment

highdicom expects `(frames, rows, cols)` and, with multiple segments or omitted
empty frames, requires hand-built plane positions - precisely where geometry
bugs hide. One SEG per segment keeps the frame-to-instance mapping 1:1 and
verifiable. The cost is more series in the viewer.

## Deliberate omissions

* **No tracking UIDs yet.** DICOM requires `tracking_id` and `tracking_uid`
  together; we emit neither rather than a fake pair, because longitudinal
  linkage needs a prior-study policy we have not defined.
* **No probability row.** TID 1500 has no standard probability content item; we
  do not force one. Where a tool produces a calibrated probability it is stated
  in the SR/SEG algorithm context and in the JSON.

## Consequences

* Results are viewable in any DICOM viewer and queryable by any DICOMweb client.
* STOW-RS requires the SEG/SR to share the source `StudyInstanceUID`; Orthanc
  returns 409 otherwise. Our export path enforces this.
* Export failures never lose the analysis: the bundle is persisted first and the
  failure is audited.
