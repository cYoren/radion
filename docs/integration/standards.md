# Standards: what we emit and why

Status: current. Owner: standards emitted and why (DICOM SEG/SR). Last verified: 2026-12-25 (SR release state checked against code; the rest as read in docs cleanup batch 2). Supersedes: none recorded. Expiry: review when the owning code, adapter or upstream version changes. Index entry: `../README.md`.

## DICOM SEG

* One object per segment. highdicom's multi-segment path requires hand-built
  plane positions when frames are omitted or segments are combined - precisely
  where geometry bugs hide. One segment per object keeps the frame-to-instance
  mapping 1:1 and verifiable.
* `SegmentationType=BINARY`, `CompletionFlag=COMPLETE`,
  `VerificationFlag=UNVERIFIED`.
* `SegmentedPropertyCategoryCodeSequence` / `SegmentedPropertyTypeCodeSequence`
  from DICOM PS3.16 CID 7150 / 7191 (e.g. `91723000` Anatomical Structure for a
  lung, `49755003` Morphologically Abnormal Structure for a nodule).
* Algorithm identification: family `123110` (DICOM "Artificial Intelligence")
  plus name and version.
* `ReferencedSeriesSequence` with all source instances - without it, OHIF cannot
  hydrate the SEG.

**No tracking UIDs yet.** DICOM requires `tracking_id` and `tracking_uid`
together; we emit neither rather than a fake pair, because longitudinal linkage
needs a prior-study policy (ADR 0010).

## DICOM SR (TID 1500)

Root `(126000, DCM)` "Imaging Measurement Report", because that is the only SR
shape OHIF renders as measurements. Per measurement group:

* tracking identifier (text form; no UID yet),
* finding type (SNOMED CT) and finding site (+ laterality `7771000` / `24028007`),
* algorithm name/version/family,
* measurements with UCUM units and a derivation code where one exists,
* source image references.

**Release state (issue #15, 2026-12-25).** The SR is written
`PreliminaryFlag=PRELIMINARY`, `VerificationFlag=UNVERIFIED`, with a series
description starting `PRELIMINARY`, unless a named reviewer signed the study
report against this exact result (bundle id and evidence digest, see
`release_for` in `src/radion/service.py`). Only then is it `FINAL` and
`VERIFIED`, with the reviewer as `VerifyingObserverName`. A placeholder name
("dr.local", "local-reviewer" and the like, also behind a title such as
"Dr.") or a bare title cannot sign; a signature binds to the result the study
page rendered, and the page reloads when the stored result changes. A FINAL SR leaves out
findings the reviewer rejected and findings the reviewer corrected (their
machine measurement is what was corrected; the corrected value is in the
signed report text); when a corrected finding is left out the SR is
`CompletionFlag=PARTIAL`. A review counts only for the stored result it was
made on. A signature is refused if the text or the reviews are no longer the
ones the signer read (`read_token` of the report draft), and it is void once a
finding of the analysis or of the report's agent run is reviewed again, the
report is saved again, or the result is replaced; `signature_problem` in
`src/radion/storage/db.py` is the one rule for the SR, the batch export and the
page. The images, their geometry and the patient and exam they show are
recorded with the analysis (as digests): the report cannot be signed, and no
FINAL SR is written, while the study's images are others. An SR already in an
archive is not withdrawn. A draft report save never sends anything to the archive. Signing sends the FINAL
SR only through the API with `export_dicom`; the Sign button in the app does
not send it, and says so. SEG and SR SOP and series UIDs are derived from the
bundle and its evidence digest (and, for the SR, from its release state), and
a SEG's series number from its place among the bundle's segmentations, so a
retried job sends the same objects again instead of duplicates.

There is no standard TID 1500 item for a probability; we do not invent one.
Calibrated probabilities live in the JSON evidence bundle and the SEG
algorithm context.

## Coding systems

* SNOMED CT for findings and anatomy, DICOM (DCM) for measurement concepts and
  SR/SEG machinery, UCUM for units.
* Our own concepts (emphysema severity bucket, "nodule candidate") are in the
  `LOCAL` namespace with codes like `radion.emphysema.severity` - visibly not
  SNOMED.
* Every code in `src/radion/data/concepts.json` was verified at generation time
  against pydicom's PS3.16 vocabulary or `tx.fhir.org`; regenerate with
  `python tools/build_concepts.py`, check with `radion verify`.

## What we deliberately do not emit

* No AIM (archive-specific), no proprietary JSON.
* No Private tags carrying our internal state.
* No burned-in annotations.
* No probability values dressed up as standard measurements.
