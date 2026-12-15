# Public demo data (chest radiographs)

Twelve chest radiographs from the **test split** of NIH ChestX-ray14, stored as
DICOM for the import and viewing demo. The cohort is public and de-identified; the
images here are 224×224 8-bit copies made by the Hugging Face mirror
(`chehablab/NIHChestXR`).

- `cxr/inbox/` — one directory per study, one DX instance each.
- `cxr/truth.json` — the cohort's NLP-derived labels per case, plus the study
  UID. It is evaluation metadata: it is never written into a DICOM header and
  must never be copied into a clinical system.

Case mix: pneumothorax (2), pleural effusion (2), consolidation (2),
cardiomegaly (2), mixed (2), no finding (2). "No finding" is label index 0 in
the source cohort — a report-derived label, not a radiologist's read.
`label_indices` lists the source labels for each case.

Licence: the original NIH release is public; the mirror used for these images is
tagged CC0-1.0. See `docs/LICENSES-DEMO.md`.
