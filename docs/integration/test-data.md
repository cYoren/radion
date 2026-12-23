# Test data

Status: current. Owner: test data and synthetic phantom. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the owning code, adapter or upstream version changes. Index entry: `../README.md`.

## The synthetic phantom (default)

`radion phantom` generates a chest CT with **known ground truth**:

* 512×512, 0.78 mm in-plane, 1.5 mm slices, 120 slices, axial, valid geometry;
* body, tapered lungs, mediastinum, heart, aorta, spine, sternum, ribs;
* intrapulmonary vessels connected to the hilum (so vessel-suppression can be
  tested honestly);
* zero or more spherical nodules at documented positions and radii;
* HU via `RescaleSlope`/`RescaleIntercept`.

Variants:

```bash
radion phantom --out data/inbox/phantom                 # 8, 12, 18 mm nodules
radion phantom --out data/inbox/healthy --variant healthy
radion phantom --out data/inbox/emph --variant emphysema  # LAA-950 ≈ 48%
```

`ground_truth.json` records the study/series UIDs, nodule centres, radii, volumes
and the expected emphysema grade. Tests import `build_volume()` directly so they
compare against the in-memory truth rather than re-parsing DICOM.

**What the phantom is for:** geometry correctness, pipeline plumbing, DICOM
conformance, regression detection, and demonstration without PHI.

**What it is not for:** any statement about diagnostic accuracy. It is
synthetic anatomy with idealised lesions.

## Public de-identified data (for real evaluation)

No data is bundled. Obtain from the source, under its terms:

| Dataset | Source | Licence / terms | Use for |
|---|---|---|---|
| **LIDC-IDRI** | TCIA | CC-BY-3.0 (verify per collection) | nodule detection reference standard (4 readers) |
| **LUNA16** | Zenodo | CC-BY-4.0 (verify) | nodule detection benchmark subset |
| **NLST** | TCIA / NCI | Data use agreement, application required | screening cohorts |
| **CT-RATE** | HuggingFace | **gated, non-commercial** | research only; do not build a product on it |
| **IDC** (NCI Imaging Data Commons) | idc-index | per-collection | large public cohorts via DICOMweb |

Rules for using real data with this platform:

1. **Do not commit it.** `data/` is git-ignored, and the container uses a named
   volume for the inbox.
2. **Check the licence per collection**, not per portal.
3. **Record provenance** in your evaluation report: collection, version, licence,
   retrieval date.
4. **If you need de-identification**, do it before ingest with a validated tool
   (this repository does not de-identify - see ARCHITECTURE §7). The engine never
   stores direct identifiers, but it also does not strip burned-in annotations or
   private tags.
5. For multi-reader reference standards, evaluate per-lesion matching, not just
   per-study labels.

## Determinism

The phantom is seeded (`--seed`, default `20261025`) and produces identical bytes
for the same seed, so a failing test is a real regression rather than noise.
Bundle ids are content-derived, which means re-analysing an unchanged study
reuses the previous bundle instead of recomputing.
