# Demo licence ledger

Status: current. Owner: demo and benchmark licence evidence, checked 2026-11-06 unless noted; LICENSE_MATRIX.md owns the full ledger. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when a model, weights or dataset term changes; index entry in `docs/README.md` (integration docs: `../README.md`).

Licence evidence for the research demo and benchmark. Record code, weights and dataset terms in this ledger and manifests. Private research does not grant permission to use unresolved or incompatible weights: verify actual terms before use. Non-commercial assets may only be used where their terms authorize the particular research; never assume commercial rights. See LICENSE_MATRIX.

Checked 2026-11-06 unless noted. "Weights" is separate from code: a permissive
repository can still ship non-commercial weights.

| Model | Use in this build | Weights licence | Commercial | Swap candidate / note |
|---|---|---|---|---|
| NIH ChestX-ray14 (via `chehablab/NIHChestXR`) | Public radiographs for the import and viewing demo | Public NIH release; mirror tagged CC0-1.0 | yes | Labels are NLP-derived (reported >90% accuracy), not a reader study. |
| MSD Task09 Spleen (`msd-for-monai`, `Task09_Spleen.tar`) | **Benchmark pack `ct-organ-msd`**: reference masks for organ volume, mean density and a locate point | CC-BY-SA-4.0 (dataset, per medicaldecathlon.com) | yes, with attribution and share-alike on derived answers | Benchmark only. The pack ships a fetch pointer and caches on first use; the images are not republished. Share-alike applies to derived answers, so a paid offering must attribute and keep them open. |
| MSD Task04 Hippocampus (`msd-for-monai`, `Task04_Hippocampus.tar`) | **Benchmark pack `mr-hippocampus-msd`**: anterior and posterior hippocampal volume and their ratio | CC-BY-SA-4.0 (dataset) | yes, with attribution and share-alike on derived answers | As above. This is the only MR data in the build, and it is a benchmark reference, not a clinical cohort. |
| SCR database, JSRT films (Zenodo record 7056076, B. van Ginneken) | **Benchmark pack `cxr-scr`**: lung, heart and clavicle contours for cardiothoracic ratio, lung area and a locate point | CC-BY-4.0 (dataset) | yes, attribution required | 247 frontal chest radiographs with anatomical contours. The pack ships a fetch pointer, not the images. The source records no pixel spacing; the pack states 0.684 mm per image pixel as an explicit assumption and every task that depends on it says so. |
| TotalSegmentator core tasks | Not used yet (CT roadmap) | Apache-2.0; some tasks academic-only | core: yes; per-task check required | Verify the task list before enabling the academic-only ones. |
| MedSAM2 (`wanglab/MedSAM2`) | Not used | CC BY-SA 4.0 (share-alike) | share-alike obligations | Avoid unless segmentation is genuinely needed. |
| TAP-CT (`fomofo/tap-ct-b-3d`) | Not used | CC BY-NC 4.0 | **no** | Demo-only if used; swap before commercial. |
| SPECTRE (`cclaess/SPECTRE`) | Not used | CC BY-NC-SA 4.0 | **no** | Demo-only; share-alike too. |
| Ark / Ark+ (`jlianglab/Ark`) | Not used | not stated | unknown | Resolve licence before any use. |
| VoxelFM | Not used | not checked | unknown | Resolve licence before any use. |
| BrainIAC / NeuroFM / Brain2Vec | Not used | non-commercial | **no** | Demo-only if brain MRI is added. |
| MONAI `lung_nodule_ct_detection` | Not used yet (roadmap Phase 2) | Apache-2.0 | yes | Already the intended CT nodule adapter. |

## Data rules

- Only public, de-identified cohorts. No real patient data.
- `data/` is git-ignored. The repository includes the public, de-identified
  NIH ChestX-ray14 radiographs in `demo-data/cxr/` for `./scripts/demo.sh`.
- `demo-data/cxr/truth.json` is evaluation metadata, not clinical data; it is
  never written into a DICOM header.
- Re-check the licence per collection, not per portal, before using another
  cohort.

## Before commercial use

1. Replace every "no/unknown" row with a permissive model.
2. Record verified licences in the manifests. Set `RADION_REQUIRE_COMMERCIAL_USE=true`
   to exclude tools with unresolved rights.
