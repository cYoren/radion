# Nodule detection tools

Status: current. Owner: nodule detection tools integration. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the owning code, adapter or upstream version changes. Index entry: `../README.md`.

Two detectors run by default. They are **deliberately different** so that
agreement means something and disagreement is informative.

## `radion.nodule-candidates` - connectivity + morphology

1. Aerated lung mask from HU (< -400) with morphological cleanup.
2. Soft-tissue voxels (`> -350 HU`) inside the body, grouped with full 3-D
   connectivity.
3. Vessel suppression **by construction**: vessels and the mediastinum form one
   large connected component, which falls outside the size window.
4. Survivors must be compact (sphericity ≥ 0.35), plausibly sized (4-30 mm), of
   soft-tissue density, and mostly inside lung.

**Fails by design on:** juxta-vascular nodules (merged into the vascular
component) and juxta-pleural nodules (excluded by the lung-fraction filter).
Ground-glass nodules below the density threshold are not detected.

## `radion.nodule-blob` - multi-scale Laplacian of Gaussian

1. Same lung mask, but growth is confined to lung (otherwise a seed near the
   pleura grows into chest wall and produces a 15 mm "nodule" of HU 42 - a bug we
   fixed and kept a note about).
2. Scale-space LoG at 1.5 / 2.5 / 4.0 mm, in-plane downsampled ×2 for speed.
3. Local maxima above a response threshold, minimum separation 8 mm.
4. Region growing from each peak, then morphometry.

**Fails differently:** vessel crossings look like round blobs (hence the
stricter compactness threshold, 0.60), and spiculated/irregular lesions are
penalised by that same threshold.

## Why both

Running two detectors with different failure modes:

* turns corroboration into real evidence (two independent heuristic detectors
  agreeing raises a finding from grade C to B);
* exercises the conflict machinery with genuine disagreement rather than a
  simulated one;
* documents each detector's blind spots, which is more useful than a single
  detector claiming general competence.

Neither is validated, both are graded `predicted` with `heuristic` confidence,
and neither can reach grade A - that requires a calibrated probability, which is
exactly what the planned MONAI `lung_nodule_ct_detection` adapter would provide.

## Measurements

| Quantity | Method |
|---|---|
| Volume | voxel count × voxel volume |
| Equivalent diameter | `(6V/π)^(1/3)` |
| Max axial diameter | `2·sqrt(max slice area/π)` |
| Longest axis | PCA: `2·sqrt(5λmax)` (uniform-sphere variance is r²/5) |
| Sphericity | `π^(1/3)(6V)^(2/3) / A`, A from exposed voxel faces with true anisotropic face areas |
| Mean attenuation | mean HU of the component |

Both tools share these implementations (`_morphometry.py`) so that a disagreement
is about **lesion delineation**, not about how a diameter is computed.

## Tuning

Parameters are manifest defaults, overridable per run:

```bash
RADION_MAX_PER_CONCEPT=1 radion analyse --dir ...     # only one detector
```

```python
NoduleCandidateAdapter.manifest.parameters  # dense_hu, min/max diameter, min_sphericity, ...
```

Changing `min_sphericity` or `dense_hu` changes the false-positive rate and the
sensitivity to irregular lesions. Record the parameters you evaluated - the
report prints them, and they are stored in every observation's provenance.
