# Adding a model

Status: current. Owner: adding a model: module plus manifest path. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the owning code, adapter or upstream version changes. Index entry: `../README.md`.

The platform is designed so that adding a model is **one module plus a
manifest**, with no changes to the pipeline, the API, the report or the viewer.

This guide walks the whole path, including the licence declaration that the
manifest enforces and the tests you get for free.

---

## 1. The shape of a tool

```
ToolManifest  - declarative: what it can see, what it asserts, what it costs,
                what it is legally
BaseAdapter   - behaviour: healthcheck, supports, analyze (or prepare/infer/normalize)
ToolResult    - observations (claims) + label volumes (masks) + warnings
```

The pipeline calls `adapter.run(ctx)`, which:

1. times the call and samples resources,
2. invokes `analyze` (simple tools) or `prepare → infer → normalize` (staged tools),
3. persists masks and mints observation ids,
4. records provenance: adapter version, weights digest, parameters,
   preprocessing, input fingerprint, device, wall/CPU/GPU seconds.

You do not implement any of that. You implement the model.

---

## 2. A minimal, honest manifest

```python
# src/radion/tools/builtin/monai_nodule.py
from radion.domain.codes import C
from radion.domain.enums import BodyRegion, Modality, TaskKind
from radion.tools.manifest import (
    Capability, Maturity, ResourceRequirement, ToolManifest,
)

MANIFEST = ToolManifest(
    id="monai.lung-nodule-detection",           # stable; versioned separately
    name="MONAI lung nodule detection (LUNA16 RetinaNet)",
    version="1.0.0",                            # bump on weights/params change
    description="3-D RetinaNet nodule detector from the MONAI model zoo.",
    adapter="radion.tools.builtin.monai_nodule:MonaiNoduleAdapter",

    capabilities=(
        Capability(
            task=TaskKind.DETECTION,
            modalities=(Modality.CT,),
            body_regions=(BodyRegion.CHEST,),
            concepts=(C.pulmonary_nodule,),
            requires_volumetric=True,
            min_slice_count=20,
            max_slice_thickness_mm=3.0,
            produces_mask=True, produces_measurements=True, produces_geometry=True,
        ),
    ),

    maturity=Maturity.RESEARCH,                 # not "clinically_validated"
    citation="Baumgartner et al., MONAI lung_nodule_ct_detection bundle",
    homepage="https://github.com/Project-MONAI/model-zoo",

    code_license="Apache-2.0",
    weights_license="Apache-2.0",               # REQUIRED if weights_source is set
    weights_source="https://huggingface.co/MONAI/lung_nodule_ct_detection",
    weights_digest="sha256:...",                # record the artefact you tested

    resources=ResourceRequirement(
        needs_gpu=True, min_vram_gb=3.0, min_ram_gb=8.0,
        estimated_seconds=30.0, estimated_gpu_seconds=12.0,
        weights_bytes=87_700_000,
    ),
    parameters={"score_threshold": 0.1, "nms_iou": 0.1},
    tags=("nodule", "detection", "chest"),
)
```

Rules the manifest enforces (by pydantic validation, at import time):

* `weights_source` **without** `weights_license` → validation error. This is the
  single most common licence trap in medical imaging (permissive code,
  non-commercial weights).
* `commercial_use` is derived conservatively: anything containing
  `NC`, `non-commercial`, `research only`, `GPL`/`AGPL`, or an unrecognised
  licence string yields `False`, which lets a deployment exclude it with
  `RADION_REQUIRE_COMMERCIAL_USE=true`.
* `id` must be lowercase, dotted/dashed, stable, and cannot shadow another
  version of itself in one process.

---

## 3. The adapter

```python
import numpy as np
from radion.domain.codes import C
from radion.domain.enums import Derivation, ObservationKind, Presence, UncertaintyKind
from radion.domain.evidence import Confidence, Measurement, Quantity
from radion.tools.base import (
    BaseAdapter, LabelSpec, LabelVolumeDraft, ObservationDraft, ToolContext,
    ToolResult, empty_result,
)
from radion.tools.builtin._morphometry import equivalent_diameter, sphericity, spacing_tuple
from .monai_nodule import MANIFEST


class MonaiNoduleAdapter(BaseAdapter):
    manifest = MANIFEST
    adapter_version = "1.0"

    # Called once at startup; must not download anything.
    def healthcheck(self):
        from radion.tools.manifest import HealthReport, HealthStatus
        try:
            import torch  # noqa: F401
        except ImportError:
            return HealthReport(tool_id=self.manifest.id, status=HealthStatus.UNAVAILABLE,
                                detail="torch not installed")
        return HealthReport(tool_id=self.manifest.id, status=HealthStatus.OK, detail="torch available")

    # Optional: refine the default capability matching.
    def supports(self, study):
        decision = super().supports(study)
        if decision.supported and study.classification.is_contrast_enhanced:
            # A tool trained on non-contrast CT may still run, but say so.
            return decision.model_copy(update={
                "score": decision.score * 0.8,
                "reasons": (*decision.reasons, "contrast-enhanced study; outside training distribution"),
            })
        return decision

    # The only required method for a self-contained model.
    def analyze(self, ctx: ToolContext) -> ToolResult:
        if ctx.series.modality.value != "CT":
            return empty_result("CT only")

        threshold = float(ctx.params.get("score_threshold", 0.1))
        detections = _run_model(ctx)          # your code: returns boxes/scores

        observations, labels, label_volume = [], [], np.zeros(ctx.volume.shape, dtype=np.uint8)
        for index, det in enumerate(detections, start=1):
            mask = det.mask.astype(bool)
            n = int(mask.sum())
            if n == 0:
                continue
            volume_mm3 = n * ctx.voxel_volume_mm3
            label_volume[mask] = index
            labels.append(LabelSpec(
                segment_number=index,
                label=f"monai_nodule_{index}",
                description=f"MONAI nodule {index} ({equivalent_diameter(volume_mm3):.1f} mm)",
                category=C.seg_cat_morphologically_abnormal,
                type_concept=C.pulmonary_nodule,
                algorithm_name=self.manifest.id,
            ))
            observations.append(ObservationDraft(
                kind=ObservationKind.SEGMENTATION,
                derivation=Derivation.PREDICTED,          # a hypothesis, not a measurement
                concept=C.pulmonary_nodule,
                anatomy=C.lung,
                segment_number=index,
                voxel=det.centroid,                        # (k, j, i)
                measurements=(
                    Measurement(concept=C.diameter, quantity=Quantity(
                        value=round(equivalent_diameter(volume_mm3), 2), unit="mm",
                        uncertainty=round(max(spacing_tuple(ctx.geometry))/2, 2),
                        uncertainty_kind=UncertaintyKind.RANGE,
                        method="equivalent_sphere_diameter")),
                ),
                # Only claim a probability if you calibrated it. Otherwise:
                confidence=Confidence.probability(det.score, calibration="platt_luna16_val"),
                # confidence=Confidence.heuristic(det.score, "raw detector score"),
                attributes={
                    "detector": self.manifest.id,
                    "raw_score": round(float(det.score), 4),
                    "parameters": {"score_threshold": threshold},
                },
                local_key=f"det:{index}",
            ))

        return ToolResult(
            observations=observations,
            label_volumes=[LabelVolumeDraft(label_volume, tuple(labels), name="monai_nodules")],
            attributes={"detections": len(observations)},
        )

    # Provenance extras (optional). Anything the pipeline cannot infer:
    def provenance_extras(self, ctx: ToolContext) -> dict:
        import torch
        return {
            "weights_digest": _sha256_of_weights(),
            "environment": {"torch": torch.__version__},
            "preprocessing": [
                {"name": "resample", "params": {"spacing_mm": [0.703, 0.703, 1.25]},
                 "implementation": "scipy.ndimage.zoom", "version": "1.18"},
                {"name": "clip_hu", "params": {"min": -1000, "max": 400}},
            ],
            "pixel_digest": ctx.pixel_digest if hasattr(ctx, "pixel_digest") else None,
        }
```

### Where to put the mask

Return masks through `LabelVolumeDraft` with **unique segment numbers across the
run**. Do not write to the filesystem, do not create ids, do not touch the
database - the pipeline does all three, and it will derive the bounding box,
patient-space coordinates and SOP instance references from the mask.

### Where to put the numbers

`Measurement(concept=..., quantity=Quantity(value=..., unit=..., method=...))`.
Units are UCUM strings (`mm`, `mm3`, `%`, `[hnsf'U]`, `mL`). Every quantity should
state its method; the report shows it.

### Confidence, honestly

| Situation | Use |
|---|---|
| Calibrated on a held-out set | `Confidence.probability(p, calibration="platt_luna16_2024")` |
| Raw model score | `Confidence.score(p)` (never rendered as a probability) |
| Deterministic threshold/rule | `Confidence.heuristic(None, "threshold")` |
| No belief to report | `Confidence.absent()` |

The evidence grade depends on this. Claiming `probability` without a calibration
string is a validation error, which is deliberate.

---

## 3b. A complete worked example you can install

`examples/radion-tool-laa910/` is a real third-party package, not a snippet:

```bash
pip install -e examples/radion-tool-laa910
radion tools | grep laa910        # discovered via the entry point
pytest tests/test_plugin_contract.py
```

It grades emphysema on LAA-910 (the built-in tool uses LAA-950), so it is a
genuinely independent second opinion rather than a copy. Points worth copying:

* the manifest declares `produces_mask=False` because it emits measurements only,
* the observation is `derivation=RULE_BASED` with `Confidence.heuristic`, which is
  why it is capped at grade C,
* `known_limitations` states that disagreement with LAA-950 grading is expected,
* the contract test asserts it does not mutate the input volume.

## 4. Register it

Builtin tools live in `src/radion/tools/registry.py`:

```python
BUILTIN_ADAPTERS = (
    ...
    "radion.tools.builtin.monai_nodule:MonaiNoduleAdapter",
)
```

Third-party tools register through the `radion.tools` entry-point group, so a
package can be installed without patching this repository:

```toml
# their pyproject.toml
[project.entry-points."radion.tools"]
monai_nodule = "acme_radion_monai:MonaiNoduleAdapter"
```

A plugin that fails to import is recorded and surfaced in `/healthz`; it cannot
prevent startup.

---

## 5. What happens automatically

* The router considers it for every study, gated by the capability and the
  declared hardware requirements.
* Its confidence kind, derivation and licences appear in the report and the UI.
* Fusion clusters its observations with other tools' observations of the same
  concept and proximity, and records agreement or disagreement.
* Grading includes or excludes it from grade A/B based on calibration and
  corroboration.
* DICOM SEG export creates one segment per label, with the property codes you
  declared.
* TID 1500 SR gets a measurement group per finding with its algorithm name and
  version.

Nothing in `pipeline/`, `api/`, `reasoning/` or the templates changes.

---

## 6. Test it before you trust it

The adapter contract test runs against **every** registered tool and gives you
these for free:

```bash
pytest tests/test_tools.py::test_every_adapter_satisfies_the_contract
```

It asserts: manifest validity, healthcheck returns, `supports()` returns a sane
score and a reason when blocked, `analyze()` returns a `ToolResult`, and - the
one that catches real bugs - **the tool did not mutate the input volume**.

Add tool-specific tests next to the existing ones:

```python
def test_detects_planted_nodules(phantom_dir):
    ctx, truth = context_for(phantom_dir)     # helper in tests/conftest.py
    result = MonaiNoduleAdapter().run(ctx)
    assert len(result.observations) == len(truth.nodules)
```

Use the phantom: it has ground truth, so you can assert accuracy instead of
"it ran".

---

## 7. Checklist

- [ ] Manifest id is unique, stable, lowercase, dotted.
- [ ] `weights_license` declared if `weights_source` is set.
- [ ] `maturity` is honest (`research` unless externally validated).
- [ ] Resource requirements are realistic (measured, not guessed).
- [ ] `derivation=PREDICTED` for model output, `MEASURED` for deterministic computation.
- [ ] Confidence is `probability` **only** with a calibration string.
- [ ] Measurements have UCUM units and a method.
- [ ] Masks are the same shape as `ctx.volume`; segment numbers unique.
- [ ] `known_limitations` in `attributes` for anything a reader must know.
- [ ] No network calls at import or in `healthcheck` unless the model *is* remote.
- [ ] Contract test passes; tool-specific test asserts against ground truth.
- [ ] `LICENSE_MATRIX.md` updated with the weights licence.
