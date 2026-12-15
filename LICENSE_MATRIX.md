# Licence matrix

Two questions decide whether a component may ship in a product:

1. Is the **code** licence compatible with our distribution?
2. Is the **model weights** licence compatible - and is it even stated?

Many projects are permissive in code and non-commercial in weights. A matrix
that records only the repository licence is therefore misleading, which is why
this file has separate columns and why the tool manifest **refuses to register a
tool that downloads weights without declaring a weights licence**.

Assessment date: 2026-10-25. This is engineering diligence, not legal advice;
deployments with commercial intent need counsel review.

---

## 1. Our own licence
The platform is **GNU AGPL-3.0-or-later** (GNU Affero General Public License,
version 3 or later; see [LICENSE](LICENSE)). The AGPL is a strong copyleft
licence: anyone who distributes radion, or offers a modified version as a
network service, must offer the corresponding source under the same licence.
That is deliberate for the open harness: improvements to the harness stay open,
including when it is hosted as a service.

Third-party components remain under their own licences. To keep the core easy to
combine and preserve plugin independence, we keep the same architectural rule:
> **No third-party GPL/AGPL code is imported, linked or vendored into `src/radion`.**
> Copyleft third-party components are consumed strictly across a process or
> network boundary (DICOMweb/HTTP) or invoked as external programs.
That is why Orthanc is a container we talk to over DICOMweb, and why model code
that is GPL (or of unknown licence) must be invoked as a subprocess, never
imported.
---

## 2. Components in the default stack

| Component | Version | Code licence | Weights licence | Commercial | How we use it | Obligation |
|---|---|---|---|---|---|---|
| radion (this repo) | 0.1.1 | AGPL-3.0-or-later | none | yes | - | licence text, NOTICE, source offer on distribution/network use |
| Orthanc | 1.13.0 | **GPLv3+** | n/a | yes | separate container, DICOMweb calls only | none on our code; redistributing Orthanc requires GPL compliance for Orthanc |
| Orthanc DICOMweb plugin | ships with 1.13.0 | GPL/AGPL family (verify per release) | n/a | yes | same | as above; do not statically link |
| Orthanc PostgreSQL plugin (optional) | 26.x | **AGPLv3+** | n/a | yes | not used; we run our own Postgres | avoid embedding |
| OHIF Viewer | 3.13.13 | **MIT** | n/a | yes | static app, separate container | attribution |
| PostgreSQL | 17 | PostgreSQL Licence (BSD-like) | n/a | yes | container | none |
| nginx | 1.27-alpine | BSD-2-Clause | n/a | yes | gateway container | none |
| Python | 3.12 | PSF-2.0 | n/a | yes | runtime | none |
| FastAPI / Starlette / Uvicorn | pinned | MIT / BSD | n/a | yes | library | attribution |
| pydantic / pydantic-settings | pinned | MIT | n/a | yes | library | attribution |
| SQLAlchemy | 2.1.5 | MIT | n/a | yes | library | attribution |
| psycopg | 3.3.6 | LGPL-3.0 (with exceptions) | n/a | yes | library, dynamic | keep it dynamically linked (we do) |
| pydicom | 3.0.2 | MIT | n/a | yes | library | attribution |
| pylibjpeg (+ openjpeg, libjpeg, rle) | 2.x | MIT (bundles OpenJPEG BSD-2 / libjpeg-turbo) | n/a | yes | pixel-data codecs | attribution |
| Pillow | 12.x | MIT-CMU | n/a | yes | JPEG codec backing | attribution |
| highdicom | 0.28.2 | **MIT** | n/a | yes | library | attribution |
| numpy | 2.5.4 | BSD-3-Clause | n/a | yes | library | attribution |
| scipy | 1.18.1 | BSD-3-Clause | n/a | yes | library | attribution |
| Jinja2 / httpx / structlog / prometheus-client | pinned | BSD/Apache/MIT | n/a | yes | library | attribution |
| NumPy/SciPy bundled OpenBLAS | - | BSD-3-Clause | n/a | yes | wheel-internal | attribution |

No third-party copyleft component is linked into the core. `psycopg` is
LGPL and dynamically linked, which the LGPL permits.

---

## 3. Optional / future models

| Model | Code licence | **Weights licence** | Commercial | Verdict | Notes |
|---|---|---|---|---|---|
| TotalSegmentator `total`, `lung_vessels`, `lung_nodules` | Apache-2.0 | Apache-2.0 (open tasks) | yes | **allowed** | opt-in adapter; subprocess or import is fine (Apache) |
| TotalSegmentator gated tasks (including `tissue_types`, `tissue_4_types`, `heartchambers_highres`, `coronary_arteries`, `face`, `brain_aneurysm`; verify release-specific list) | Apache-2.0 | restricted/gated; separate commercial licence may be available | **no without verified rights** | excluded by default | block automatic acquisition/invocation and commercial training/derived use until exact weights terms and appropriate licence are documented |
| MONAI `lung_nodule_ct_detection` bundle | Apache-2.0 | **Apache-2.0** | yes | **allowed** | 83.7 MB weights; the recommended next detector |
| MONAI `wholeBody_ct_segmentation` | Apache-2.0 | Apache-2.0 | yes | allowed | |
| MONAI `vista3d` | Apache-2.0 | **NVIDIA licence §3.3 - non-commercial** | **no** | excluded | licence sits with the weights, not the repo |
| NNVIDIA NV-Segment-CT / CTMR | see repo | **non-commercial** (CTMR explicitly) | no | excluded | sources disagree; treat as non-commercial |
| CT-CLIP | CC-BY-NC-SA-4.0 | **CC-BY-NC-SA-4.0** | **no** | rejected | gated weights inside CT-RATE |
| CT-CHAT | **no licence file** | non-commercial, gated | no | rejected | absence of licence = all rights reserved |
| MedRAX | Apache-2.0 | inherits sub-tools (mostly NC) | partial | study only | plus licence-clarification issue #55 |
| CheXagent | repo LICENSE **CC-BY-NC-ND-4.0** vs HF card `mit` | unclear | no | rejected | contradictory terms |
| MAIRA-2 | MSRLA | research & development only | no | rejected | gated |
| MedGemma 4B | HAI-DEF terms | HAI-DEF: commercial **allowed**, but **clinical use forbidden** without regulatory authorisation; gated | restricted | not default | acceptable for research deployments only |
| Qwen3-4B | Apache-2.0 | Apache-2.0 | yes | **allowed (default if LLM enabled)** | official GGUF |
| Qwen2.5-VL-3B | `qwen-research` | non-commercial | no | excluded | |
| BiomedCLIP | MIT | MIT | yes | allowed | embeddings, not used yet |
| TorchXRayVision | Apache-2.0 code | **no explicit weights licence**; MIMIC/CheXpert DUAs apply | unclear | excluded | use internally only, never redistribute weights |
| nnU-Net | Apache-2.0 | n/a (framework) | yes | allowed | engine under TotalSegmentator |
| nnDetection | Apache-2.0 | pretrained not released | n/a | not available | "coming soon" since 2023 |

**Rule extracted from this table:** for every model we ask two questions, and the
answer to the second is frequently "non-commercial". The `ToolManifest` model
encodes both and computes `commercial_use` conservatively; `RoutingPolicy`
has `require_commercial_use` so a deployment can exclude restricted tools
mechanically rather than by memory.

---


## 4. Data and terminology

| Item | Licence / terms | Impact |
|---|---|---|
| SNOMED CT codes | SNOMED International affiliate licence; **country-dependent** | Codes are facts; redistribution of the full SNOMED release is restricted. We ship a *small* set of concept ids, verified against DICOM PS3.16 / a terminology server, not a SNOMED distribution. Commercial deployments in member countries must confirm their affiliate licence. |
| DICOM PS3.16 vocabulary (via pydicom) | DICOM standard, freely available | Our primary code source; shipped inside pydicom |
| RadLex | Free, registration required for Playbook | Not used yet |
| LOINC | Free with attribution | Not used (no generic LOINC for lesion diameter/volume - verified) |
| UCUM | Free, attribution | Units throughout |
| NCI Imaging Data Commons / TCIA | Per-collection CC-BY or stricter | See `docs/integration/test-data.md` |
| LIDC-IDRI | CC-BY-3.0 (TCIA) | Usable with attribution; **not** bundled |

Our concept registry is a *derived, minimal* set of identifiers with provenance
metadata (`src/radion/data/concepts.json`), not a terminology redistribution.

---

## 5. Things we deliberately do not ship

| Excluded | Why |
|---|---|
| Any model weights | Not in git; downloaded at deploy time with licence recorded in the manifest |
| PHI or identifiable data | The synthetic phantom is generated, not stored as DICOM |
| Third-party GPL/AGPL code inside `src/` | Copyleft isolation and plugin independence (see §1) |
| A SNOMED/LOINC/RadLex distribution | Terminology licensing belongs to the deployer |
| An OHIF fork | MIT allows it, but a fork is maintenance debt; we use the official image + config |
| Orthanc Lua/Python scripts | The Python plugin's copyleft would reach our logic |

---

## 6. Verification

```bash
# 1. Every clinical code in the shipped registry was verified at build time.
radion verify

# 2. No tool may declare weights without a weights licence (enforced by model
#    validation; this is the test that proves it).
pytest tests/test_tools.py -k manifest

# 3. Third-party licence inventory of the installed environment.
.venv/bin/python - <<'PY'
from importlib.metadata import distributions
for d in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
    name = d.metadata["Name"]
    lic = d.metadata.get("License") or ""
    cls = next((c.split("::")[-1].strip() for c in d.metadata.get_all("Classifier") or []
                if c.startswith("License")), "")
    print(f"{name:28s} {lic[:40] or cls}")
PY
```

`pytest tests/test_tools.py::test_manifest_rejects_weights_without_licence` is
the guard that keeps this matrix from rotting.
