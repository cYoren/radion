# Architecture

Status: **implemented** for the chest-CT vertical slice. This document describes
what the code does today, not an aspiration. Where something is deliberately
absent it is listed under [What we do not have](#what-we-do-not-have).

---

## 1. What this system is

A local-first platform that takes a radiology study, decides which AI tools are
relevant to it, runs them, **keeps every individual model output**, reconciles
those outputs into findings with explicit evidence grades and explicit
disagreements, writes a structured preliminary report, exports standard DICOM
(SEG + TID 1500 SR), and lets a human trace every statement back to the
pixels and the exact model version that produced it.

**Where this sits in the product (ADR 0013).** What this document describes is
the *evidence compiler*. The product is the layer above it: the agent harness,
a set of deterministic instruments served over MCP (render, navigate, measure,
segment) and a benchmark that scores an agent against ground truth. The
compiler supplies geometry, ingest and optional hints to that layer. The
direction, the build order and what exists of the harness are in
[docs/AGENT-HARNESS-BRIEF.md](docs/AGENT-HARNESS-BRIEF.md).

It is decision support for research. It is not a diagnostic device, and nothing
in the data model lets you forget that: the disclaimer is a field on the report,
grades are computed rather than asserted, and uncalibrated scores can never be
rendered as probabilities.

### Design constraints that shaped everything

| Constraint | Consequence |
|---|---|
| Must run on one workstation (dev box here: RTX 3050 **4 GB VRAM**, 14 GB RAM, 12 cores) | CPU-first tools, conditional routing, no model that needs >4 GB in the default config |
| Marginal cost must approach zero | Only open weights, no mandatory external API, batch-free single-study inference |
| Medical data must not leave the machine | Local LLM default; remote providers need two independent opt-ins |
| Every finding must be explainable | Typed evidence graph with per-run provenance, not a prose pipeline |
| Must survive model churn | Adapters + manifests; the core imports no model library |
| Must not rebuild solved infrastructure | Orthanc for DICOM, OHIF for viewing, Postgres for state |

---

## 2. Component map

```
┌──────────────────────────────────────────────────────────────────────────┐
│  Evidence console (server-rendered HTML)          OHIF v3.13 (static app)│
│  /runs/{id}, /runs/{id}/findings/{fid}            images, SEG, SR         │
└───────────────┬───────────────────────────────────────────┬──────────────┘
                │ JSON + HTML                               │ DICOMweb
┌───────────────▼───────────────────────────────────────────▼──────────────┐
│  radion API (FastAPI)                                                     │
│    /api/v1/studies · /analyse · /runs · /worklist · /tools · /healthz     │
└───────────────┬──────────────────────────────────────────────────────────┘
                │ enqueue                    │ run (same code path)
┌───────────────▼──────────────┐   ┌─────────▼───────────────────────────────┐
│  Job queue (Postgres table,  │   │  Pipeline (modular monolith)            │
│  SKIP LOCKED)                │──▶│  ingest → classify → route → run tools  │
│  radion worker               │   │  → fuse → grade → report → export       │
└──────────────────────────────┘   └──────┬───────────────┬──────────────────┘
                                          │               │
                        ┌─────────────────▼──┐   ┌────────▼───────────────┐
                        │ Tool registry      │   │ Artifact store          │
                        │ adapter + manifest │   │ content-addressed masks │
                        └────────────────────┘   └────────────────────────┘
                                          │
              ┌───────────────────────────┼────────────────────────────┐
              ▼                           ▼                            ▼
      radion.lung-density      radion.nodule-candidates        radion.acquisition-quality
      (measured, CPU)          (predicted, classical)          (rule-based, metadata)
                                        │
                              radion.nodule-blob (predicted, classical, independent)

Storage: Postgres (catalogue, immutable evidence bundles, queue, audit)
Pixels:  Orthanc (DICOMweb) — we never store images ourselves
```

Four runtime processes, not fourteen: `api`, `worker`, `orthanc`, `db` (plus the
static viewer and a tiny nginx gateway that removes CORS from the equation).

### Why a modular monolith

The pipeline is a single Python package with hard internal boundaries (domain /
dicom / tools / reasoning / storage / api). Splitting inference into a separate
service would buy nothing on a single workstation and would cost a message
contract, a serialization format and a second deployment. The boundaries are
real - tools cannot import the database, the router cannot import DICOM - but
they are module boundaries, enforced by review and by the adapter contract, not
by HTTP.

The one place a network boundary is genuinely required is DICOM: Orthanc owns
pixels and DICOMweb. That boundary is a standard, not an invention.

---

## 3. Data flow

### 3.1 Ingest

`DirectorySource` (a folder) or `DicomwebSource` (QIDO/WADO against Orthanc)
produce a `StudyBundle`. Volumes are built with validated geometry:

* slices ordered by projection onto the slice normal (not `InstanceNumber`),
* `ImageOrientationPatient` checked for unit length and orthogonality,
* `PixelSpacing` and slice spacing required and checked for irregularity,
* HU via `RescaleSlope`/`RescaleIntercept`; mixed image sizes rejected.

A study whose geometry cannot be trusted **fails here** rather than producing
measurements that are silently wrong. This is the single most important
validation in the system: a 20% slice-spacing error is invisible in a report but
changes every volume and diameter.

### 3.2 Classification

`radion.dicom.classify` decides modality, body region and contrast from metadata
first (`BodyPartExamined`, descriptions, protocol) with a pixel-content
heuristic as fallback. Every decision carries a `reasons` tuple that is stored
with the study and shown in the UI. Nothing in the routing path is a black box.

### 3.3 Routing

The router answers three questions and records all three answers:

1. **May** this tool run (modality, anatomy, protocol, hardware)?
2. **Should** it run (clinical task hint, cost, redundancy)?
3. **Why not** (every skipped tool keeps a reason)?

Budgets are explicit (`max_tools`, `max_gpu_seconds`, `max_per_concept`,
maturity allow-list, commercial-use requirement, VRAM ceiling). The default
`max_per_concept = 2` exists *specifically* so that two independent tools can
look at the same question and disagree.

Skipped tools are persisted as `ToolRun(status=skipped)` inside the bundle, so
"the AI found nothing" and "the AI was never asked" are never the same thing in
a report.

### 3.4 Tool execution

Each selected adapter runs through one template method that measures wall/CPU/GPU
time and peak RSS, persists masks, materialises observations, and records
provenance. A crashing tool produces a `failed` run with its error and the study
continues. A study where every tool failed still produces a bundle that says so.

### 3.5 Fusion

Observations are clustered by `(concept, anatomy, laterality)` and, for
localised findings, by proximity (15 mm single-linkage). Then:

* presence is decided by **counting**, not averaging: present + absent is a
  `CONFLICTING` finding, not a 50% probability;
* consensus confidence is a noisy-OR **only** when every input is a calibrated
  probability (and the method string says "independence assumed", because that
  assumption is usually false); otherwise it is a labelled heuristic mean;
* measurement disagreement beyond 25% relative difference is recorded as a
  `Conflict` with a magnitude, and the individual values stay in the graph;
* severity, location and classification disagreements are recorded too.

`Finding` objects *reference* observations. Deleting the observations would
destroy the finding's justification, which is why nothing ever does.

### 3.6 Grading

Grades are computed from evidence properties, and the central distinction is
**measured vs predicted**:

| Grade | Meaning |
|---|---|
| A | ≥2 independent tools agree, pixel-level geometry, **calibrated probability**, complete provenance |
| B | deterministic measurement with geometry, **or** ≥2 agreeing tools, **or** a calibrated single tool |
| C | single uncalibrated prediction, rule-based judgement, no localisation, incomplete provenance, or an unresolved conflict |
| D | nothing checkable |

`derivation` is a field on every observation (`measured`, `predicted`,
`rule_based`, `imported`). A volume computed from voxel counts is a different
kind of claim from a nodule hypothesis, and the grading refuses to conflate
them. A rule-based judgement (our emphysema severity bucket) caps at C by
construction.

### 3.7 Report

Structure is deterministic and rule-based. Sections: Technique, Findings,
Quantitative results, Limitations. Every item carries `finding_ids`, which the
UI turns into trace links.

An LLM may add a narrative, and is constrained in four ways: it only sees a
de-identified JSON summary (no UIDs, no pixels, no identifiers); it may not be
the source of any structured content; its text is **rejected if it introduces a
number that is not in the payload**; and remote providers require
`RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION=true` in addition to being configured.
The rules-based report is complete without it.

### 3.8 Export

* **Source upload** - `--stow` first stores the source series, then the derived
  SEG/SR, because an overlay whose base study is absent is unviewable. Both are
  idempotent (content-addressed bundles, archive-side deduplication).
* **DICOM SEG** - one object per segment, binary, every source frame referenced,
  `CompletionFlag=COMPLETE`, property category/type from PS3.16 codes.
* **DICOM SR** - Comprehensive 3D SR containing a TID 1500 measurement report
  (`126000` root, which is what OHIF renders), with finding type, finding site,
  laterality, algorithm identification (family `123110` Artificial Intelligence)
  and UCUM units.
* **Evidence JSON** - the full structured bundle, including provenance.
* Export failures never lose an analysis: the bundle is persisted first, and the
  failure is audited.

---

## 4. The evidence model

Implemented in `src/radion/domain/`. Every model is frozen, extra fields are
forbidden, and ids are content-addressed (re-running an identical pipeline on an
identical study yields identical ids, which makes the whole thing idempotent).

```
ToolRun ──1:N──▶ Observation ──1:1──▶ GeometryRef ──1:N──▶ InstanceRef (SOP UID)
   │                  │                    │
   │                  │                    └── MaskRef (artifact sha256 + segment)
   │                  └── measurements[], confidence, derivation, severity
   └── Provenance (adapter, version, weights digest, params, preprocessing,
                   input fingerprint, device, timings, resources)

Finding ──N:M──▶ Observation        (a view, never a replacement)
   └── conflicts[], grade, grade_rationale, consensus_confidence
```

Deliberate improvements over a naive observation schema:

| Addition | Why |
|---|---|
| `derivation` (measured/predicted/rule_based/imported) | Stops a voxel count and a model guess from being graded alike |
| `Confidence.kind` + mandatory `calibration` for probabilities | An unnormalised score cannot masquerade as a probability |
| `Quantity.uncertainty_kind` required when uncertainty is present | An unlabelled error bar is worse than none |
| `MaskRef` = artifact digest + segment number | A mask can be verified, not merely referenced |
| `InstancesRef` on geometry | Click-to-source and SEG alignment depend on it |
| Content-addressed ids excluding timestamps | Idempotency and reproducibility |
| `Conflict` as a first-class object | "Models disagree" is a result, not a footnote |

Coded concepts never appear as bare strings. `src/radion/data/concepts.json` is a
frozen registry generated by `tools/build_concepts.py`, which verifies every
entry against DICOM's PS3.16 vocabulary (offline, via pydicom) or a SNOMED CT
terminology service at generation time. Concepts we invented (severity bucket,
"candidate") live in a `LOCAL` namespace and are visibly not SNOMED.

---

## 5. The tool contract

```python
class BaseAdapter:
    manifest: ToolManifest                 # capabilities, licences, resources

    def healthcheck(self) -> HealthReport
    def supports(self, study) -> SupportDecision     # may / may not, with reasons
    def prepare(self, ctx) -> Any                    # optional
    def infer(self, prepared, ctx) -> ToolResult      # optional
    def analyze(self, ctx) -> ToolResult              # or this, for simple tools
    def normalize(self, result, ctx) -> ToolResult    # optional
    def provenance_extras(self, ctx) -> dict          # weights digest, runtime
```

The pipeline calls one template method (`run`) that owns timing, error handling
and logging, so every tool - CPU, GPU, classical, remote - is measured and
recorded identically. Adapters never mint ids, never touch the database and
never write report text. They receive pixels plus validated geometry and return
*assertions plus masks*.

`ToolManifest` forces licence honesty: a tool that downloads weights must declare
the **weights** licence separately, and `commercial_use` is derived
conservatively (`False` for anything non-permissive, unknown, or non-commercial).

Adding a model is a new module plus a manifest. See
[docs/integration/adding-a-model.md](docs/integration/adding-a-model.md).

---

## 6. Storage

Postgres holds four things:

| Table | Content | Mutability |
|---|---|---|
| `studies` | catalogue + classification | upserted |
| `analysis_runs` | the full evidence bundle as one JSONB document | **immutable** |
| `jobs` | the queue, `FOR UPDATE SKIP LOCKED` | mutable state machine |
| `audit_log` | append-only record of ingest/analyse/export/stow/failures | append-only |

The bundle is the unit of record. Normalising fourteen evidence tables would buy
joins nobody runs and allow the bundle and its tables to disagree. A GIN index
on `evidence` supports containment queries if they are ever needed.

Masks are content-addressed blobs on disk (`<aa>/<bb>/<sha256>.npz`), written
atomically; the artifact id *is* the digest, so a mask cannot be silently
altered after a report cites it. Pixels are never copied into our storage -
Orthanc owns them, and we hold only identifiers and derived masks.

Idempotency: `content_key = hash(study, primary series, instance count, spacing,
pipeline version, tool versions)`. Same inputs and same tools reuse the previous
bundle instead of recomputing.

---

## 7. Security and privacy

| Requirement | Implementation |
|---|---|
| Local processing by default | All tools are local; the only outbound call is an explicitly configured LLM |
| PHI separation | `StudyMeta` and `SeriesMeta` have no fields for names/IDs/accession; direct identifiers stay in the PACS |
| No silent transmission | Remote narrative providers require `allow_external_transmission` *and* a configured provider; refusal is a hard error |
| Audit | Every ingest, analyse, export, STOW and failure is appended to `audit_log` with study UID, actor and detail |
| Access control | Optional `X-API-Key` on `/api/*`; Orthanc runs with authentication on; the console is read-only |
| Encryption | Out of scope here: deploy behind TLS (the gateway is the natural place) and use encrypted volumes |
| Least privilege | Containers run as a non-root user; the worker needs no inbound ports |

What is *not* claimed: this is not a validated de-identifier. De-identification
for research export is a separate, deliberate workflow (see
`docs/integration/test-data.md`), and nothing in this repository strips burned-in
pixel annotations.

---

## 8. Deployment

`docker compose up --build` brings up `db`, `orthanc`, `api`, `worker`, `ohif`
and `gateway`. Two URLs:

* `http://localhost:8100` - evidence console
* `http://localhost:8101/viewer?StudyInstanceUIDs=...` - OHIF with the SEG/SR
  series already stored in the archive

Same-origin proxying through the gateway removes CORS entirely, which is the
single most common cause of "the viewer shows nothing".

### The desktop shell

`tools/bundle.py` builds one download per OS. The user double-clicks
`Radion.cmd` (Windows), `Radion.app` (macOS) or `radion` (Linux): the Electron
shell in `desktop/` starts the bundled Python and PostgreSQL through
`radion.desktop` and loads the Assistant start page (`/assistant`). The shell
draws no frame, so the page it opens owns the title bar: the sidebar head is the
drag handle and carries the window controls, and the desktop shell keeps that
sidebar expanded. The entry URL is written once, in `home_url()` in
`src/radion/desktop.py`, printed as the readiness line, and matched by the regex
in `desktop/src/main.ts`. Change one and the other must follow.

No Kubernetes. No service mesh. If this ever needs to scale, the queue already
supports multiple workers and Orthanc can be swapped for dcm4chee without
touching our code because the boundary is DICOMweb.

---

## 9. What we do not have

Stated plainly, because pretending otherwise is how projects like this fail:

* **No clinically validated model.** The two nodule detectors are classical and
  graded C. TotalSegmentator is supported by an adapter path but is not in the
  default set (weights download, 6-11 GB VRAM at full resolution). No CT-CLIP,
  no VLM inference in the loop.
* **Narrow detector coverage.** Built-in pathology detectors target chest CT.
  The measurement harness also supports radiograph and MR benchmark tasks
  (ADR 0013).
* **Benchmark coverage is incomplete.** Task packs, scoring and replay exist;
  the recorded results are engineering baselines, not clinical validation. No
  interpretation tasks have been scored. See [agent evaluation](docs/EVALUATION-AGENT.md).
* **No custom OHIF extension.** The console provides traceability; OHIF provides
  images and SEG/SR rendering. A panel inside OHIF is 2-5 days of work and was
  correctly deferred (ADR 0006).
* **No prior-study comparison.** `tracking_identifier` is implemented for SR but
  no longitudinal linkage policy exists yet (ADR 0010).
* **No PACS write-back beyond STOW of the SEG/SR objects**, and no worklist
  integration.
* **No de-identification pipeline.** Deliberately out of scope; ingesting
  research data is a documented workflow.
* **No evaluation results on clinical data.** `EVALUATION.md` reports phantom
  metrics (sensitivity 1.00 on planted lesions >= 6 mm, Dice 0.92-0.93, 37 s and
  $0.0004 per study on CPU) and states plainly that these are engineering
  validation, not clinical validation. The harness is built to accept a real
  cohort; none has been run.

---

## 10. Decision records

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-modular-monolith.md) | Modular monolith, not microservices |
| [0002](docs/adr/0002-evidence-model.md) | Typed evidence graph with derivation and conflicts |
| [0003](docs/adr/0003-orthanc-dicomweb.md) | Orthanc as the imaging gateway; DICOMweb as the boundary |
| [0004](docs/adr/0004-ohif-and-console.md) | OHIF for viewing, evidence console for traceability |
| [0005](docs/adr/0005-reject-mercure.md) | Explicit imports and a watched local inbox; no Mercure |
| [0006](docs/adr/0006-no-ohif-extension-yet.md) | No OHIF extension in phase 1 |
| [0007](docs/adr/0007-postgres-queue.md) | Postgres queue, not Celery/Redis/Temporal |
| [0008](docs/adr/0008-reject-monai-deploy.md) | Reject MONAI Deploy as a runtime |
| [0009](docs/adr/0009-adapter-contract.md) | Adapter + manifest plugin contract |
| [0010](docs/adr/0010-dicom-sr-seg-export.md) | SEG + TID 1500 SR as the persistence format |
| [0011](docs/adr/0011-identity-unconfirmed.md) | Chest CT as the first vertical slice (original record missing from the repo; tombstone records the in-repo evidence) |
| [0012](docs/adr/0012-llm-boundary.md) | LLM writes narrative only; validated and opt-in |
| [0013](docs/adr/0013-instruments-and-scoreboard.md) | The product is instruments and a scoreboard for agents; breadth from tasks |
| [0014](docs/adr/0014-pixels-to-agents.md) | When rendered pixels may reach an agent |
