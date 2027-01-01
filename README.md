# Radion: open source AI radiology harness with MCP tools for medical imaging agents

Instruments and a scoreboard for radiology agents.

Radion is an open source (AGPL-3.0-or-later) harness for building and
evaluating AI agents that work on medical images: DICOM chest CT, chest
X-ray and MR studies, viewed and measured through deterministic MCP tools,
with every measurement traceable to its source images, tool version and
parameters. It is for radiology AI researchers, medical imaging engineers
and agent builders who want to benchmark a model on imaging tasks against
reference data instead of trusting a demo, and for clinicians reviewing
what an agent produced: findings and reports are an editable draft for
clinician review, with accept, correct and reject controls, not an
autonomous diagnosis.

If you searched for an MCP server for DICOM, a radiology agent benchmark, a
chest CT measurement tool, or an open source reading room workstation with
OHIF and Orthanc, this repository is that stack, self-hosted with Docker.

Radion measures structures in medical images and records how each measurement was made. A reviewer can trace an observation back to the source images, tool version and parameters.

Radion provides tools for viewing, measuring and segmenting images over MCP. A benchmark scores agent outputs against reference data. The quality of those references limits what each score can tell us.

Agents start with [AGENTS.md](AGENTS.md) and the [active documentation index](docs/README.md). Product work order is in [ROADMAP](ROADMAP.md), design principles in [harness brief](docs/AGENT-HARNESS-BRIEF.md), and the target tool set in [tool catalogue](docs/TOOL-CATALOGUE.md).

> **Research and decision support only.** Not a medical device. Every report
> carries the disclaimer as a field, not a footnote. Nothing here has been
> clinically validated.

---

## The instruments, the Reading Room, and the scoreboard

```bash
./scripts/try-it.sh          # build synthetic CT, score the oracle and replay one task
./scripts/try-it.sh --replay RUN_ID  # use any run ID printed above
./scripts/try-it.sh --calibration    # accuracy by evidence grade, no model or spend
radion mcp --transport stdio # the instruments, grouped into toolsets
radion bench report          # regenerate docs/EVALUATION-AGENT.md
```

* **Reading Room (`docs/READING-ROOM.md`):** a dark-by-default two-pane radiology
  workstation at `/studies/<uid>` where a radiologist watches the built-in agent
  runner or an external MCP harness step through slices in real time over SSE,
  sees the animated crop FOV locator and visited-slice rail on the Live Reading
  Viewport (with a 1-click OHIF Viewer toggle), measures directly on the canvas
  using the exact same deterministic harness tools, reviews each finding
  (`accept` / `correct` / `reject` — compiling accepted and corrected cases into
  a zero-PHI `site-reviewed` task pack), and saves a linked report in English or
  Portuguese.

185 benchmark tasks across four public packs (CT, radiograph, MR), with an
**oracle** ceiling at zero error on every one and a **scripted** floor with no
model. The oracle feeds the reference mask to the real measurement tool, so it
proves the *plumbing*: study loading, index order from voxel to patient
millimetres, unit conversion. It does **not** prove the measurement definition,
because the derivation and the tool read the same geometry — a shared mistake
would cancel out. The independent check on a definition is a hand-measured
structure of known size, and the phantom's planted nodules are exactly that.

> **Counts source:** benchmark task counts restated in this README (including
> the table below) are not the source of truth. The single source for counts
> is the generated report [`docs/EVALUATION-AGENT.md`](docs/EVALUATION-AGENT.md)
> (regenerate with `radion bench report`); [`docs/CLAIMS.md`](docs/CLAIMS.md)
> is the citing document. Verify any count here against the generated report
> before quoting it. (Pointer added 2026-12-23; no count value changed.)

`docs/EVALUATION-AGENT.md` is generated from real runs, never typed. These are
engineering measurements, not clinical validation. Two things it does not yet
measure: the **interpret** skill (no pack ships labelled findings), and anything
about narrow errors — a family with three tasks has no estimable interval.

The instruments without the scoreboard are a demo; the scoreboard without the
instruments measures guessing. The pipeline below is what supplies the hints an
agent can optionally ask for.

## What the evidence compiler does

The compiler takes **thin-section chest CT** from ingestion to traceable
evidence in the reading room:

```
DICOM study (folder, or DICOMweb/Orthanc)
  → ingest + geometry validation + HU conversion
  → classify (modality, body region, contrast) with recorded reasons
  → route: pick only the tools that apply, record why others were skipped
  → run independent tools (CPU, no weights required)
  → typed evidence: one observation per claim, each with provenance
  → fuse: cluster, corroborate, and record disagreement
  → grade: A/B/C/D from measured-vs-predicted evidence, using the evidence rubric
  → structured report (rules-based; optional validated LLM narrative)
  → export: DICOM SEG + TID 1500 SR + JSON
  → view: OHIF for images/SEG/SR, evidence console for traceability
```

Two independent nodule detectors run by default and corroborate each other, so
the multi-model path is exercised with real disagreement mechanics rather than a
diagram.

### Verified in this repository

| Capability | Status |
|---|---|
| DICOM ingest with strict geometry validation + Enhanced Multi-frame DICOM expansion (`P2`) | ✅ tested |
| Safe browser DICOM/zip upload + NIfTI-1 (`.nii`/`.nii.gz`) import (`from_dicom=False` guard) | ✅ tested |
| Study classification with recorded reasons | ✅ tested |
| Conditional routing with per-tool skip reasons | ✅ tested |
| Three tools + two independent nodule detectors | ✅ tested |
| Typed evidence graph, content-addressed ids, idempotent re-runs | ✅ tested |
| Fusion: corroboration, conflict detection, measurement reconciliation | ✅ tested |
| Evidence grading (measured vs predicted) | ✅ tested |
| DICOM SEG export, valid for OHIF hydration | ✅ tested |
| DICOM SR TID 1500 export | ✅ tested |
| Postgres queue with retries, idempotency, lock reclamation | ✅ tested |
| HTTP API + dark-by-default Reading Room workstation (`docs/READING-ROOM.md`) | ✅ tested |
| Built-in multimodal agent runner + live external MCP ledgering streamed over SSE | ✅ tested |
| MCP instruments organized into toolsets (`map_point`, `find_extreme`, `measure_cobb`, RECIST, `series_uid`) | ✅ tested |
| Physician finding review (`accept`/`correct`/`reject`) → zero-PHI `site-reviewed` pack + EN/PT report | ✅ tested |
| LLM narrative guardrails (rejects invented numbers; ADR 0014 data-class guard) | ✅ tested |
| `docker compose up` stack (db, orthanc, api, mcp, worker, ohif, gateway) | ✅ smoke-tested |
| Watched inbox for batch import and a worklist ordered by recency | ✅ tested |
| Evaluation harness & benchmark (185 tasks across 4 packs, detection, Dice, calibration) | ✅ tested |

### What it does **not** do

Built-in pathology detectors are limited to chest CT. There is no
multi-sequence spatial registration across
different frames of reference, and no clinically validated model. Live frontier
model benchmark runs (`B3`) and anatomy/promptable segmentation models (`B4` /
`T2`: TotalSegmentator, MedSAM2) are next on the roadmap. No PACS HL7 worklist
and no built-in de-identification pipeline. See
[ARCHITECTURE.md §9](ARCHITECTURE.md#9-what-we-do-not-have) for the honest list
and [ROADMAP.md](ROADMAP.md) for what comes next.

---

## Quickstart (Docker, one command)

```bash
git clone https://github.com/cYoren/radion && cd radion
cp .env.example .env          # change the passwords if this is not localhost
# the API key is required: without it the API answers 503 and MCP will not start
sed -i "s/^RADION_API_KEY=.*/RADION_API_KEY=$(openssl rand -hex 32)/" .env

./scripts/demo.sh             # up + phantom + analyse + print URLs
```

`scripts/demo.sh` is idempotent: it starts the stack, waits for health, generates a
synthetic chest CT with three known nodules, ingests it, analyses it, writes
SEG/SR back to the archive, then imports public NIH ChestX-ray14 radiographs
for viewing. It prints links to the assistant start screen, worklist, scorecard
and chest CT study.
The first run also pulls or builds the container images.

Equivalent manual steps, if you prefer:

```bash
docker compose up --build -d
docker compose exec api radion phantom --out /data/inbox/phantom
docker compose exec api radion ingest --dir /data/inbox/phantom --analyse --stow
```

## Local test gates

Use Python 3.12 and install the development extra first:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

Run the local gate (target under three minutes; hard stop at 300 s) with:

```bash
./scripts/test-fast.sh
```

Run the complete local suite with:

```bash
./scripts/test-full.sh
```

The fast gate excludes tests marked `slow`, `integration`, `network`, `gpu`, or
`postgres`. Those tests remain in the full suite. Optional MCP tests skip with
`pytest.importorskip("mcp")` when the `mcp` extra is not installed.

`tests/test_reading_room.py::test_reading_room_end_to_end_upload_run_sse_correct_and_report`
is marked `flaky` because its SSE completion assertion can race the background
run under load. Reproduce with:

```bash
for run in $(seq 1 10); do PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_reading_room.py::test_reading_room_end_to_end_upload_run_sse_correct_and_report || break; done
```

This test stays in the full suite and is not retried.

Then open:

* **http://localhost:8100/assistant** – the start screen (also what the desktop app opens on): ask for a read, pick a study, model and tools, and follow the runs
* **http://localhost:8100/worklist** – the reading list: recent studies, drag-and-drop DICOM/zip/single-image upload, one-click public demo radiographs, and NIfTI-1 import
* **http://localhost:8100/studies/&lt;uid&gt;** – two-pane Reading Room: Live Reading Viewport (animated agent FOV crop locator, slice rail, zoomed loupe, click-to-measure calipers, 1-click OHIF toggle) + live SSE agent steps, finding review, and linked EN/PT reports
* **http://localhost:8100/settings** – connect a model provider (local Ollama or a remote OpenAI-compatible endpoint) and manage remote transmission; advanced/research screens live in a collapsed section here
* **http://localhost:8101/viewer** – standalone OHIF Viewer with images and AI segmentations stored in Orthanc

Research and builder tools are deliberately tucked under **Settings → Advanced and research tools**: the benchmark scorecard, MCP Connect snippets, Agent harness lab and Agent runs supervision workspace. The Electron desktop shell opens on the Assistant start screen, not the agent-runs workspace.

Analyse archive studies explicitly with `radion analyse --study-uid <uid>`.
For local batches, enable the folder watcher with `RADION_INBOX_WATCH_ENABLED=true`.

### Who can read all this

The console renders study metadata, findings and reports, so it is treated like
any other PHI surface:

* Every published port in `docker-compose.yml` binds to `127.0.0.1`. Reaching the
  stack from another machine is a deliberate edit, not a default.
* `/api/*` requires the key from `RADION_API_KEY`, sent as `X-API-Key: <key>` or
  `Authorization: Bearer <key>`. With the variable unset the API answers 503: an
  unconfigured key is an error, never a disabled check.
* The MCP HTTP transport requires the same key and refuses to start without it.
  The `stdio` transport needs nothing, because it inherits the caller's trust.
* The console pages are open only while `RADION_CONSOLE_PASSWORD` is empty. Set it
  (HTTP Basic, any username) before the console can be reached from elsewhere.
* Only the console's own pages may use it. A request for a name the install does
  not know, or a request sent by a page of another site, is refused with 403. By
  default the known names are `localhost`, `127.0.0.1` and `::1`. For other machines
  set `RADION_ALLOWED_HOSTS`, for example `reading-room.example,192.168.1.20`. A
  reverse proxy must pass the original `Host` header, port included. Requests with
  a valid API key work under any name.
* `/healthz` answers with a status word. The version, tool health, archive
  reachability, queue depth and artifact path live at `/healthz/detail`, behind
  the key, and `/metrics` is behind the key as well.

The built-in tools run on CPU. Ports are
configurable in `.env` (`RADION_GATEWAY_PORT`, `RADION_API_PORT`,
`ORTHANC_PORT`, `RADION_DB_PORT`); DICOM C-STORE stays on 4242.

### Try your own image

```bash
./scripts/try-image.sh ~/chest.png       # a PNG / JPEG
./scripts/try-image.sh ~/dicom/study/    # a folder of DICOM files
./scripts/try-image.sh ~/dicom/one.dcm
```

A plain image is wrapped as a single DX DICOM with an **assumed** frontal chest
view (`ViewPosition=PA`), no identifiers and no physical pixel spacing; the
wrapper prints that assumption. Everything else must arrive as DICOM.

| Input | What happens |
|---|---|
| Chest radiograph | Open it in the reading room. Physical measurements need stated pixel spacing. |
| Chest CT | Applicable CT tools run and record their evidence. |

### Connect an agent (MCP)

The harness is served at **http://localhost:8812/mcp** (streamable HTTP) and over
stdio with `radion mcp --transport stdio` (ready-to-paste client configs are rendered live at `/connect`).
The MCP server exposes instruments through toolsets, including `list_studies`, `get_study`, `list_series`, `get_acquisition`, `find_landmarks`, `find_extreme`, `map_point`, `render_view` (with `series_uid`, overlays, and inline PNG delivery), `measure_distance`, `measure_bidimensional` (RECIST 1.1 4-point caliper), `measure_cobb`, `measure_angle`, `measure_area`, `measure_roi`, `measure_mask`, `measure_ratio`, `measure_profile`, `segment_region`, `segment_threshold`, `calculate`, `check_quality`, `get_evidence`, `propose_finding`, and `draft_report`. External MCP sessions targeting a study automatically stream every tool call into the Reading Room ledger.

Any MCP client can build a pipeline over it. With the Python SDK:

```python
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

async with streamable_http_client("http://localhost:8812/mcp") as streams:
    async with ClientSession(streams[0], streams[1]) as session:
        await session.initialize()
        views = await session.call_tool("render_view", {"study_uid": uid, "slice_index": 60})
```

Write tools are enabled in the demo with `RADION_MCP_ALLOW_WRITES=true`; set it
to `false` for a read-only harness.

## Quickstart (local Python, no Docker except Postgres)

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,mcp]"
docker run -d --name radion-pg -p 55432:5432 \
  -e POSTGRES_USER=radion -e POSTGRES_PASSWORD=radion -e POSTGRES_DB=radion \
  postgres:17-alpine

export RADION_DATABASE_URL=postgresql+psycopg://radion:radion@127.0.0.1:55432/radion
export RADION_ARTIFACTS_DIR=$PWD/var/artifacts RADION_WORK_DIR=$PWD/var/work
export RADION_INGEST_DIR=$PWD/data/inbox
# Task packs and their answers default under /var/lib/radion (a packaged
# deployment runs as an unprivileged user). Point them into the checkout.
export RADION_BENCH_PACKS_DIR=$PWD/packs RADION_BENCH_PRIVATE_DIR=$PWD/bench-private

radion init-db
radion phantom --out data/inbox/phantom
radion analyse --dir data/inbox/phantom        # prints the report
radion serve --with-worker                     # http://localhost:8811
```

### Desktop install (no Python, no Postgres, no admin)

`python tools/bundle.py --target windows-x86_64|macos-arm64|linux-x86_64` builds
one download per OS in `dist/`. The radiologist unzips it and double-clicks
`Radion.cmd` (Windows), `Radion.app` (macOS) or `radion` (Linux Electron app):
the bundled Postgres starts, the Assistant start screen opens, and dropped exams
are analysed.
Data lives in `%LOCALAPPDATA%\radion`, `~/Library/Application Support/radion` or
`~/.local/share/radion`. On Linux the desktop app is built into
`dist/radion-linux-x86_64/` (Electron shell, no browser chrome or top bar) and
`scripts/install-desktop-linux.sh` installs it under
`~/.local/share/radion-desktop` with an app-launcher entry and icon. Before any
link is published, `docs/DESKTOP-RELEASE.md` is run on clean machines.

### Reading on one machine: `serve --with-worker`

`--with-worker` runs the analysis worker on a thread inside the same process, so
a study dropped on the worklist is analysed without a second terminal:

1. `radion init-db`
2. `radion serve --with-worker`, then open <http://127.0.0.1:8811/assistant> (the
   start screen) or <http://127.0.0.1:8811/worklist> (the drop zone)
3. Drop a DICOM folder, `.zip`, `.dcm` or radiograph on the drop zone. The exam is
   marked `restricted` (ADR 0014), analysed in place, and the reading room opens
   with the slice, the instruments, the findings and the report.

Without `RADION_API_KEY` the console and the reading room work and `/api/v1`
answers 503, which is what stops an unconfigured API being left open. Agents
connecting over HTTP or MCP need one.

The same on Windows (PowerShell), with the paths that OS uses:

```powershell
uv venv --python 3.12; uv pip install -e ".[dev,cxr,mcp]"
$env:RADION_DATABASE_URL = "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion"
radion init-db
radion doctor                                  # paths, codecs, database, ports
radion phantom --out data\inbox\phantom
radion analyse --dir data\inbox\phantom
radion serve                                   # http://localhost:8811
```

`docs/CROSS-PLATFORM.md` has the same for macOS, the per-OS data paths in one
table, and how each OS starts and stops the three processes.

On Windows and macOS the default paths resolve per OS (`%LOCALAPPDATA%\radion`,
`~/Library/Application Support/radion`) instead of `/var/lib/radion`; an
`RADION_*` environment variable still wins on all three. `radion doctor` prints
the resolved paths, the Python and uv versions, whether Postgres is reachable,
whether every DICOM decoder is available, whether long paths and case
insensitivity are in effect, and whether the ports are free. It is the first
command to run when something will not start.

## Try the failure modes (they are the interesting part)

```bash
# Severe emphysema: LAA-950 lands in the severe band, finding is rule-based (grade C)
radion phantom --out data/inbox/emph --variant emphysema
radion analyse --dir data/inbox/emph

# Healthy: the emphysema finding is explicitly ABSENT, not missing
radion phantom --out data/inbox/healthy --variant healthy
radion analyse --dir data/inbox/healthy

# Disagreement: cap redundancy at one detector and note the "not run" reason
RADION_MAX_PER_CONCEPT=1 radion analyse --dir data/inbox/phantom
```

---

## How it is built

| Layer | Choice | Why |
|---|---|---|
| Pixels | **Orthanc** 1.13 via DICOMweb | A PACS is solved; we must not build one |
| Viewer | **OHIF** 3.13 | Same reason, plus native SEG/SR from DICOMweb |
| State | **Postgres** (catalogue, immutable bundles, queue, audit) | One dependency, no broker |
| DICOM I/O | **pydicom** + **highdicom** | SEG/SR writing with correct geometry and codes |
| Tools | adapters + manifests | Adding a model never touches the orchestrator |
| LLM | provider adapters, off by default | Narrative only, validated, two opt-ins for remote |

Read [the roadmap](ROADMAP.md) for the remaining work and how to verify it.
[ARCHITECTURE.md](ARCHITECTURE.md) covers the design and
[REUSE](docs/REUSE.md) for active dependency and reuse decisions. [LICENSE_MATRIX.md](LICENSE_MATRIX.md)
separates code licences from **weights** licences, which is where most "open"
medical models are not open.

### Repository layout

```
src/radion/
  domain/      evidence model, geometry, coded concepts        (pure, no I/O)
  dicom/       DICOMweb client, ingest, classification
  tools/       adapter contract, registry, router, builtin tools
  reasoning/   fusion, grading, reporting, narrative guardrails
  pipeline/    orchestration, materialisation, provenance, hardware
  storage/     Postgres schema/queue, content-addressed artifacts
  export/      DICOM SEG + SR, batch review export
  api/         FastAPI + evidence console templates
  synthetic/   chest CT phantom with ground truth
examples/      a complete third-party tool, installed as a separate package
tools/         concept registry generator
tests/         unit and integration tests
docs/adr/      decision records
```

## The evidence model in one paragraph

A `ToolRun` carries full provenance (adapter, version, weights digest,
parameters, preprocessing, input fingerprint, device, timing, resources). It
emits `Observation`s, each a single claim with a typed `Confidence` (a
probability must declare its calibration), a `derivation` (`measured` /
`predicted` / `rule_based`), and a `GeometryRef` naming the exact SOP instances
and, where applicable, a content-addressed mask plus segment number. `Finding`s
reference observations rather than replacing them; `Conflict`s record
disagreement with a magnitude. That graph is why "why did the system produce
this?" is answerable.

## Testing and evaluation

```bash
pytest                                  # DB tests self-create radion_test
python -m radion.evaluation \
    --variants nodules,healthy,emphysema --out eval-report.json
```

The evaluation harness runs the real pipeline against labelled data and reports
sensitivity, false positives per study, diameter error, Dice, latency and cost.
Current phantom numbers and - more importantly - the explicit limits of what they
mean are in [EVALUATION.md](EVALUATION.md).

The suite asserts against phantom ground truth (nodule diameters within 2 mm,
laterality, lung volumes, emphysema grade, SEG frame alignment, SR template
identity, queue retry/reclaim semantics, and that a heuristic score can never be rendered as a probability).

## Licence

GNU AGPL-3.0-or-later. If you distribute radion or run a modified version as a
network service, the AGPL requires you to offer the corresponding source under
the same licence. No third-party GPL/AGPL code is linked into `src/radion`;
copyleft components (Orthanc) are consumed across a protocol boundary. See
[LICENSE](LICENSE) and [LICENSE_MATRIX.md](LICENSE_MATRIX.md).
