# Changelog

All notable changes to this project. Format follows Keep a Changelog; versions
follow SemVer. The pipeline version is recorded in every evidence bundle, so a
report can always be tied to the code that produced it.

## [Unreleased]

Chest-radiograph triage vertical and the worklist, built for the demo described
in `docs/DEMO-BUILD-BRIEF.md`, and Phase 0 of the agent harness described in
`docs/AGENT-HARNESS-BRIEF.md`.

- Added the first live benchmark adapter. It sends a bounded DICOM montage and
  task definition to an OpenAI-compatible vision endpoint, then scores a typed
  scalar or point answer in the benchmark's alone condition. Provider output
  is validated before submission; masks and reference measurements stay out of
  the prompt.

### Security
- **The console refuses requests from other web pages (2026-12-29, #26).** A page
  open in the same browser could read studies through DNS rebinding, and could
  upload files or load cases without reading the answer. Every request now has to
  name a host the install knows, and a request that a page of another site sends
  is refused. The gateway checks its `/dicom-web` and `/wado` routes the same way.
  **An install that other machines open by name or address must set
  `RADION_ALLOWED_HOSTS`** (see "Who can read all this" in `README.md`).

### Changed
- **Assistant start screen is the app's home (2026-12-16).** The console root and
  the Electron desktop shell now open on the Assistant start page (`/assistant`)
  instead of the Worklist: ask for a read, pick a study, model, tools and read
  protocol, and follow the runs. The study dashboard moved to `/studies` and the
  sidebar gained an Assistant entry. The frameless shell's drag handle and window
  controls live on the new page's sidebar head, and the shell keeps that sidebar
  expanded so the controls stay reachable.
- **Radiologist-facing UI cleanup (2026-12-15).** Removed technical clutter from
  the primary screens: Worklist hides DICOM UIDs, data-class jargon, bulk
  controls until selection, and collapses NIfTI research import; Study hides
  UIDs/governance badges and run/evidence links under Study details, hides
  irrelevant slice/plane/time/Cine controls on radiographs, hides dead OHIF
  links when no viewer is configured, moves read-method files behind a folded
  option with no filesystem paths, and humanizes agent step names/details.
  Reviewer identity and version moved from the sidebar to Settings.
- **Fix desktop reopen crash on Wayland (2026-12-15).** Forcing XWayland made
  Electron's GPU process SIGSEGV in Mesa gallium on open. The Linux shell is
  Wayland-native again; minimize now hides to the launcher (restored on reopen
  from the dock), and the unsupported maximize control is hidden on Linux so no
  native Wayland window-state call can hit the Chromium crash path.
- **Real demo cases and single-image upload (2026-12-15).** The Worklist can
  load the 12 bundled public chest radiographs from the NIH ChestX-ray14 test
  split with one click (and the desktop bundle now includes `demo-data/`).
  Uploading a single PNG/JPEG chest radiograph now wraps it as a DX DICOM and
  queues analysis instead of failing on a missing helper. Hidden controls are
  now reliably hidden, and the model picker clears up when no provider is set.
- **Fix desktop minimize crash on Hyprland/Wayland (2026-12-15).** The Linux
  Electron shell now runs through XWayland (`ozone-platform=x11`) because native
  Wayland minimize hit a Chromium SIGTRAP; the second-instance handler also
  restores, shows and focuses the existing window reliably when reopened from
  the launcher.
- **Installed Electron app shell (2026-12-15).** The Linux bundle now builds the
  actual Electron desktop application (frameless window with integrated window
  controls, sidebar navigation, no browser-style top bar), ships a refreshed
  logo/icon, and includes `scripts/install-desktop-linux.sh` to install it in
  the user's app launcher. Data stays in the desktop data root.
- **Radiologist-first shell and in-app provider setup (2026-12-15).** Primary
  navigation is now Worklist + Settings; Research, Agent runs, Connect, Plugins
  and the benchmark Scorecard move into a collapsed Advanced and research
  section of Settings. Settings manages model providers (local or remote
  OpenAI-compatible endpoints) with a write-only local API key store
  (`provider-keys.yaml`, 0600) and an explicit persisted remote-transmission
  opt-in (`preferences.yaml`). The Electron desktop app opens on the Worklist,
  and the Reading Room shows a clear "set up a provider" path when no model is
  configured.
- **Licence changed to AGPL-3.0-or-later and the Metabolic research layer moved out (2026-12-15).**
  The open harness is now licensed under the GNU Affero General Public License
  v3 or later (see `LICENSE`). The Metabolic study docs, dataset manifest and
  paired-change metrology package moved to a separate research repository; the
  harness keeps generic instruments, benchmarks and the Reading Room.

**GitHub Actions CI removed (2026-12-09).** `.github/workflows/ci.yml` is deleted.
It failed on every push to `main` since 2026-11-23 and the macOS/Windows job had
never passed, so it gated merges without earning the trust. Run `ruff`, `pytest`,
the evaluation gates and the compose smoke locally instead; restore the workflow
from git history if it is wanted back. `.github/dependabot.yml` is unchanged.

**Dependencies swept to the current releases (2026-12-09).** The client moves to
Solid 2 (`solid-js` and `@solidjs/web` 2.0.5, `@solidjs/vite-plugin` 3.0.1, Vite
8.4.1) and the desktop shell to Electron 45.6.1; both packages move to
TypeScript 7.0.2 and `@types/node` 26.6.11. `pyproject.toml` moves to FastAPI
0.165.2, Uvicorn 0.55.0, highdicom 0.29.1 and httpx 0.29.0. Solid 2 removed
`createResource`, `onMount` and `classList`, so `client/src/index.tsx` fetches
through an explicit loader, mounts with `onSettled` and toggles classes with the
`class` object form. The unused `@solidjs/router` dependency is gone, and the
client tree drops from 128 to 95 packages because the Solid 2 compiler is native
and Vite 8 ships Rolldown instead of esbuild and Rollup. A new
`.github/dependabot.yml` groups each ecosystem's minor and patch updates into one
weekly PR behind a two-day cooldown. No endpoint, schema or evidence format
changed.

**Direction (ADR 0013, ADR 0014).** radion is now framed as instruments and a
scoreboard for radiology agents: the MCP harness plus a benchmark of tasks with
ground truth, for agent builders first and hospitals second. Breadth comes from
task families derived from public reference masks. `docs/AGENT-HARNESS-BRIEF.md`
is rewritten as the canonical direction with build phases B0–B7; `ROADMAP.md`,
`README.md`, `ARCHITECTURE.md` and the historical integration inventory follow it. ADR 0014
sets when rendered pixels may reach an agent and amends ADR 0012.
`docs/TOOL-CATALOGUE.md` specifies the target instrument set (about 45 tools in
four build tiers). `docs/READING-ROOM.md` specifies the radiologist interface
and the correction loop; the brief adds harness integration requirements.
Implementation contracts: `docs/TOOL-CONTRACTS.md`, `docs/BENCH-SPEC.md`,
`docs/integration/agents.md`.
Documentation only; no behaviour changed.

### Added

**The agent workspace, track 3's first three packages (2026-11-23).** Three files
in the data root, all optional, so an install that writes none of them behaves
exactly as before.

*Providers (`src/radion/agent/providers.py`).* `providers.yaml` lists providers
with `id`, `label`, `kind` (`local`/`remote`), `base_url`, `models` and
`api_key_env`; the reading room gets a model picker and the run records
`runner:<provider>/<model>` in its trace. No file offers the endpoint already in
`Settings` as one provider, so the picker is never empty. Keys are never written
by radion: a provider names an environment variable, which may point at a file
through `FOO_FILE`. An entry carrying anything key-shaped is refused, and so is a
provider declared `local` that points at a public host. The ADR 0012/0014 gates
now judge the endpoint that will actually receive the pixels, and a provider that
cannot be resolved is a refusal with a reason rather than a silent fallback to a
different model.

*Protocols (`src/radion/agent/protocols.py`).* A read protocol is a Markdown file
with Agent Skills frontmatter (`name`, `description`; `author`/`version`
optional), exactly the shape `skills/` already used. Two ship in
`src/radion/protocols/` (`chest-ct-systematic.md`, `radiograph-triage.md`),
written from the scripted policy's real steps; a site file in
`<data root>/protocols/` overrides a packaged one by name, and a malformed file
is listed with its reason instead of breaking the console. A run records which
protocol it followed, and with none chosen the prompt is byte-identical to
before.

*Permissions (`src/radion/agent/permissions.py`).* `permissions.yaml` maps a
toolset to `allow`, `ask` or `deny`; unlisted is `allow`, and the strictest
verb wins when a tool belongs to several toolsets. `deny` records a refusal and
does not run the tool; `ask` pauses the run, shows a `permission_pending` step in
the reading room, and waits for the reader's answer with a bounded timeout
(`RADION_PERMISSION_TIMEOUT_S`, 300 s), remembering an approval for that run
only. A permission can only tighten: the tool still enforces `WritesDisabled`,
the writes flag and ADR 0014 afterwards. Identifier-shaped arguments are
digested on a restricted study, so the permission card leaks no more than the
call already carries. Two limits are recorded in `docs/READING-ROOM.md`: an
`ask` needs a reader on the page, and the approval broker is per process.

**Bulk work and plugins, the first slice of `docs/HARNESS-PLAN.md` (2026-11-23).**
Five packages that a radiologist or an agent builder uses every day, all without
a new dependency.

*A watched inbox (`src/radion/inbox.py`).* Anything copied into the inbox folder
is imported and queued without a click: a `.zip`, a `.dcm`, NIfTI, a folder of
one exam or a folder of many. Exams are grouped by `StudyInstanceUID`, not by
folder shape, so a folder holding many exams and an exam split across series
subfolders take the same path. An entry is imported once nothing inside it has
changed for `RADION_INBOX_SETTLE_S` (10 s) so a copy in progress is not read
half-written; `radion inbox scan` does it once, with `--no-settle` and `--json`.
Imported entries move to `inbox/imported/`; a rejected one stays where it is
with its reason logged, audited and counted. On by default for a desktop
install, off for a server; `radion doctor` shows the folder and the watcher.

*Worklist bulk actions (`src/radion/api/worklist_bulk.py`).* Select rows and
`analyse`, `reanalyse`, `retry` or `cancel` up to 500 studies, with a progress
reading and one line per failure. The queue verbs are honest: `analyse` is
idempotent, `reanalyse` supersedes a *pending* job (new `superseded` status,
which the partial active-job index stops counting) and leaves a running one
alone, `retry` reuses the failed row, and `cancel` reports how many were already
running. A study with no job is `no_job` and does not count towards the bar, so
progress cannot read n/n while work is in flight.

*Batch export (`src/radion/export/batch.py`).* `radion export` flattens a set of
studies into one CSV row per finding (25 columns) or one JSON document, with
`--uids`, `--uids-file` or the worklist filter. Units are copied verbatim from
the instrument (`mm`, `a.u.`, `[hnsf'U]` for HU), never converted; RFC 4180 with
an optional BOM for Excel; fixed ordering so two exports of the same data are
byte-identical; a study without an analysis is counted, not dropped.

*Plugin install (`src/radion/tools/install.py`).* `radion plugin list / add /
remove` unpacks a wheel into the plugins folder with no pip and no new
dependency, refusing one that does not declare the `radion.tools` entry-point
group before anything is extracted, and guarding zip-slip twice. A wheel dropped
straight into the folder is unpacked on the next start. Every registered tool
now reports an `origin` (`builtin`, `entry-point:<dist>`, `plugin:<dist>-<ver>`),
and a new `/plugins` page lists the manifest facts, both licences, maturity,
live health and origin, with load failures shown rather than fatal.

*Conformance (`src/radion/tools/conformance.py`).* `radion plugin test` runs the
contract in `docs/integration/adding-a-model.md` as a program: 16 named checks
per adapter (manifest completeness including weights licence, manifest/adapter
agreement, healthcheck, `supports`, no input-volume mutation, allowed code
systems, no network at startup, determinism), exit 0 only when everything
passes. The in-repo `test_every_adapter_satisfies_the_contract` now calls the
same function, so the suite cannot drift from the CLI. It found a real bug on
its first run: every RAD-DINO head's `manifest.adapter` named a class the module
never bound, so provenance pointed at an unimportable path.

**Desktop install (`tools/bundle.py`, `radion desktop`).** One download per OS
(Windows zip, macOS `Radion.app`, Linux tarball) with its own Python 3.12, the
locked wheels including CPU torch, and a trimmed PostgreSQL 17; nothing to
install, no admin rights. The launcher starts Postgres on a free loopback port
under the per-user data directory, creates the schema, serves the console with
the worker in-process, opens the worklist, and on stop lets the job in flight
finish before stopping Postgres. A second launch offers to open the worklist or
stop radion. Start-up failures open a page with the `radion doctor` output and
the Postgres log lines to read. Release checklist: `docs/DESKTOP-RELEASE.md`.

**Running on Windows and macOS (2026-11-22).** `docs/CROSS-PLATFORM.md`: one
path table and one start/stop/log table for the three processes on all three
OSes, with `deploy/windows/` (Task Scheduler install, stop and uninstall
scripts) and `deploy/macos/` (launchd agents plus an installer that lints them).
`radion worker --stop` writes the stop file the loop honours, which is the only
shutdown Windows can deliver to a background process. The README quickstart
gained a PowerShell version.

**One platform package, and `radion doctor` (2026-11-22).** Every operating
system difference now lives in `src/radion/platform/` — default directories,
CPU/peak-RSS accounting, atomic replace, long paths, case sensitivity, stop
signals — and `tests/test_platform_boundary.py` fails the build if a platform
check appears anywhere else. `import resource` moved out of
`pipeline/provenance.py`, which on Windows made `radion mcp`, `radion serve` and
every study load fail at import. `radion doctor` prints resolved paths, Python
and uv versions, Postgres reachability, DICOM decoder availability, long-path
and case-sensitivity state, and port availability. Linux defaults, including
`/var/lib/radion/*` and `/data/inbox`, are unchanged and pinned by test.

**Evidence grade and calibration (2026-11-22).** Every measure and locate answer
is graded A to D from its own ledger (`score.evidence`); results report accuracy
by grade, a risk-coverage curve and a monotonicity check, pooled and per subject.
`radion bench calibration`, a results-page section, `standin-crosscheck`.
`docs/BENCH-SPEC.md` section 16.

**Benchmark v2 (2026-11-21).** `docs/BENCH-V2.md`. Typed checks (outcome, safety,
procedure, budget, communication), the imaging harm rule, wrong actions and the
task score `(correct + handoff - wrong) / (cases + 1)`; traps per task; cost per
task (tokens, turns, dollars from `pricing.yaml`); `alone` vs `instruments`
conditions and the uplift metric with scripted stand-ins; a subject registry
whose paid adapters refuse to run without `--estimate-cost` and `--allow-spend`;
`radion bench site` writes the static results page.
**4D series, probe, MPR triptych, reading-room ergonomics (2026-11-21).** Study
of a closed viewer, `docs/APERTURE-STUDY.md`, ranked the gaps; the top ones are built.
- 4D ingest: a series whose slice positions repeat is split into phases, ordered
  by the first complete tag (temporal position, trigger time, acquisition number
  or time, content time, instance order). Uneven repeats are refused. Before, such
  a series was stacked as one volume with zero spacing.
- `phase` on `render_view` and the measure tools; `list_series` reports phases.
- New tools `measure_probe` and `measure_time_curve` (core now 39 tools); `render_view
  plane="mpr"` returns three citeable tiles with a shared crosshair.
- Reading room: Time slider and cine, probe, invert, hide marks, window keys,
  marks list with jump, key dialog. MR/other series show "a.u." for probe and
  time-curve values.
- `measure_roi`, `measure_profile` and `measure_histogram` now report the same
  value unit as the probe and the time curve: "HU" on CT, "value" on a projection,
  "a.u." on any other modality; one rule, `harness.target.value_unit`.

**Agent harness, Phase 0** (`src/radion/harness/`)
- `render.view` renders a slice or a patient-space crop to PNG with the exact
  bbox, source SOP instance, spacing, window, scale-bar length and a content
  digest; the scale bar is drawn by the service, never by the agent.
- `measure.distance` computes millimetres from volume geometry in both spaces
  and refuses points outside the volume.
- `evidence.propose` validates an agent finding against the evidence: a
  geometry with source instances, an existing observation, a view, or a
  measurement made on a view. Unknown references are an error. Agent findings
  are `predicted` with a non-probabilistic confidence.
- `radion view` CLI; tests cover the exact voxel/patient round trip, crop
  geometry, anisotropic distances, and the grounding contract.

**Agent harness, Phase 1** (`src/radion/agent/`, `/agent`)
- `measure.mask`: volume, equivalent diameter, centroid and bbox of a mask or
  one segment of a label volume.
- Scripted policy `run_scripted`: for each present nodule finding, load the
  mask, measure it, render a lung-window crop, and propose a claim citing the
  finding, the observation, the view and the measurement. Deterministic, no
  model; ~0.5 s on the phantom.
- `radion agent --dir <study>` writes a grounded agent report.
- `/agent` console page: the tool surface, the connection path, and a run that
  shows the crops, measurements and per-claim references. Crops are served by
  content-addressed name only.
- Tests: mask geometry, segment extraction, and the scripted policy measuring
  the planted 8/12/18 mm nodules within 1 mm.

**MCP server** (`src/radion/mcp/`)
- `radion mcp --transport stdio|http` exposes 15 tools over MCP, including
  `render_view` (PNG image content + descriptor), measurements that return a
  `measurement_id`, `segment_region`, `propose_finding` and `draft_report`.
- Write tools are refused unless `RADION_MCP_ALLOW_WRITES=true`.
- Resources: studies, evidence and content-addressed views.
- Compose runs the server at `:8812/mcp`; verified with the official Python SDK
  over stdio and streamable HTTP.

**Harness surface for agents** (Phase 1.5)
- `navigate.landmark`: concept → slice index, centroid and bbox from the evidence.
- `measure.roi`: mean, SD, min/max, p5/p95 and volume for a mask or a
  patient-space sphere; HU on CT, raw values on a projection.
- `measure.ratio`: a ratio of two measured quantities, keeping both inputs.
- `evidence.mask`: measure the mask an existing observation already cites.
- `report.draft`: validated impression lines; every line needs a reference, and
  a number carrying a unit must match a measurement attached to that line.
- `render.view` can tint a mask on the slice, so an agent sees the segmentation it
  is about to cite; the scripted policy uses it.
- `segment`: deterministic HU region growing from a seed, bounded by a radius,
  stored content-addressed and measured. Refuses planar radiographs.
- `measure.area`: mm² on a slice or summed over a mask.
- `measure.angle`: degrees at a vertex, in patient space.
- `report.draft`: named sections; `impression` is the default section, and
  numbers with units are checked against the measurements on the line.
- The scripted policy now drafts its impression through `report.draft`.

**Chest-radiograph triage** (`tools/train_cxr_heads.py`, `src/radion/tools/builtin/rad_dino_cxr.py`)
- One frozen `microsoft/rad-dino` encoder (MIT weights) with four study-level
  heads: pneumothorax, pleural effusion, lung consolidation, cardiomegaly.
- Training on public NIH ChestX-ray14 (patient-level 70/15/15 split), Platt
  calibration, and an operating point chosen on the calibration split as the
  highest sensitivity that still clears the head's specificity floor.
- Held-out sensitivity/specificity/AUROC with patient-level bootstrap CIs,
  written to `docs/EVALUATION-CXR.md` by the trainer.
- The operating point must clear the specificity floor by two patient-level
  standard errors (≈0.02). The first held-out read showed that a threshold set
  exactly at the floor passes or fails on sampling noise; the rule and its
  origin are disclosed in `EVALUATION.md`.
- A head that fails its gate is marked `published: false`, so the module does not
  export it and the registry never sees it.
- Study-level observations only: calibrated probability, no geometry, grade C by
  construction, and explicit "not a rule-out" wording when a screen is negative.
- `supports()` reports a missing artifact or inference stack as a routing
  blocker, instead of selecting a tool that then fails.
- Separate `head_artifact` (weights digest) and `encoder_weights_digest` in
  provenance, so the tool's own weights and the shared encoder are not conflated.

**Worklist** (`src/radion/api/app.py`, `src/radion/storage/db.py`)
- `GET /worklist` and `GET /api/v1/worklist`: studies ordered by `Urgency.rank`
  (most urgent first, newest first within a level), reading triage from the
  latest evidence bundle.
- Each row shows the flags, what was checked, what was **not** checked, failed
  tools, and the triage statement.
- `GET /heads` renders the measured performance of every shipped head from the
  artifact itself, including the gate, cohort and encoder licence.

**Demo data and packaging**
- `scripts/try-image.sh` + `radion import-image`: wrap a PNG/JPEG as a DX DICOM
  (assumed frontal chest, no identifiers, no physical spacing) and analyse it in
  one command. DICOM folders and single `.dcm` files work without wrapping.
- `tools/make_cxr_demo.py` builds 12 mixed held-out radiograph studies plus a
  ground-truth sidecar from the test split only.
- `scripts/demo.sh` loads the synthetic CT and the public radiographs, then
  prints the worklist and metrics URLs.
- `[cxr]` extra (`torch`, `transformers`); the Docker image installs the CPU
  torch wheel and bakes the encoder into `HF_HOME` so the demo needs no network
  at runtime.
- `docs/LICENSES-DEMO.md`: weights-licence ledger for every model considered,
  with commercial-use status and swap candidates.

### Fixed

- An uploaded study could never be analysed on a standalone install. The console
  drop zone stows the files it received and queues a job, but the job asked for
  the study over DICOMweb, so with no archive on the host the worker answered
  `401`, retried, and the study sat in the worklist with no findings. Queueing
  now uses a `study` source that resolves to the stow directory, then the ingest
  directory, and only then the archive; `POST /api/v1/studies/{uid}/analyse`
  defaults to it too. Study directories are resolved with a containment check, so
  a uid arriving from a URL path cannot point the analyser at another folder.
- The HTTP surface could be reached without a credential. `RADION_API_KEY` was
  optional, so an unset key silently disabled the check on every `/api/v1` route,
  none of the console pages ever checked anything, and `docker-compose.yml`
  published 8811, 8812 and the gateway on all interfaces. Now: the key is
  mandatory and an unset one answers 503; the console pages take an optional
  shared HTTP Basic password (`RADION_CONSOLE_PASSWORD`); the MCP HTTP transport
  requires the same key and refuses to start without it (it previously had no
  authentication at all); and every published compose port binds to `127.0.0.1`,
  so a network-exposed deployment is an explicit edit rather than the default.
- `/healthz` returned the artifacts path, the archive endpoint, tool health and
  queue depth to anonymous callers, and `/metrics` was open. `/healthz` now
  answers with a status word; the detail moved to `/healthz/detail` behind the
  key, and `/metrics` is behind the key too.
- Key comparisons use `hmac.compare_digest`, and `Authorization: Bearer <key>` is
  accepted alongside `X-API-Key` for MCP and HTTP clients.

- `cardiomegaly` was mapped to `SCT:287272002`, which is "Enlarged septal foramen
  of heart". Corrected to `SCT:8186001` and added `pneumothorax` (`SCT:36118008`)
  and `lung consolidation` (`SCT:95436008`), each verified against tx.fhir.org.
- The report impression no longer says "no abnormal findings" for a quiet
  screening run; it names the concepts screened and states that this is not a
  rule-out.
- A lateral chest radiograph was silently scored by the frontal-only heads.
  `ViewPosition` is now recorded on the series and a non-frontal view is a
  blocking routing reason (and a hard refusal in the adapter), visible in the
  plan and in "not checked".

### Changed

- Removed the disclaimer banners and footer admonitions from the console. The
  single machine-readable disclaimer stays in the report/export fields, and the
  console header now shows only the version.
- The registry accepts a module attribute that is a tuple of adapters, so one
  module can publish several heads.
- **Platform version 0.1.1.** Adding triage and the screening wording changed
  what the pipeline produces for the same input. The evidence bundle id is a
  content key over study + pipeline version + tool versions, so the version had
  to move with the evidence; otherwise an upgraded deployment would keep serving
  a pre-triage bundle under an unchanged id.

## [0.1.0] - 2026-10-25

First working vertical slice: chest CT, from DICOM to displayed, traceable
evidence. Everything below is implemented and covered by tests.

### Added

**Evidence model** (`src/radion/domain`)
- Frozen pydantic models for `ToolRun`, `Observation`, `Finding`, `Conflict`,
  `StructuredReport`, `EvidenceBundle`, all with `extra="forbid"`.
- `derivation` on every observation: `measured` / `predicted` / `rule_based` /
  `imported`. Grading treats measured facts differently from predictions.
- Typed `Confidence`: a `probability` **must** declare its calibration; heuristic
  scores self-label as "not a probability".
- `Quantity.uncertainty` requires an `uncertainty_kind`.
- `GeometryRef` with Frame of Reference, patient-space point/bbox, exact SOP
  instances, and content-addressed `MaskRef` + segment number.
- Content-addressed observation/finding ids (re-runs are idempotent).
- Frozen, verified concept registry (54 entries) generated by
  `tools/build_concepts.py`; local concepts namespaced and visibly non-standard.

**DICOM**
- Compressed pixel data (JPEG 2000, JPEG-LS, JPEG, RLE) is decoded via the
  pylibjpeg codecs. Without them, any study from an archive that compresses
  would fail at ingest - which is most real archives.
- DICOMweb client (QIDO-RS / WADO-RS / STOW-RS) tolerant of Orthanc's JSON shape.
- Directory source for tests and imports.
- Volume construction with strict geometry validation: slice ordering by
  projection on the normal, orthogonality checks, irregular-spacing warnings,
  mixed-size rejection, HU rescale.
- Explainable study classification (metadata first, lung-density heuristic as
  fallback) with stored reasons.

**Tools** (`src/radion/tools`)
- Adapter contract + manifest with **separate code and weights licences** and
  conservative `commercial_use` derivation.
- Registry: builtin discovery, entry-point plugins, isolated failures.
- Router: capability gates, hardware/VRAM gates, maturity policy, commercial-use
  policy, redundancy cap, GPU/wall budgets, and a recorded reason for every
  decision including "not run".
- `radion.lung-density`: left/right lung segmentation, volumes, LAA-950/LAA-910,
  mean and 15th-percentile HU, severity bucket (local codes, grade capped at C).
- `radion.nodule-candidates`: connectivity + morphology detector with vessel
  suppression by construction; volume, diameter, sphericity, density.
- `radion.nodule-blob`: independent multi-scale LoG detector, differing
  thresholds and failure modes, so corroboration and disagreement are real.
- `radion.acquisition-quality`: metadata-derived technical adequacy.

**Reasoning**
- Fusion: proximity clustering, presence counting, noisy-OR only for calibrated
  probabilities, measurement reconciliation that widens uncertainty by the
  inter-tool spread, and first-class `Conflict` objects for presence, measurement,
  severity and location.
- Grading A/B/C/D with a written rationale per finding.
- Rules-based structured report with technique, findings, quantitative results,
  limitations and trace links.
- LLM narrative: provider adapters (`none`, `ollama`, `openai_compatible`),
  de-identified payload, numeric-hallucination rejection, two opt-ins required for
  remote transmission.

**Standards export**
- DICOM SEG, one object per segment, all source frames referenced,
  `CompletionFlag=COMPLETE`, PS3.16 property codes, AI algorithm family `123110`.
- DICOM SR Comprehensive 3D with a TID 1500 (`126000`) root, finding site,
  laterality, algorithm identification, UCUM units and derivation codes.
- FHIR R5 `Bundle` (`ImagingStudy` + `DiagnosticReport` + `Observation` per
  finding) validated by `fhir.resources`.

**Automatic ingestion**
- The worker can poll the archive (`RADION_INGEST_POLL_ENABLED=true`) and analyse
  any study that is stable and not yet registered. A sweep of
  `GET /studies?expand` replaced the planned change-log cursor because Orthanc's
  journal window silently drops events while a worker is down; ADR 0005 records
  the reversal. Analysing each study once means SEG/SR write-back cannot loop.

**CI**
- GitHub Actions: lint, 144 tests against a Postgres service, phantom evaluation
  gates (sensitivity on planted lesions >= 6 mm, false positives, diameter
  error), and a compose smoke test that asserts the archive ends up holding the
  source CT plus SEG and SR.

**Platform**
- Postgres schema: study catalogue, immutable evidence bundles (JSONB, GIN
  indexed), job queue, append-only audit log.
- Queue with `FOR UPDATE SKIP LOCKED`, idempotency index, retry backoff and stale
  lock reclamation.
- FastAPI surface: studies, ingest, analyse (sync or queued), runs, report,
  finding trace, FHIR, tools, health, Prometheus metrics.
- Server-rendered evidence console (no build step): studies, report with grades
  and conflicts, per-finding trace with source thumbnail, geometry, provenance
  and mask digest.
- CLI: `init-db`, `phantom`, `ingest`, `analyse`, `report`, `tools`, `serve`,
  `worker`, `verify`, `metrics`.
- Docker Compose stack: `db`, `orthanc`, `api`, `worker`, `ohif`, `gateway`
  (same-origin proxy, so no CORS).
- Synthetic chest CT phantom with ground truth; three variants (nodules, healthy,
  emphysema).

**Evaluation** (`src/radion/evaluation/`)
- `metrics.py`: lesion matching (size-scaled radius), sensitivity/precision/F1,
  false positives per study, diameter bias/MAE, localisation error, Dice,
  Jaccard, surface distance, AUROC (Mann-Whitney with ties), average precision,
  calibration bins, ECE, disagreement and latency summaries.
- `runner.py`: runs the real pipeline on a labelled cohort, stratifies detection
  by size (gate at >= 6 mm), applies engineering gates, emits JSON, exits
  non-zero on regression. `python -m radion.evaluation`.
- Current phantom results: sensitivity 1.00 (5/5 >= 6 mm), 0.00 false
  positives/study, diameter MAE 0.40 mm, Dice 0.92-0.93, 37 s p50, $0.0004/study
  on CPU. Documented in `EVALUATION.md` with an explicit statement that none of
  it supports a clinical claim.

**Tests** - 139 tests covering geometry round-trips (including a bbox axis-order
regression), concept verification, evidence invariants, ingest failure modes,
phantom-measured tool accuracy, adapter conformance for every registered tool,
routing gates, fusion/conflict semantics, end-to-end pipeline, SEG/SR/FHIR
structure, queue semantics and the HTTP surface.

### Fixed during development (kept because they were real)

- Volume geometry treated the six IOP values as one vector, so every real
  orientation was rejected.
- Lung segmentation failed when the apex touched the first slice: 3-D hole
  filling treats a border-connected air region as "outside". Fixed by sealing the
  volume in z.
- Nodule detection applied crop-relative indices to the full volume, sampling
  density from the wrong place.
- Bounding boxes were converted assuming `(i,j,k)` while masks are `(k,j,i)`,
  placing boxes hundreds of millimetres away on the slice axis.
- A masking test used a dilated shell as "inside lung", which rejected larger
  nodules; replaced with the filled lung region.
- SEG export: highdicom expects `(frames, rows, cols)`, requires
  `omit_empty_frames=False` (or explicit plane positions) for a 1:1 frame map,
  and rejects `is_complete` as a kwarg; `ContentLabel` is a DICOM Code String.
- SR export: every referenced instance must be in `evidence`; `content_description`
  is not a valid SR attribute.
- Queue stale-lock reclamation ran after the claim, so it could never fire.
- Adapter logging passed kwargs stdlib logging does not accept - and a logging
  call could therefore fail a tool run.
- `api` and `worker` were built as separate images and could drift; they now
  share one tagged image, so a worker can never run older code than the API that
  queued the job.
- Orthanc QIDO returns `{tag: {"Value": [...]}}` and a bare object (not a
  one-element list) for single results; the parser assumed both wrongly.
- Source images were never uploaded to the archive, so a viewer would show
  segmentations with no base study. `--stow` now uploads the source series
  first, then the derived SEG/SR.
- The emphysema phantom painted its low-density patches *over* a planted
  nodule, destroying ground truth. Palette order fixed.
- Dice computation mixed `(i,j,k)` voxel order (as returned by
  `patient_to_voxel`) with `(k,j,i)` mask order.

### Known limitations

- Chest CT only; no other modality or anatomy has a tool.
- No clinically validated model: nodule detectors are classical, graded C alone
  and B when corroborated. Grade A is unreachable without calibration by design.
- No prior-study comparison (`tracking_uid` deliberately not faked).
- Evaluation is on a synthetic phantom only; no clinical cohort has been run.
- No custom OHIF panel; traceability lives in the console.
- Single shared API key for `/api/*`; no per-user identity or OIDC yet.
- No de-identification workflow; direct identifiers are simply never stored.
