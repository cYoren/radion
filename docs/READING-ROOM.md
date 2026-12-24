# The reading room: the interface for radiologists

Status: current. Owner: reading room interface specification. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the shipped interface diverges from this spec; index entry in `docs/README.md` (integration docs: `../README.md`).

Phase B7 of `docs/AGENT-HARNESS-BRIEF.md`, specified. The reading room is where
a radiologist, with no terminal, opens an exam, runs an agent on it, checks what
the agent did, uses the same instruments by hand, and leaves with a report.

It is a view on the **run ledger**. Whatever produced a run (the scripted
policy, the built-in runner, or an outside harness connected over MCP), it
appears here the same way.

## Screens

| Screen | What the radiologist does there |
|---|---|
| **Worklist** (exists) | sees studies by recent analysis or import and can add a DICOM folder or zip |
| **Study** | reads the exam next to the agent: viewer on the left, agent panel on the right |
| **Run replay** | steps through a finished run: each view, mark, measurement and sentence, in order; shareable link |
| **Settings** | connects a model provider (local Ollama or remote OpenAI-compatible), saves a write-only API key locally and manages the remote-transmission opt-in |
| **Advanced and research tools** (collapsed under Settings) | Agent runs supervision, Agent harness, Research/Scorecard benchmark, MCP Connect and Plugins — hidden from the primary Worklist + Settings navigation so routine reading stays radiologist-first |

## The study screen

**Viewer.** OHIF stays the viewer (ADR 0004). The agent's masks and
measurements reach it as standard DICOM objects through `export_annotations`,
so they sit on the images like any other annotation.

**Agent panel.** Three parts:

1. **Ask.** A text box: "measure the ascending aorta", "compare with the
   previous exam", "full read". It goes to the built-in runner. With an outside
   harness the radiologist talks to the agent there and watches here.
2. **Steps, live.** Each tool call as it happens: the rendered view with its
   marks, the measurement with its unit, the mask outline. Every image shown is
   the exact image the agent received.
3. **Findings.** One card per finding: the sentence, the evidence behind it,
   and three actions: **accept**, **correct**, **reject**.

**Instruments by hand.** The same tools the agent has, as a palette: click two
points for a distance, four for a bidimensional measurement, one for a
point segmentation, pick a calculator. Each click calls the same harness
function and creates the same kind of measurement id. A radiologist can
therefore redo any agent measurement in seconds and the two are directly
comparable.

**Time and cine.** A 4D series gets a Time slider under the slice slider (`,` and `.`
step through time) and a phase line in the overlay (`t4/12 (+225 s)`). Cine
plays time or slices at 2-20 fps with Space. One window holds across phases.
Other keys: `V` probe, `I` invert, `H` hide marks, `0`-`6` window presets (CT
only, refused with the reason elsewhere), `?` lists them. The **Marks** list under
the image shows every hand measurement, with hide, delete and click-to-jump to
its slice and phase. SR/SEG export cites the first time point's instances, so a
measurement made at a later time point is refused there (it stays in the room).

**Report.** Built from the accepted findings with the template for the exam
type. Every sentence links to its view and measurement. Editable. Always
labelled preliminary and review-required. DICOM SR export is available for
supported measurements. Templates are available in English and Portuguese.

## Three ways to run an agent

| Way | For | Needs |
|---|---|---|
| Scripted policy | a baseline with no model at all | nothing |
| Built-in runner | a radiologist who has no harness: pick a model, press run | a provider key set by the site; ADR 0014 opt-in for restricted studies |
| Outside harness over MCP | teams with their own agent | the Connect screen settings |

The built-in runner is a plain tool-call loop over the same MCP tools, with a
hard budget on calls, tokens and time, and a fallback to the scripted policy
that is recorded when it happens. It is not an agent framework.

## The correction loop

Every accept, correct and reject is stored against the run, without patient
identifiers. Reviewed cases become a **private task pack** for that site:
the radiologist's corrected measurement is the reference answer.

That gives a hospital something no public benchmark can: the score of each
agent on its own cases, improving as its radiologists work. For agent builders
it is the most valuable data there is, so who may see or export a site's pack
is the site's decision and off by default.

## Design requirements

- **Dark by default.** Reading rooms are dim; a bright page is a defect here.
- **The image is the page.** Chrome stays thin; panels collapse.
- **Keyboard first** for the review actions: next finding, accept, correct,
  reject, jump to evidence.
- **Fast.** Rendered views are cached by digest; a step appears as it lands.
- **Honest states.** "Agent running", "agent hit its budget and fell back",
  "this tool refused, and why", "nothing was checked for X". Never an empty
  panel, never the word "normal".
- **Same visual system as the existing console.** Extend it, do not restyle it.
- Server-rendered pages with live updates pushed from the server, as the
  console is built today. A front-end framework only if a screen cannot be
  done without one.
- Screenshots at phone, tablet and desktop widths before calling a screen done.
  The study screen is desktop-first; worklist, replay and scorecard must work
  on a tablet.

## Implementation spec

### Pages (extend the existing console)

| Route | Page |
|---|---|
| `/worklist` | exists; add the upload drop zone and a data-class badge per study |
| `/studies/{uid}` | study screen: viewer, agent panel, instrument palette, report |
| `/runs/{run_id}/replay` | run replay, read-only, shareable |
| `/scorecard` | `docs/BENCH-SPEC.md` section 9 |
| `/connect` | harness settings from `docs/integration/agents.md`, runner settings |

The existing `/agent` page is folded into `/studies/{uid}` and removed.

### API (under `/api/v1`, same API key as today)

```
POST /studies/upload                  zip or files → archive → ingest; returns study uid
POST /studies/import-nifti            volume + stated modality → study uid
POST /studies/{uid}/runs              start a run: {agent: "scripted" | "runner", request, model?}
GET  /runs/{run_id}/events            server-sent events: one per ledger call, then findings, then done
GET  /runs/{run_id}                   the run, its calls, findings and report
POST /studies/{uid}/tools/{tool}      the instrument palette: same HarnessTools methods as MCP
POST /findings/{id}/review            {action: accept | correct | reject, measurement_id?, note?}
GET  /studies/{uid}/report            draft built from accepted findings and the template
POST /studies/{uid}/report            save edits and export supported measurements as DICOM SR
```

- Runs from an outside harness use the same ledger (`docs/BENCH-SPEC.md`
  section 3, with `task_id` empty), so they appear in `events` without extra
  code.
- The palette endpoint must call the same functions as the MCP tools. A second
  implementation of any measurement is a defect.

### Upload and import

- **Upload**: a zip or a folder of DICOM, stored to the archive, then the
  normal ingest. Size limit configurable. Uploaded studies are `restricted`
  (ADR 0014) unless they belong to a task pack.
- **NIfTI import**: accepted only with a valid affine and stated units in the
  header; otherwise refused with the reason. The caller states the modality.
  The study is marked as not from DICOM: every instrument works, and
  `export_annotations` refuses.

### Built-in runner

- A tool-call loop over the same tools, in `src/radion/agent/runner.py`,
  against an OpenAI-compatible chat endpoint that accepts images and tools.
  Settings reuse the existing `RADION_LLM_*` names (provider, model, base URL,
  key).
- Budget per run: calls, images, input tokens, seconds; defaults in settings,
  shown on the Connect screen.
- System prompt = the reading skill plus the grounding contract plus the tool
  list for the enabled toolsets.
- On failure, timeout or budget: stop, keep what was measured, fall back to
  the scripted policy for the rest, and record that in the run.
- Restricted studies run only with the ADR 0014 opt-in. The local 4 GB model
  is not offered as a choice.

### Providers, protocols and permissions (2026-11-23)

Three files in the data root make an agent run something a radiologist can
configure without touching code. All three are optional: an install that never
writes one behaves exactly as it did before.

| File | Shape | Effect |
|---|---|---|
| `providers.yaml` | providers with `id`, `label`, `kind` (`local`/`remote`), `base_url`, `models`, `api_key_env` | the reading room's model picker; the run records `runner:<provider>/<model>` in the trace |
| `protocols/*.md` | Agent Skills frontmatter (`name`, `description`) plus a method body | the list of read methods; a site file overrides a packaged one of the same name |
| `permissions.yaml` | toolset -> `allow` / `ask` / `deny` | valid rules decide what the agent may call. Unlisted toolsets in a valid file use `allow`. A malformed file or missing explicitly configured file blocks calls until corrected. |

`RADION_PROVIDERS_FILE`, `RADION_PROTOCOLS_DIR`, `RADION_PERMISSIONS_FILE` and
`RADION_PERMISSION_TIMEOUT_S` override the locations and the wait.

Decisions worth knowing:

- **Keys never live in `providers.yaml`.** The Settings screen writes a provider
  entry there and stores an API key entered in the app separately in
  `provider-keys.yaml` in the same data root with owner-only (0600) permissions;
  the catalogue endpoint returns only a boolean `key_configured`, never the key.
  For server deployments a provider can still name an environment variable
  (`api_key_env`, with the `FOO_FILE` convention), and an explicit environment
  variable takes precedence over the local store. An entry carrying anything
  key-shaped in `providers.yaml` is refused, as is a provider declared `local`
  that points at a public host — a mislabelled local provider is how pixels leave
  a machine by accident.
- **The ADR 0012 / 0014 gates judge the chosen endpoint**, not `Settings`: a
  remote provider still needs remote transmission allowed and a non-public study
  still needs the restricted-study opt-in, with burned-in text blocking last.
  The Settings screen can persist the explicit remote-transmission opt-in in
  `preferences.yaml` (same data root, 0600); `RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION`
  and `RADION_MCP_ALLOW_RESTRICTED` still win when set in the environment.
  Packages cannot grant what those refuse.
- **A permission can only tighten.** `deny` records a refusal instead of running
  the tool; the tool's own gates (`WritesDisabled`, writes flag, ADR 0014) run
  afterwards regardless.
- **`ask` needs a reader.** The run pauses, a `permission_pending` step appears in
  the room, and the answer comes from the console endpoint. With nobody on the
  page the call is refused after `RADION_PERMISSION_TIMEOUT_S` (default 300 s)
  with "no answer from the reader" — correct, but a five-minute stall, so do not
  set `ask` on a tool you run unattended.
- **The approval broker is per process.** The console runs single-process today.
  A multi-worker deployment would ask in one worker and answer in another, so the
  broker has to move into the store before the console is scaled out.

### Reviews

| `reviews` | |
|---|---|
| `finding_id`, `run_id` | what was reviewed |
| `action` | accept, correct, reject |
| `measurement_id` | the reviewer's own measurement when correcting |
| `reviewer` | account id; required |
| `at`, `note` | |

Reviews never store patient identifiers. They feed the site pack
(`docs/BENCH-SPEC.md` section 10).

### Identity

Review actions need a named reviewer, so the shared console password is not
enough for this screen. Minimum for B7: local named accounts with a role
(`reader`, `reviewer`, `admin`), recorded in the audit log. OIDC replaces local
accounts when a hospital deploys (roadmap, operations).

### De-identified studies

radion does not de-identify. A site that de-identifies elsewhere can load the
result and an admin marks the study `deidentified`, with their account and the
date recorded. The mark is an attestation, not a gate: what lets a restricted
study reach a remote agent is still the operator opt-in, and burned-in text
still blocks it (ADR 0014).

### Templates and language

`src/radion/templates/<exam_type>.<lang>.yaml`: sections, the checks each
section requires, and the standing wording for "not checked". English and
Portuguese first. The interface language follows the browser; the report
language is chosen per report.

### Replay

The replay page reads the ledger: one step per call, with the image the agent
received, the arguments, the result and the time. Findings and sentences link
to their steps. A replay link shows no patient attributes and is available only
for studies whose data class allows it.

## Build order inside B7

1. Study screen with scripted runs and live steps.
2. Instrument palette and review actions.
3. Report from accepted findings, templates in two languages.
4. Built-in runner and the Connect screen.
5. Upload, then NIfTI import.
6. Replay and scorecard pages.
7. Named accounts and site packs from reviews.

## Exit test

A radiologist who has never seen radion opens a public study, runs an agent,
watches the steps, corrects one measurement by hand, accepts the rest, and
exports a report in which every sentence opens its evidence, without touching
a terminal and without help.
