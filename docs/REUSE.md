# What we reuse instead of building

Status: current. Owner: reuse versus build policy and candidate table. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when a dependency is adopted or rejected; index entry in `docs/README.md` (integration docs: `../README.md`).

Rule: before a work package builds a piece, it checks this table. If a row
covers it, the package takes the row's verb, not a fresh design. A new row is
added whenever a package finds something worth reusing (or rejecting).

The verbs:

- **copy**: vendor or depend on the code as is (permissive licence, Python, fits).
- **wrap**: run it behind our adapter boundary (ADR 0009), in-process or as a
  sidecar process, never imported into the core.
- **adapt**: take the design and the interaction pattern; write our own code
  (different language, or we only need a slice).
- **reject**: looked at, decided against; the ADR or reason is linked so nobody
  re-investigates.

Licences are as stated by each project. Re-check the licence file at the pinned
version before any **copy** or **wrap** lands, and put weights licences in
`docs/LICENSES-DEMO.md`: a code licence says nothing about the weights.

## Agent workspace: from coding agents

Coding agents solved session, permission and protocol handling for an LLM that
drives tools. A radiology agent driving instruments has the same shape.

| Source | Licence | What we take | Verb | Lands in |
| --- | --- | --- | --- | --- |
| opencode (`sst/opencode`) | MIT | Agents as Markdown files with frontmatter (model, tools, permissions, prompt) | adapt | read protocols in `protocols/*.md` (track 3.2) |
| opencode | MIT | Per-tool permissions `allow` / `ask` / `deny`, asked in the UI at the moment of use | adapt | `agent/policy.py` + reading-room prompt (3.3) |
| opencode | MIT | `opencode run`: the same agent headless, for scripts and batches | adapt | `radion run --protocol … --studies …` (3.5) |
| opencode | MIT | Sessions: list, resume, share, undo | adapt | runs sidebar over the existing run store and replay (3.4) |
| opencode | MIT | Provider/model picker over many providers, keys kept per user | adapt | providers file in the data root, picker in the reading room (3.1) |
| opencode | MIT | Plugins with hooks before and after a tool call | adapt | audit and policy hooks in the runner; tools stay adapters (2.x) |
| opencode | MIT | Context compaction when a long session nears the limit | adapt | runner budget: summarise old steps, keep references (3.5) |
| opencode | MIT | Client/server split, any UI talks to one local server | already ours | FastAPI app + console; keep it |
| Agent Skills format (`SKILL.md`) | open spec | Protocol packaging: name, description, method | copy | `skills/radiology-read/` already uses it; protocols use the same format |
| Claude Code / opencode subagents | (pattern) | A parent agent fans work out to scoped child agents and merges | adapt | per-region reads merged into one report (3.6, later) |
| MCP Python SDK | MIT | Tool transport for external agents | copy | already the harness (`radion.mcp`) |

What we do **not** take from coding agents: shell access, file editing, or any
tool that is not a deterministic instrument (non-negotiable 1).

## Instruments: plugins behind the adapter boundary

Each row becomes a plugin package with its own manifest and a task family on the
scoreboard (non-negotiable 4). "Sidecar" means a separate process reached over
HTTP (roadmap Phase 3.2), so torch, CUDA or a copyleft licence never enters the
core or the desktop bundle.

| Source | Licence (code / weights) | What it gives | Verb | How |
| --- | --- | --- | --- | --- |
| pyradiomics | BSD-3 / none | Shape, first-order and texture features over a mask | wrap, in-process | `quantify` plugin; light, CPU |
| TotalSegmentator | Apache-2.0 / some tasks need a licence, several non-commercial | 100+ structures on CT and MR | wrap, sidecar | already the `models` extra; manifest marks per-task weights licence |
| nnU-Net v2 | Apache-2.0 / per model | The runtime most public segmentation models ship in | wrap, sidecar | one generic "nnU-Net model folder" adapter, many models |
| MONAI bundles (Model Zoo) | Apache-2.0 / per bundle | Packaged models with a declared inference config | wrap, sidecar | one generic "MONAI bundle" adapter reading the bundle's metadata into a manifest |
| SAM 2 / MedSAM2 | Apache-2.0 / Apache-2.0 (verify) | Point or box prompt to mask, 2-D and 3-D | wrap, sidecar | backs the existing Seed Seg instrument with a learned option |
| MONAI Label | Apache-2.0 | Interactive segmentation loop, active learning | adapt | the click-refine-accept loop; not the server |
| VISTA3D | Apache-2.0 / NVIDIA licence (verify) | Promptable whole-body CT segmentation | wrap only if weights licence allows | check first; likely research-only |
| highdicom, pydicom, pylibjpeg | MIT / BSD | DICOM SEG/SR, decoding | already ours | keep |
| dcmqi | BSD-3 | SEG/SR conversion to and from research formats | copy, if needed | only when a plugin needs it |
| dcm2niix | BSD-style | DICOM to NIfTI for models that expect NIfTI | wrap, CLI | sidecar images only |

## Getting exams in, in bulk

| Source | Licence | What it gives | Verb | Note |
| --- | --- | --- | --- | --- |
| pynetdicom | MIT | A DICOM C-STORE receiver: a PACS or modality pushes straight to radion | copy | new dependency: needs approval (track 1.4) |
| dicomweb-client | MIT | DICOMweb client | copy, if needed | `httpx` covers it today |
| Orthanc | GPL-3.0 core | PACS and DICOMweb server | already ours, separate process | ADR 0003; never imported |
| pydicom `deid` | MIT | Rule-based DICOM de-identification | wrap | input to decision 3; radion still does not *claim* de-identification (ROADMAP "not building") |
| mercure | MIT | DICOM routing rules | reject runtime, adapt rules | ADR 0005 |
| MONAI Deploy runtime | Apache-2.0 | DAG operators, MAP packages | reject runtime | ADR 0008; job-as-folder idea already reused |
| Kaapana | Apache-2.0 | Platform: PACS + Airflow workflows + Kubernetes | reject runtime, adapt | workflow-over-a-cohort idea only; Kubernetes is out (ROADMAP Phase 5) |
| XNAT | BSD-2 (verify) | Project / subject / session organisation | adapt | "batch" and "cohort" vocabulary for track 1 |

## Viewing

| Source | Licence | Verb | Note |
| --- | --- | --- | --- |
| OHIF v3 | MIT | already ours, separate app | ADR 0004, 0006 |
| Cornerstone3D | MIT | adapt / copy for viewport tools | only if the Live Viewport needs a tool it lacks |

## Scoreboard

| Source | Licence | What we take | Verb |
| --- | --- | --- | --- |
| Inspect AI (UK AISI) | MIT (verify) | Eval log format, scorer interface, log viewer | adapt; consider exporting our traces in its log format so builders can use its viewer |
| HELM, LiveBench | Apache-2.0 / (verify) | Published, versioned leaderboards with frozen task sets | adapt, for how the scorecard is published |
