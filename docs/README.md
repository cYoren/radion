# Radion — active documentation

Status: current index. Owner: docs entry point and overlap owners. Itemized
2026-12-23, root-cause pass batch 2 the same day. Supersedes: directory-only
ADR and integration links. Expiry: update in the same PR as any doc change;
write rules live in `../AGENTS.md` (Docs write rules).
Last verified: 2026-12-23 for the files marked verified below — meaning read
at the staged head that day, not re-run against code/live systems. Every
other file is marked unverified with its evidence date; "unverified" means
indexed/classified on that date, not checked line by line.

Read [AGENTS](../AGENTS.md) first. [ROADMAP](../ROADMAP.md) is the only execution tracker; other documents are contracts, decisions, evidence or operational guides. Do not recursively load the documentation tree.

## Read on demand
| Task | Active reference |
|---|---|
| Setup and demo | [README](../README.md) |
| AI assistant summary and citation | [llms.txt](../llms.txt), [CITATION.cff](../CITATION.cff) |
| Architecture and product constraints | [ARCHITECTURE](../ARCHITECTURE.md), [harness principles](AGENT-HARNESS-BRIEF.md), [ADRs](adr/) |
| Unresolved engineering decisions | [HARNESS-PLAN](HARNESS-PLAN.md) |
| Tool and integration contracts | [TOOL-CATALOGUE](TOOL-CATALOGUE.md), [TOOL-CONTRACTS](TOOL-CONTRACTS.md), [integration](integration/) |
| Benchmark protocol | [BENCH-SPEC](BENCH-SPEC.md) |
| UI and session verification | [READING-ROOM](READING-ROOM.md), [IMPLEMENTATION-CHECKLIST](IMPLEMENTATION-CHECKLIST.md) |
| Platform/install/release | [CROSS-PLATFORM](CROSS-PLATFORM.md), [DESKTOP-INSTALL](DESKTOP-INSTALL.md), [DESKTOP-RELEASE](DESKTOP-RELEASE.md) |
| Dependencies and licences | [REUSE](REUSE.md), [LICENSE_MATRIX](../LICENSE_MATRIX.md), [LICENSES-DEMO](LICENSES-DEMO.md) |
| Evidence, not tasks | [CLAIMS](CLAIMS.md), [EVALUATION](../EVALUATION.md), [EVALUATION-AGENT](EVALUATION-AGENT.md) (generated), [B3-PREFLIGHT](B3-PREFLIGHT.md) |

**Excluded:** changelog and Git history are not active instructions. Do not consult unless specifically investigating history or source provenance. Preserve safety, licences, evidence and provenance; do not maintain redundant plans.

## How to read the tables below

- **Owner** = the topic this document owns. Where documents overlap, the
  wins-on-conflict owner is named in "Overlap clusters"; if it says
  *unassigned*, no document in the cluster wins by default — flag the
  conflict instead of picking one silently.
- **Last verified** = 2026-12-23 only where the file was actually read that
  day. Otherwise *unverified* plus the evidence date from the 2026-12-23
  classification (indexed, no contrary evidence in sampled heads).
- Precedence: code/live system > ROADMAP (execution) > accepted ADR /
  contract > evidence snapshot. A snapshot is history once acted on, however
  recent it looks.

## Open decision: ADR 0015 vs shipping claims (unresolved, 2026-12-23)

[ADR 0015](adr/0015-solid-electron-client.md) (SolidJS client and Electron
desktop shell) is **Status: proposed**, dated 2026-11-27, adoption gated on
browser-slice and packaged-desktop trial criteria. At the same time
`AGENTS.md` calls the Electron desktop app "the shipping product" and
`README.md` / [IMPLEMENTATION-CHECKLIST](IMPLEMENTATION-CHECKLIST.md)
describe Solid/Electron as built and exercised. Both cannot be read at face
value: either the criteria passed and the ADR was never flipped, or the
shipping language ran ahead of the decision.

This index records the contradiction only; it changes neither ADR 0015's
status nor the shipping claims. Resolution options for the project lead:

1. **Accept ADR 0015 with evidence** — record which trial criteria passed
   (and where the evidence lives), flip the status to Accepted, keep the
   shipping language.
2. **Soften the shipping claims** — keep ADR 0015 proposed, and downgrade
   "shipping product" language in `AGENTS.md`/`README.md` to match the
   unmet criteria until they pass.

Until one is chosen, do not cite ADR 0015 as accepted, and do not treat the
shipping language as proof its criteria passed.

## Counts: single source (adopted 2026-12-23)

Benchmark task counts are restated in `README.md` and cited in
[CLAIMS](CLAIMS.md); CLAIMS itself warns to verify dated counts against the
generated report. Single source: the generated
[EVALUATION-AGENT](EVALUATION-AGENT.md) report (`radion bench report` owns
the numbers; CLAIMS cites them; README restatements point to both). Pointer
banners are in README and CLAIMS; no count value was changed by them. If the values ever disagree, flag it — do not pick one silently.

## Overlap clusters — wins-on-conflict owner

| Cluster | Wins on conflict |
|---|---|
| [TOOL-CATALOGUE](TOOL-CATALOGUE.md) / [TOOL-CONTRACTS](TOOL-CONTRACTS.md) / [integration/agents](integration/agents.md) | TOOL-CATALOGUE owns which tools exist or are planned; TOOL-CONTRACTS owns binding behaviour of unbuilt tools; code owns existing signatures; integration/agents owns harness connection, and `toolsets/*.txt` are generated from `radion.mcp.toolsets` |
| [DESKTOP-INSTALL](DESKTOP-INSTALL.md) / [DESKTOP-RELEASE](DESKTOP-RELEASE.md) / [CROSS-PLATFORM](CROSS-PLATFORM.md) | DESKTOP-RELEASE owns the release and signing gate state; DESKTOP-INSTALL owns install build evidence; CROSS-PLATFORM owns platform paths and start/stop |
| [LICENSES-DEMO](LICENSES-DEMO.md) / [REUSE](REUSE.md) / [LICENSE_MATRIX](../LICENSE_MATRIX.md) | LICENSE_MATRIX owns the full licence ledger; LICENSES-DEMO owns demo and benchmark evidence only; REUSE owns reuse versus build policy |
| [AGENT-HARNESS-BRIEF](AGENT-HARNESS-BRIEF.md) / [HARNESS-PLAN](HARNESS-PLAN.md) / [IMPLEMENTATION-CHECKLIST](IMPLEMENTATION-CHECKLIST.md) / [ROADMAP](../ROADMAP.md) | ROADMAP owns execution sequencing; AGENT-HARNESS-BRIEF owns principles; HARNESS-PLAN owns unresolved decisions; IMPLEMENTATION-CHECKLIST owns gate state |
| Signing gate: [DESKTOP-RELEASE](DESKTOP-RELEASE.md) / [HARNESS-PLAN](HARNESS-PLAN.md) / [IMPLEMENTATION-CHECKLIST](IMPLEMENTATION-CHECKLIST.md) | DESKTOP-RELEASE owns signing and release gate state; the other two point at it and must not restate the state as their own |
| Benchmark counts: `README.md` / [CLAIMS](CLAIMS.md) / [EVALUATION-AGENT](EVALUATION-AGENT.md) | Generated EVALUATION-AGENT report (single source, above) |

## Top-level docs (16)

| Doc | Owner (topic) | Class | Last verified |
|---|---|---|---|
| [README.md](README.md) (this index) | Docs index | current | 2026-12-23 |
| [AGENT-HARNESS-BRIEF.md](AGENT-HARNESS-BRIEF.md) | Harness principles | current | 2026-12-23 (head read, batch 2) |
| [B3-PREFLIGHT.md](B3-PREFLIGHT.md) | B3 preflight evidence | snapshot / historical, evidence, not current results | 2026-12-23 (banner added; body is the 2026-11-27 run) |
| [BENCH-SPEC.md](BENCH-SPEC.md) | Benchmark protocol | current | 2026-12-23 (head read, batch 2) |
| [CLAIMS.md](CLAIMS.md) | What is shown / simulated / planned (cites counts, does not own them) | current | 2026-12-23 |
| [CROSS-PLATFORM.md](CROSS-PLATFORM.md) | Platform paths/start-stop | current | 2026-12-23 (head read, batch 2) |
| [DESKTOP-INSTALL.md](DESKTOP-INSTALL.md) | Desktop install | current | 2026-12-23 (head read, batch 2) |
| [DESKTOP-RELEASE.md](DESKTOP-RELEASE.md) | Desktop release | current | 2026-12-23 (head read, batch 2) |
| [EVALUATION-AGENT.md](EVALUATION-AGENT.md) | Generated benchmark report (counts source) | generated snapshot, 2026-11-13 — do not hand-edit; regenerate | 2026-12-23 (read; numbers not re-run) |
| [HARNESS-PLAN.md](HARNESS-PLAN.md) | Unresolved engineering decisions 2–5 (decision 1 resolved 2026-11-22) | current | 2026-12-23 |
| [IMPLEMENTATION-CHECKLIST.md](IMPLEMENTATION-CHECKLIST.md) | Harness implementation gate | current gate, undated in original (header added 2026-12-23); unchecked items may be done or stale | 2026-12-23 (read; items not re-verified) |
| [LICENSES-DEMO.md](LICENSES-DEMO.md) | Demo licences | current | 2026-12-23 (head read, batch 2) |
| [READING-ROOM.md](READING-ROOM.md) | UI / session verification | current | 2026-12-23 (head read, batch 2) |
| [REUSE.md](REUSE.md) | Dependencies and reuse | current | 2026-12-23 (head read, batch 2) |
| [TOOL-CATALOGUE.md](TOOL-CATALOGUE.md) | Tool catalogue | current | 2026-12-23 (head read, batch 2) |
| [TOOL-CONTRACTS.md](TOOL-CONTRACTS.md) | Tool contracts | current | 2026-12-23 (head read, batch 2) |

## ADRs (docs/adr/, 14 + 1 tombstone draft)

All carry in-file Date + Status. Accepted ADRs bind as decisions; read them
for why, not for current state. Never renumber to fill the 0011 gap: 0011 was
chest CT as the first vertical slice, its original record is missing, and
the tombstone records the in-repo evidence. ADR 0006 revisit trigger: phase 2
is not defined with a date or event in the ADR, so treat the trigger as
unrecorded until a phase 2 is declared in ROADMAP.

| ADR | Status (in-file) | Date (in-file) | Last verified |
|---|---|---|---|
| [0001-modular-monolith](adr/0001-modular-monolith.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0002-evidence-model](adr/0002-evidence-model.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0003-orthanc-dicomweb](adr/0003-orthanc-dicomweb.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0004-ohif-and-console](adr/0004-ohif-and-console.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0005-reject-mercure](adr/0005-reject-mercure.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0006-no-ohif-extension-yet](adr/0006-no-ohif-extension-yet.md) | Accepted (revisit in phase 2 — no trigger/date recorded) | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0007-postgres-queue](adr/0007-postgres-queue.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0008-reject-monai-deploy](adr/0008-reject-monai-deploy.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0009-adapter-contract](adr/0009-adapter-contract.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0010-dicom-sr-seg-export](adr/0010-dicom-sr-seg-export.md) | Accepted | 2026-10-25 | 2026-12-23 (head read, batch 2) |
| [0011-identity-unconfirmed](adr/0011-identity-unconfirmed.md) | historical tombstone: chest CT first slice, original record missing, scope superseded by 0013 | original unconfirmed; tombstone 2026-12-23 | 2026-12-23 |
| [0012-llm-boundary](adr/0012-llm-boundary.md) | Accepted, amended by 0014 | 2026-10-25 | 2026-12-23 (head read) |
| [0013-instruments-and-scoreboard](adr/0013-instruments-and-scoreboard.md) | Accepted | 2026-11-12 | 2026-12-23 (head read, batch 2) |
| [0014-pixels-to-agents](adr/0014-pixels-to-agents.md) | Accepted, amends 0012 | 2026-11-12 | 2026-12-23 (head read, batch 2) |
| [0015-solid-electron-client](adr/0015-solid-electron-client.md) | **proposed** — see "Open decision: ADR 0015" above | 2026-11-27 | 2026-12-23 |

## Integration docs (docs/integration/, 8 + toolsets)

| Doc | Owner (topic) | Class | Last verified |
|---|---|---|---|
| [integration/adding-a-model.md](integration/adding-a-model.md) | Adding a model | current | 2026-12-23 (head read, batch 2) |
| [integration/agents.md](integration/agents.md) | Agent integration | current | 2026-12-23 (head read, batch 2) |
| [integration/density.md](integration/density.md) | Density integration | current | 2026-12-23 (head read, batch 2) |
| [integration/nodules.md](integration/nodules.md) | Nodules integration | current | 2026-12-23 (head read, batch 2) |
| [integration/ohif.md](integration/ohif.md) | OHIF integration | current | 2026-12-23 (head read, batch 2) |
| [integration/orthanc.md](integration/orthanc.md) | Orthanc integration | current | 2026-12-23 (head read, batch 2) |
| [integration/standards.md](integration/standards.md) | Standards | current | 2026-12-23 (head read, batch 2) |
| [integration/test-data.md](integration/test-data.md) | Test data | current | 2026-12-23 (head read, batch 2) |
| `integration/toolsets/*.txt` (anatomy, benchmark, compare, core, functional, vascular) | Toolset lists | generated from `radion.mcp.toolsets` per integration/agents.md, do not hand-edit | 2026-12-23 (generator confirmed in agents.md; lists not regenerated) |

## Archive rule

Superseded material with licence, attribution, test or scientific
provenance goes to `docs/archive/` with an archived banner and an index
entry here, because the public history is squashed and may not contain
it. Material without provenance may go to Git history. No archive folder
exists yet: create it with the first archived doc, in that same PR.
