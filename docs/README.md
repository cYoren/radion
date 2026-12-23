# Radion — active documentation

Status: current index (itemized 2026-12-23; previously ADRs and integration
docs were linked only as directories, with no verified dates)
Last verified: 2026-12-23 for the files marked verified below — meaning read
at the staged head that day, not re-run against code/live systems. Every
other file is marked unverified with its evidence date; "unverified" means
indexed/classified on that date, not checked line by line.

Read [AGENTS](../AGENTS.md) first. [ROADMAP](../ROADMAP.md) is the only execution tracker; other documents are contracts, decisions, evidence or operational guides. Do not recursively load the documentation tree.

## Read on demand
| Task | Active reference |
|---|---|
| Setup and demo | [README](../README.md) |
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

## Counts: single source (proposal staged 2026-12-23)

Benchmark task counts are restated in `README.md` and cited in
[CLAIMS](CLAIMS.md); CLAIMS itself warns to verify dated counts against the
generated report. Proposed single source: the generated
[EVALUATION-AGENT](EVALUATION-AGENT.md) report (`radion bench report` owns
the numbers; CLAIMS cites them; README restatements point to both). Pointer
banners were staged in README and CLAIMS on 2026-12-23; no count value was
changed. If the values ever disagree, flag it — do not pick one silently.

## Overlap clusters — wins-on-conflict owner

| Cluster | Wins on conflict |
|---|---|
| [TOOL-CATALOGUE](TOOL-CATALOGUE.md) / [TOOL-CONTRACTS](TOOL-CONTRACTS.md) / [integration/agents](integration/agents.md) | *unassigned* |
| [DESKTOP-INSTALL](DESKTOP-INSTALL.md) / [DESKTOP-RELEASE](DESKTOP-RELEASE.md) / [CROSS-PLATFORM](CROSS-PLATFORM.md) | *unassigned* |
| [LICENSES-DEMO](LICENSES-DEMO.md) / [REUSE](REUSE.md) / [LICENSE_MATRIX](../LICENSE_MATRIX.md) | *unassigned* |
| [AGENT-HARNESS-BRIEF](AGENT-HARNESS-BRIEF.md) / [HARNESS-PLAN](HARNESS-PLAN.md) / [IMPLEMENTATION-CHECKLIST](IMPLEMENTATION-CHECKLIST.md) / [ROADMAP](../ROADMAP.md) | ROADMAP for execution sequencing only (per AGENTS.md); decisions/gates otherwise *unassigned* |
| Signing gate: [HARNESS-PLAN](HARNESS-PLAN.md) decision 2 / [IMPLEMENTATION-CHECKLIST](IMPLEMENTATION-CHECKLIST.md) unchecked signing item | *unassigned* — tracked twice; update both or neither claim is current; do not merge trackers until a single tracker is chosen |
| Benchmark counts: `README.md` / [CLAIMS](CLAIMS.md) / [EVALUATION-AGENT](EVALUATION-AGENT.md) | Generated EVALUATION-AGENT report (proposed single source, above) |

## Top-level docs (16)

| Doc | Owner (topic) | Class | Last verified |
|---|---|---|---|
| [README.md](README.md) (this index) | Docs index | current | 2026-12-23 |
| [AGENT-HARNESS-BRIEF.md](AGENT-HARNESS-BRIEF.md) | Harness principles | current | unverified (evidence 2026-12-23) |
| [B3-PREFLIGHT.md](B3-PREFLIGHT.md) | B3 preflight evidence | snapshot / historical, evidence, not current results | 2026-12-23 (banner added; body is the 2026-11-27 run) |
| [BENCH-SPEC.md](BENCH-SPEC.md) | Benchmark protocol | current | unverified (evidence 2026-12-23) |
| [CLAIMS.md](CLAIMS.md) | What is shown / simulated / planned (cites counts, does not own them) | current | 2026-12-23 |
| [CROSS-PLATFORM.md](CROSS-PLATFORM.md) | Platform paths/start-stop | current | unverified (evidence 2026-12-23) |
| [DESKTOP-INSTALL.md](DESKTOP-INSTALL.md) | Desktop install | current | unverified (evidence 2026-12-23) |
| [DESKTOP-RELEASE.md](DESKTOP-RELEASE.md) | Desktop release | current | unverified (evidence 2026-12-23) |
| [EVALUATION-AGENT.md](EVALUATION-AGENT.md) | Generated benchmark report (counts source) | generated snapshot, 2026-11-13 — do not hand-edit; regenerate | 2026-12-23 (read; numbers not re-run) |
| [HARNESS-PLAN.md](HARNESS-PLAN.md) | Unresolved engineering decisions 2–5 (decision 1 resolved 2026-11-22) | current | 2026-12-23 |
| [IMPLEMENTATION-CHECKLIST.md](IMPLEMENTATION-CHECKLIST.md) | Harness implementation gate | current gate, undated in original (header added 2026-12-23); unchecked items may be done or stale | 2026-12-23 (read; items not re-verified) |
| [LICENSES-DEMO.md](LICENSES-DEMO.md) | Demo licences | current | unverified (evidence 2026-12-23) |
| [READING-ROOM.md](READING-ROOM.md) | UI / session verification | current | unverified (evidence 2026-12-23) |
| [REUSE.md](REUSE.md) | Dependencies and reuse | current | unverified (evidence 2026-12-23) |
| [TOOL-CATALOGUE.md](TOOL-CATALOGUE.md) | Tool catalogue | current | unverified (evidence 2026-12-23) |
| [TOOL-CONTRACTS.md](TOOL-CONTRACTS.md) | Tool contracts | current | unverified (evidence 2026-12-23) |

## ADRs (docs/adr/, 14 + 1 tombstone draft)

All carry in-file Date + Status. Accepted ADRs bind as decisions; read them
for why, not for current state. Never renumber to fill the 0011 gap.

| ADR | Status (in-file) | Date (in-file) | Last verified |
|---|---|---|---|
| [0001-modular-monolith](adr/0001-modular-monolith.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0002-evidence-model](adr/0002-evidence-model.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0003-orthanc-dicomweb](adr/0003-orthanc-dicomweb.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0004-ohif-and-console](adr/0004-ohif-and-console.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0005-reject-mercure](adr/0005-reject-mercure.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0006-no-ohif-extension-yet](adr/0006-no-ohif-extension-yet.md) | Accepted (revisit in phase 2 — no trigger/date recorded) | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0007-postgres-queue](adr/0007-postgres-queue.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0008-reject-monai-deploy](adr/0008-reject-monai-deploy.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0009-adapter-contract](adr/0009-adapter-contract.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0010-dicom-sr-seg-export](adr/0010-dicom-sr-seg-export.md) | Accepted | 2026-10-25 | unverified (evidence 2026-12-23) |
| [0011-identity-unconfirmed](adr/0011-identity-unconfirmed.md) | tombstone draft — identity unconfirmed, do not cite as decision (numbering gap only) | 2026-12-23 (draft) | 2026-12-23 |
| [0012-llm-boundary](adr/0012-llm-boundary.md) | Accepted, amended by 0014 | not captured in 2026-12-23 classification | unverified (evidence 2026-12-23) |
| [0013-instruments-and-scoreboard](adr/0013-instruments-and-scoreboard.md) | Accepted | 2026-11-12 | unverified (evidence 2026-12-23) |
| [0014-pixels-to-agents](adr/0014-pixels-to-agents.md) | Accepted, amends 0012 | 2026-11-12 | unverified (evidence 2026-12-23) |
| [0015-solid-electron-client](adr/0015-solid-electron-client.md) | **proposed** — see "Open decision: ADR 0015" above | 2026-11-27 | 2026-12-23 |

## Integration docs (docs/integration/, 8 + toolsets)

| Doc | Owner (topic) | Class | Last verified |
|---|---|---|---|
| [integration/adding-a-model.md](integration/adding-a-model.md) | Adding a model | current | unverified (evidence 2026-12-23) |
| [integration/agents.md](integration/agents.md) | Agent integration | current | unverified (evidence 2026-12-23) |
| [integration/density.md](integration/density.md) | Density integration | current | unverified (evidence 2026-12-23) |
| [integration/nodules.md](integration/nodules.md) | Nodules integration | current | unverified (evidence 2026-12-23) |
| [integration/ohif.md](integration/ohif.md) | OHIF integration | current | unverified (evidence 2026-12-23) |
| [integration/orthanc.md](integration/orthanc.md) | Orthanc integration | current | unverified (evidence 2026-12-23) |
| [integration/standards.md](integration/standards.md) | Standards | current | unverified (evidence 2026-12-23) |
| [integration/test-data.md](integration/test-data.md) | Test data | current | unverified (evidence 2026-12-23) |
| `integration/toolsets/*.txt` (anatomy, benchmark, compare, core, functional, vascular) | Toolset lists | presumed generated/contract data — confirm before hand-editing | unverified (evidence 2026-12-23) |
