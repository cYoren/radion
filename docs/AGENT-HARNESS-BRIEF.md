# Agent harness — product principles and architecture map

Status: current. Owner: harness principles and architecture map. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when ROADMAP sequencing or ADR 0013 changes; index entry in `docs/README.md` (integration docs: `../README.md`).

General-purpose product design, not a second roadmap. [ROADMAP](../ROADMAP.md) owns product work order. [README](../README.md) describes the current implementation; [CLAIMS](CLAIMS.md) separates evidence from simulations and plans.

## The point

Give radiology agents deterministic instruments over MCP (see, navigate, point, measure, segment) and a reproducible scoreboard against independent references. A radiologist can audit, replay and correct the same operations. Breadth comes from measurement primitives and task families rather than building a clinical detector for every condition. Radiologists and hospitals are the product priority when features conflict (founder decision 2026-11-22); agent builders use the same runtime and benchmark. External evaluation pilots can start on public/synthetic exams; clinical adoption is a separate gate.

## Non-negotiables

1. The agent chooses tools and writes; deterministic services own geometry, measurements and evidence. No eyeballed measurements.
2. Every finding or report sentence must reference evidence scoped to the correct study; measured, predicted and inferred claims remain distinguishable. Model confidence is not automatically a probability.
3. Every claimed capability requires a scored task family and defensible reference. Grounding alone does not establish correctness. Keep measure, locate and interpret performance distinct.
4. Ground truth stays on the trusted scorer side, never in tools, model inputs or logs accessible to the agent. Patient-separated public/hidden splits, versioned packs, justified tolerances and independent definitions.
5. Works without an LLM. Report baseline/oracle and failures, cost, uncertainty and coverage. Do not call the oracle a clinical validation or independent reference.
6. No unqualified “normal”, rule-out or diagnostic claim. Report what was not checked; research only until appropriate clinical validation and authorization.
7. Public/synthetic or appropriately authorized data only. [ADR 0014](adr/0014-pixels-to-agents.md) controls image transmission; no patient identifiers in outputs, no burned-in PHI exposure, no unapproved remote processing.
8. Model plugins, not core dependencies; verify code AND weights/data licences and conformance before adoption. [Reuse policy](REUSE.md).
9. Test improvements on frozen tasks, recording cost and failure modes. Spend requires a sourced estimate and explicit authorization.

## Architecture and specifications

| Concern | Source of truth |
|---|---|
| Runtime, DICOM, evidence, queue and adapter boundary | [Architecture](../ARCHITECTURE.md), [ADRs](adr/), [adapter contract](integration/adding-a-model.md) |
| Tool surface, units, refusals and image/measurement IDs | [Catalogue](TOOL-CATALOGUE.md), [contracts](TOOL-CONTRACTS.md) |
| Tasks, scoring, hidden answers, costs, calibration, MCP/CLI lifecycle | [Benchmark spec](BENCH-SPEC.md) (a former BENCH-V2.md link was removed 2026-12-23: no such file exists in the repo; v2 decisions, if still needed, belong in BENCH-SPEC.md or an ADR) |
| Image delivery, external harness configs, smoke tests, reading skills | [Agent integration](integration/agents.md) |
| Reader UI, permissions, shared sessions, corrections | [Reading room](READING-ROOM.md), [implementation evidence](IMPLEMENTATION-CHECKLIST.md) |
| Platform packaging and release | [Cross-platform](CROSS-PLATFORM.md), [desktop release](DESKTOP-RELEASE.md) |
| Open product decisions | [Harness decisions](HARNESS-PLAN.md) |

## Implementation constraints

- Use patient-space millimetres and the shared conversion in `src/radion/domain/geometry.py`; preserve voxel index order (k,j,i). Projection images have synthetic planar geometry; refuse physical lengths when spacing is missing. Do not weaken geometry checks. Do not label MR arbitrary intensities HU.
- Content-addressed evidence uses study and pipeline/tool versions; update the platform version when the evidence contract changes. Study-scoped references must not cross patients/studies. Separate benchmark task IDs from reader session IDs.
- Define each task's plane/axis/unit/reference/tolerance; mask-derived values check geometry, not independent measurement definitions. Use an independent phantom/manual reference where required. Report matched hint/no-hint settings and patient-level uncertainty.
- Preserve bounded sessions, budgets, approvals, ordered event replay, safe cancellation and no duplicate paid calls/writes after interruption. External image delivery must actually reach the model; a handshake alone is not a verified client.
- Prior comparison in clinical use requires lawful patient linkage, registration and a data-protection decision. Explicit pseudonymous pairs from approved public cohorts do not require a general clinical patient-linkage system.
- Use the smallest necessary tool/adapter; prefer measured improvement on a named task to speculative model or UI additions. Human review, documentation of unresolved decisions and licence verification are gates, not optional.

## Handoff

Use the active roadmap, read the relevant specification, implement one bounded work package, and record its reproducible exit test. [README](../README.md) owns setup and demo commands; [evaluation](../EVALUATION.md) and generated scorecards own results. Old B0–B7 schedules, feature inventories and dated build instructions are superseded, not new tasks.
