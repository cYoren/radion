# 0013. The product is instruments and a scoreboard for agents

Date: 2026-11-12
Status: Accepted

## Context

radion started as an evidence-first pipeline for one domain (ADR 0011, chest
CT). That scope is too narrow to sell, and widening it one clinical model at a
time is slow: every new anatomy needs a permissively licensed model that fits
4 GB and a validation we cannot afford.

Meanwhile the thing agents actually lack is not another detector. They lack a
way to look at a real exam, measure it with real geometry, and find out
objectively whether they did it well.

## Decision

1. **The product is the agent harness**: deterministic instruments over MCP
   (see, navigate, point, measure, segment) plus a benchmark that scores an
   agent against ground truth. `docs/AGENT-HARNESS-BRIEF.md` is the canonical
   direction.
2. **Primary customer: agent builders.** Hospitals and research groups are
   secondary and get the same instruments on their own data.
3. **Breadth comes from task families, not models.** Measurement primitives
   are modality-agnostic, and ground truth is derived from public reference
   masks with our own geometry code. A new domain is a task pack.
4. **Three skills are scored separately**: measure, locate, interpret.
5. **The evidence compiler is a supporting layer.** It provides optional hints
   to an agent. Its roadmap items (calibrated CT detector, grade A, more
   detectors) no longer gate anything.
6. **A capability counts only when a task family scores it.**

## Consequences

* The next work is `radion.bench` (tasks, scorer, run ledger, benchmark tools),
  not a model adapter.
* Real-exam ingestion (enhanced multi-frame DICOM, MR) rises in priority;
  operations work (OIDC, HL7 worklist, backups) waits for a hospital that asks.
* Dataset licences become as important as weights licences. Each dataset gets a
  ledger row, and non-commercial data cannot back a paid offering.
* ADR 0011 stands as history: chest CT was the first slice, not the scope.
* A good score is an engineering measurement. It is never presented as clinical
  validation.
