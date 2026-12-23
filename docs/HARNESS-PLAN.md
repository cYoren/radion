# Harness — unresolved engineering decisions

Status: current. Owner: unresolved engineering decisions and safe defaults. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when a listed decision is taken, then remove it here and record it in its ADR or owner doc; index entry in `docs/README.md` (integration docs: `../README.md`).

The [product roadmap](../ROADMAP.md) owns sequencing. This reference records only unresolved product decisions and their safe defaults. Use [REUSE](REUSE.md) before adding packages and [implementation checklist](IMPLEMENTATION-CHECKLIST.md) for actual release evidence. Do not restart completed tracks from the old plan.

**PENDING format:** needs project lead: question · blocks: work · until answered: safe default.

| Decision | Blocks | Safe default |
|---|---|---|
| 2. Signing/public distribution: Apple Developer ID, Windows signing or explicitly documented alternative | Public installer/download | Private test candidates only; follow [desktop release](DESKTOP-RELEASE.md). |
| 3. Real-exam protection: de-identification including burned-in pixels, encryption at rest/key ownership, retention/audit and access controls | Real patient workflows, external transmission | Synthetic and policy-approved public data only. [ADR 0014](adr/0014-pixels-to-agents.md) governs restrictions. Attestation does not change a study's data class. |
| 4. New dependencies: pynetdicom, pyradiomics, sidecar runtimes for segmentation / MONAI | Optional PACS C-STORE and new adapters | Keep existing dependencies; re-check current need, licence and acceptance test before adding. |
| 5. Local or remote model policy on real exams | Remote processing/production provider selection | Do not transmit real patient data without explicit authorized policy, safeguards and tests. Existing public research runs are separate. |

Decision 1 (2026-11-22): prioritize radiologist audit/usefulness when a product feature conflicts with agent-builder convenience; maintain the same tools and benchmark for both. [Original design brief](AGENT-HARNESS-BRIEF.md).

Deferred package ideas: C-STORE receiver, sidecar adapters with digest/manifest checks, radiomics and segmentation plugins. Only build against a named need and task-family score; keep the core model-agnostic. Bulk import/export, plugin CLI/conformance, protocols, sessions and bulk agent execution already have implementation evidence; do not infer release readiness from a checked item. Pending paid-call recovery, public bulk scorecard and clean-machine release gates remain in the implementation checklist.

Previous multi-track implementation plans are historical and not active.
