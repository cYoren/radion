# Harness implementation checklist

Status: working gate (undated in the original; this header added 2026-12-23)
Last verified: 2026-12-23 (read at the staged head; checked/unchecked items
were not re-run or re-verified against code by this header)

> **Signing gate is tracked twice — do not merge trackers yet.** The
> unchecked "Signing and public distribution decision is made" item below
> overlaps decision 2 (signing/public distribution) in
> [`HARNESS-PLAN.md`](HARNESS-PLAN.md). Until a single tracker is chosen,
> update both places or neither claim is current. `ROADMAP.md` remains the
> only execution tracker.

This is the working gate for the long-running harness pass. A checked
implementation item still needs its listed proof before it is called released.

## Shared session contract

- [x] Stable session IDs use the durable `BenchRun.run_id`.
- [x] Ordered tool events are persisted in JSONL or Postgres.
- [x] Cursor catch-up is available through `/api/v1/runs/{id}/events?cursor=N`.
- [x] Session lookup includes status, cursor and the derived live checklist.
- [x] Cancellation is persisted and observed between tool calls.
- [x] Duplicate sequence writes are idempotent in both ledger backends.
- [x] Open sessions are marked `interrupted` after a service restart.
- [x] Approved toolsets are persisted under the data root and reload on the next process.
- [x] A pending approval question survives a process restart and resumes from a named checkpoint.
- [x] A deterministic loopback model fixture proves no model turn or prior write is repeated after restart.
- [ ] A paid model step has an explicit no-repeat checkpoint proof.

## Agent execution

- [x] `radion run --studies` runs the same runner and ledger as the reading room.
- [x] `/api/v1/agent-runs/bulk` starts selected studies through the same contract.
- [x] Bulk output reports per-session status and aggregate calls, images, tokens and seconds.
- [ ] A public-pack bulk run has a recorded scorecard and spend receipt.
- [x] Checklist state is derived from the trace and report, including unchecked items.

## Client and desktop

- [x] SolidJS/TypeScript/Vite client builds and renders studies, sessions, comparison,
  cancellation, replayed events and checklist state.
- [x] Electron opens the same Reading Room as the browser fallback, with context
  isolation, sandboxing and loopback runtime supervision. Solid remains available
  through **Session preview**.
- [x] Chromium and Electron on Linux exercised the same synthetic import,
  series navigation, measurement, approval, review and offline SEG/SR export.
- [x] Browser replay and cancellation passed while the session was at an approval prompt.
- [x] The private Windows x64 candidate includes a per-user installer and a
  two-series synthetic smoke study. See [desktop evidence](DESKTOP-RELEASE.md#private-windows-x64-test-candidate).
- [ ] Clean-machine desktop launch, restart, shutdown, offline import and installer
  measurements are recorded.
- [ ] Signing and public distribution decision is made.

## Validation run

- [x] Ruff passes for the changed Python surface.
- [x] Focused session, permission, desktop and Reading Room tests pass against isolated PostgreSQL.
- [x] Client `npm run typecheck` and `npm run build` pass.
- [x] Electron `npm run build` passes.
- [ ] Full Python suite completes without a timeout or teardown interruption.
