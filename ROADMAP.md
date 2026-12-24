# Radion roadmap

Status: current product engineering roadmap. See [AGENTS](AGENTS.md) and [documentation index](docs/README.md).

Radion gives imaging AI teams instruments to inspect and measure exams and a benchmark to find where their agents fail. The harness owns the study session, model and protocol selection, tool permissions, evidence and replay. The reading room, CLI and external agents use that same runtime. Start with the next unblocked item below and record the proof where another operator can reproduce it.

## 1. Score real multimodal agents (B3)

The [local baseline preflight](docs/B3-PREFLIGHT.md) reproduced the scripted and oracle runs on CT, radiograph and MR packs.

- **Offline evidence:** the [instrument adapter](src/radion/bench/instruments.py) shares the multimodal runner with the reading room. `pytest tests/test_bench_instruments.py tests/test_bench_live.py` exercises phantom scoring, PNG delivery, refusals, misses, replay and the separate vision-only adapter. The model transport is simulated. Live image interpretation and performance remain unverified.
- On pinned public CT, radiograph and MR packs, run an approved vision model with the same task IDs and hint mode as the scripted and oracle baselines. A paid CLI run needs a sourced price entry, `--estimate-cost`, and approval before `--allow-spend`. Verify any claimed external-client support with a live model image turn and a scored submission; record which clients remain unverified. Use optional rented/notebook compute only when measured need warrants it; pin the environment, use authorized public/synthetic data, keep reference answers on the trusted scorer and retain spend receipts and resumable manifests. No separate notebook deliverable.
- Done when a second operator can reproduce the scored rows and replay the [evaluation report's](docs/EVALUATION-AGENT.md) ledger. Record model and protocol version, pack hashes and provenance, licence, scores against both baselines, latency and spend, grounding where applicable, and failures including unanswered tasks. Publish only artifacts permitted by the [benchmark spec](docs/BENCH-SPEC.md) and [data-class policy](docs/adr/0014-pixels-to-agents.md).

## 2. Validate one external evaluation workflow

Use the report to recruit one imaging AI team or research lab. Prepare a public or synthetic pack, an install path and a run/replay walkthrough while waiting for access to a team. Ask the team to run its own agent, reproduce a score and explain one failure from the ledger without the author operating the tools. Record time to first reproducible report, whether it changed a model decision, and interest in recurring paid evaluation or a private run. That evidence decides which part of the harness to improve. This is a research pilot; hospital clinical adoption is a separate decision.

A [private Windows candidate and synthetic run/replay walkthrough](docs/DESKTOP-RELEASE.md#private-windows-x64-test-candidate) are available for hands-on testing. Partner access and evidence from the partner's own run remain open.

Local [offline walkthrough](docs/integration/agents.md#try-it-offline): `./scripts/try-it.sh` scored all 15 synthetic CT tasks at 1.0 and replayed the first render with a matching digest. `./scripts/try-it.sh --smoke` passed 18 MCP checks, including a distance measurement from view marks. These checks cover instrument and protocol behavior only.

## 3. Make the session independent of the client

**Implementation:** shared session and named approval checkpoint recovery passed
against the API with a deterministic local model fixture. See the
[implementation checklist](docs/IMPLEMENTATION-CHECKLIST.md) for the evidence.

The shared session contract, ordered ledger, lookup/catch-up, cancellation, approvals and bulk runner already have implementation evidence. Do not recreate them. Remaining proof: governed public-pack bulk run with scorecard and spend receipt, paid-model no-repeat checkpoint recovery when authorized, full-suite completion, and actual cross-client/real-provider gaps verified against current code. Keep benchmark task IDs distinct from study session IDs.

Done when a public exam run started headlessly can be opened in the reading room, interrupted or approved there, and recovered after a client disconnect. A service restart must preserve the trace and pending state; if an active model step cannot resume safely, mark it interrupted and restart from an explicit checkpoint without repeating writes or paid calls. CLI and reading-room re-runs use the same session contract and show what was and wasn't checked. Start this while waiting on model spend or pilot access.

## 4. Improve the failure the evaluation exposed (B4/B5)

- If localisation limits the score, compare the existing marks and crop tools with an optional anatomy or segmentation aid on the same tasks. If claims are the issue, evaluate the interpretation flow for precision, recall and grounding. Use the [harness brief](docs/AGENT-HARNESS-BRIEF.md) and [tool catalogue](docs/TOOL-CATALOGUE.md). Keep a change only if the held-out result improves the target metric, grounding does not regress and cost is recorded. Every accepted claim must trace to evidence.
- Prioritize reading-room changes only when they help reproduce or audit a failure. Fix incorrect unit labels before relying on quantitative results in affected modalities.
- Take on a compiler adapter, longitudinal tracking or hospital operations work only when a named evaluation or pilot requires it. Use the [adapter contract](docs/integration/adding-a-model.md) and verify code and weight licences independently. Define the acceptance test from that workflow before committing to PACS integration, worklists, OIDC, backups or other deployment work. A single detector or a hospital integration does not gate the research harness.

## 5. Ship the same client in the browser and on desktop

**Implementation:** the Reading Room passed workflow parity in Chromium and
Electron on Linux. The private Windows x64 installer is packaged for testing;
native Windows validation and signing remain release gates. See the
[desktop release checklist](docs/DESKTOP-RELEASE.md).

- Keep Python/FastAPI and Postgres. Use SolidJS, TypeScript and Vite for the workstation UI; pilot the session view once the versioned API is available. Keep the existing console until import, series navigation, measurement, approval, review and export pass parity checks. Keep OHIF as an independent viewer. See [ADR 0015](docs/adr/0015-solid-electron-client.md).
- The Electron prototype and Linux parity trial already exist; verify the native candidate on clean machines rather than rebuilding the shell. Compare clean-machine launch, scroll/render behavior, memory and installer size with the browser launcher. Verify single-instance behavior, worker/database shutdown, restart with an existing data root and offline import-to-evidence. Apply the [desktop release checklist](docs/DESKTOP-RELEASE.md) to the new shell before announcing downloads; public signing and distribution still need a decision. The research pilot can use the browser console and MCP without waiting for desktop packaging.

## 6. Approve a real-exam workflow separately

Before a real-exam pilot, decide and test de-identification (including pixels), encryption at rest, key ownership, retention and audit, and the local or remote provider policy. Document the decision and blocked integrations in the [harness reference](docs/HARNESS-PLAN.md). Until then, use synthetic or policy-approved public data for evaluation and desktop testing.

The standalone console binds to loopback by default. The MCP session checks current study access for cached measurements and views. Remote model calls require both transmission and restricted-study opt-ins for restricted studies, and the existing burned-in check also runs for public studies before remote transmission. Synthetic privacy regressions live in `tests/test_mcp.py` and `tests/test_agent_permissions.py`.
