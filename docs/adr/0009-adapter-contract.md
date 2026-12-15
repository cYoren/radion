# 0009. Adapter + manifest as the only way to add a model

Date: 2026-10-25
Status: Accepted

## Context

The platform must survive model churn: models are replaced, re-licensed, and
re-trained far more often than the pipeline changes. A model hardcoded into the
orchestrator would make every swap a core change.

## Decision

Every model is a `BaseAdapter` subclass with a `ToolManifest`, discovered through
a fixed builtin list or the `radion.tools` entry-point group.

The manifest declares: capabilities (task, modality, body region, concepts,
volumetric/slice constraints), resources (GPU, VRAM, RAM, estimated seconds),
**code licence and weights licence separately**, maturity, citation, and default
parameters.

The adapter implements `healthcheck`, `supports`, and either `analyze` or
`prepare`/`infer`/`normalize`. One template method (`run`) owns timing, error
handling, provenance and logging, so every tool is measured identically.

Adapters may not: mint ids, touch the database, write report text, or mutate the
input volume.

## Consequences

* Adding a model = one module + one manifest + registration (documented in
  `docs/integration/adding-a-model.md`). The orchestrator is untouched.
* The router can reason about a tool it has never imported (capabilities and cost
  come from the manifest).
* Licence hygiene is enforced structurally: a manifest that declares weights
  without a weights licence fails validation, and `commercial_use` defaults to
  false for anything non-permissive or unknown.
* Adapters are less convenient than free-form functions: they must express
  geometry, derivation and confidence explicitly. That is the point.
* A broken third-party plugin cannot prevent startup; it is recorded in the
  registry's failures and surfaced in `/healthz`.
