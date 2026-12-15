# 0005. Import explicitly and watch a local inbox

Date: 2026-10-25
Status: Accepted

## Context

Research datasets arrive from local folders or an external archive. We evaluated
Mercure, an open-source DICOM orchestrator (MIT, v0.4.1), as an import trigger.

## Investigation

* v0.4.1 (2026-05-30) is a **security release fixing ten CVEs**, including an
  unauthenticated RCE on port 11112 via `getdcmtags`.
* Routing rules are Python `eval` over DICOM tags; webhooks are fire-and-forget
  (`asyncio.ensure_future`, no retry, no idempotency), so they cannot be a
  durable trigger.
* There is no "external processor" type: custom processing ships as a Docker
  module and the orchestrator drives the **Docker socket** - a host-compromise
  surface.
* A full deployment is roughly 6-8 containers plus Redis and RQ.

## Decision

Do not deploy Mercure. Select archive studies by UID. Import local studies
through the worklist or CLI, and use the watched inbox for local batches.

## Consequences

* No extra stack, Docker socket access, or archive plugin is required.
* Archive arrivals and SEG/SR write-back do not start analysis jobs.
