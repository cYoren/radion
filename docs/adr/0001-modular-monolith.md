# 0001. A modular monolith, not microservices

Date: 2026-10-25
Status: Accepted

## Context

The target deployment is a single Linux workstation with one GPU (4 GB VRAM on
the development machine), one operator, and a few studies per day. The pipeline
is a linear sequence of steps with two parallel branches (tools), not an
independently scaling fleet.

A microservice split was considered because the brief lists services (gateway,
router, inference workers, evidence service, report service). Implemented
literally, that is 6-8 processes, a message contract, distributed tracing and
six Dockerfiles - on one machine.

## Decision

One Python package with enforced module boundaries:

```
domain/     pure types, no I/O
dicom/      DICOM/geometry, no clinical logic
tools/      adapters + manifests, no storage access
reasoning/  fusion, grading, reporting; no DICOM, no DB
storage/    Postgres + artifacts; no clinical logic
pipeline/   orchestration only
api/        HTTP + templates
```

Two processes (`api`, `worker`) share the package and call the same service
functions, so a CLI analysis and a queued analysis are the same code path.

## Consequences

* One deployment artefact; `docker compose up` is 6 containers, 4 of ours.
* Boundaries are module-level, not network-level: a developer *can* import across
  them. Mitigation: the adapter contract forbids storage/DICOM access in tools,
  and review holds the line.
* Horizontal scaling of inference would require extracting `worker`. The queue is
  already separate, so that extraction is a deployment change, not a redesign.
* Debugging is a stack trace, not a trace graph.

## Alternatives rejected

* **Microservices per stage** - distributed-systems cost with none of the
  scaling benefit at this size.
* **Single process (API runs analyses inline)** - a slow study would block the
  HTTP surface and lose work on restart.
