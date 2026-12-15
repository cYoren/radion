# 0007. A Postgres job table, not Celery/Redis/Temporal

Date: 2026-10-25
Status: Accepted

## Context

Analysis must be durable, retryable and idempotent, on one workstation, with one
GPU-consuming worker.

## Decision

A `jobs` table claimed with `FOR UPDATE SKIP LOCKED`, a unique partial index on
`idempotency_key WHERE status IN ('pending','running')`, `available_at` backoff,
and lock reclamation for workers that die mid-job. No broker.

## Rationale

* Celery: extra broker, and prefork + CUDA is a known footgun.
* Dramatiq/RQ: still Redis; RQ has had a pickle-RCE advisory.
* Temporal: 3-5 containers plus workflow versioning, for problems a table with
  40 lines of SQL solves.
* Postgres is already required for the catalogue and evidence, so the queue adds
  no new failure domain.

## Consequences

* Queue observability is SQL (`radion metrics`), not a dashboard. Acceptable.
* Throughput is bounded by Postgres, which is irrelevant at this scale (one GPU,
  minutes per study).
* Multiple workers are supported by the claim query; GPU contention is then a
  deployment decision.
* Correctness depends on the claim being a single atomic statement. It is, and
  the stale-lock reclaim runs *before* the claim (a bug we found and fixed by
  test).
