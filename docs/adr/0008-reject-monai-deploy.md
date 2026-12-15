# 0008. Reject MONAI Deploy as a runtime

Date: 2026-10-25
Status: Accepted

## Context

MONAI Deploy is the obvious "medical AI deployment" candidate. Its App SDK
provides DAG operators and DICOM I/O, and the brief asks us to consider it.

## Investigation

* `Project-MONAI/monai-deploy` (the umbrella/runtime) last commit **2025-03-26**;
  informatics-gateway 2025-06-30; workload-manager 2025-03-26. Dormant.
* Only `monai-deploy-app-sdk` is active: **4.0.0** (PyPI 2026-06-13,
  Apache-2.0), now built on Holoscan 5 / CUDA 13 / Python ≥3.10,<3.14.
* It provides: operators, DICOM series→volume, SEG/PDF writers, a folder-based
  job contract, Triton integration.
* It does **not** provide: an SCP, a queue, retries, HTTP, scheduling or
  persistence - i.e. everything a worker needs.

## Decision

Do not adopt it as a runtime. Reuse the good idea (a job is a self-describing
folder of inputs/outputs) in our own `ToolContext` and keep DICOM I/O in
pydicom/highdicom, which we already need.

## Consequences

* No Holoscan/CUDA-version coupling in the core; the core has no torch
  dependency at all.
* We forgo MAP packaged-app portability. If a deployment later requires shipping
  the *same* model package to a MONAI-capable platform, an adapter can wrap the
  App SDK without changing the evidence model.
* If MONAI Deploy's runtime is revived and reaches production use, revisit; the
  adapter boundary keeps that option open.
