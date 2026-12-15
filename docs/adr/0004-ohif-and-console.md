# 0004. OHIF for images; a server-rendered console for traceability

Date: 2026-10-25
Status: Accepted

## Context

The viewer must show images, MPR, segmentations and reports, and must let a user
click a finding and reach its source. Building a viewer is explicitly out of
scope; OHIF is the mature choice (MIT, v3.13.13, native DICOMweb).

But OHIF's SR support renders only the `126000` root with first-class treatment
and otherwise produces a text tree; and a custom panel requires an extension
build (ADR 0006).

## Decision

Split the problem:

* **OHIF** (official `ohif/app` image + a config file) for pixels, MPR, SEG
  overlays and SR viewing.
* **A server-rendered evidence console** (Jinja2, no build step) for the
  evidence graph: findings, grades, conflicts, per-observation provenance,
  source instances, mask digests, and links into OHIF.

The console embeds a rendered frame from Orthanc's WADO-RS `rendered` endpoint
for the relevant slice, so "show me the image" works without any frontend build.

## Consequences

* Zero frontend toolchain in the repository; no Node in the deployment.
* Traceability features (grading rationale, provenance, conflicts) are ours and
  not constrained by OHIF's model.
* Two URLs instead of one integrated experience - a real UX cost, mitigated by
  deep links and thumbnails.
* If a single-pane experience becomes a requirement, the console's JSON API is
  already the data source a future OHIF panel would consume.

## Alternatives rejected

* **Fork OHIF and add panels immediately** - 2-5 days of Node/Rspack work before
  the first clinical pixel, for a UI that is not the hard part.
* **Build a custom viewer** - explicitly out of scope, months of work.
