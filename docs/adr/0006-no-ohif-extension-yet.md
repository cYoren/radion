# 0006. No custom OHIF extension in phase 1

Date: 2026-10-25
Status: Accepted (revisit in phase 2)

## Context

The ideal UX is one screen: images on the left, AI evidence on the right, click a
finding to jump to its slice. OHIF supports panels via `getPanelModule`, so this
is achievable.

Verification against v3.13.13 changed the cost estimate:

* A custom panel **requires building an extension**; runtime extension loading is
  effectively dead (UMD builds externalise `@ohif/*`, and no globals are exposed).
* Registration is `platform/app/pluginConfig.json` plus a mode with
  `modeFactory`; there is no `--config` flag, only `APP_CONFIG`.
* A first custom image build is a Node ≥24 / pnpm / Rspack pipeline with a 24 GB
  heap - the pipeline, not the code, is the usual surprise.
* Commands commonly cited in tutorials (`setActiveViewportIndex`,
  `jumpToSlice`) **do not exist** in v3.13; `jumpToImage` and
  `hydrateSecondaryDisplaySet` do.

Estimated honest cost: 2-5 days, plus ongoing version coupling to OHIF.

## Decision

Defer. Ship conformant DICOM SEG/SR so OHIF's built-in viewports work with zero
custom code, and put traceability in the evidence console, which links into OHIF
for the image.

## Consequences

* No Node toolchain, no fork, no version coupling today.
* The "click a finding inside OHIF" experience does not exist yet; users click a
  trace link and get the console plus a rendered thumbnail and OHIF deep link.
* The console's JSON API (`/api/v1/runs/{id}`) is exactly what a future panel
  would fetch, so the extension remains a UI-only project.
