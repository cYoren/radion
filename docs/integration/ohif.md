# OHIF integration

Status: current. Owner: OHIF viewer integration. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the owning code, adapter or upstream version changes. Index entry: `../README.md`.

OHIF is the viewer. We do not write viewer code; we write **conformant data** and
a **config file**.

## What the deployment runs

* `ohif/app:v3.13.13` (official image, MIT) as a static app behind the gateway.
* `deploy/ohif/app-config.js` mounted over the default config.
* Same-origin DICOMweb: the gateway proxies `/dicom-web` and `/wado` to Orthanc,
  so **there is no CORS configuration anywhere**.

## What we verified about v3.13.13 (these are not obvious)

| Claim | Reality |
|---|---|
| "Add a panel with `window.config`" | A panel requires an extension **build**; runtime extension loading is effectively dead (UMD builds externalise `@ohif/*`) |
| "Use `--config`" | No such flag. Use `APP_CONFIG` or a mounted `app-config.js` |
| "SEG works from DICOMweb" | Yes - **if** the SEG has `ReferencedSeriesSequence` and the archive serves full metadata. Hydration is lazy (user clicks the SEG pill) |
| "SR renders" | Only the `126000` root gets first-class treatment; everything else is a text tree. Hence our SR uses TID 1500 with a `126000` root |
| "`setActiveViewportIndex` / `jumpToSlice` exist" | They do **not** in v3.13. `jumpToImage` and `hydrateSecondaryDisplaySet` do |
| "Static auth headers in the data source work" | They do not. Use a header-injecting proxy (what we do) or OIDC |

## Authentication

Browsers do not send Basic credentials for XHR. `deploy/nginx/entrypoint.sh`
computes a Basic header from `ORTHANC_USER`/`ORTHANC_PASSWORD` and injects it on
`/dicom-web` and `/wado`, so OHIF reaches an authenticated archive without
anyone typing a password.

This means the viewer trusts the gateway. That is appropriate for a
single-workstation, local-first deployment; for multi-user deployments put real
identity in front of the gateway (OIDC) and have it inject the archive
credentials the same way.

## Deep links

```
http://localhost:8101/viewer?StudyInstanceUIDs=<study-uid>
```

The evidence console links every finding to that URL and shows a rendered frame
from WADO-RS `rendered` for the relevant slice, so "show me where" works without
an extension.

## Adding a panel later

Deferred by ADR 0006. The honest cost is 2-5 days plus version coupling:
`pluginConfig.json`, a mode with `modeFactory`, `getPanelModule`, a Node ≥24 /
pnpm / Rspack build, and a ~24 GB heap for the first custom image build. The data
is ready - the panel would fetch `/api/v1/runs/{bundle_id}` which already contains
findings, grades, conflicts, observations, provenance and geometry.
