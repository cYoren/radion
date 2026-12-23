# ADR 0015: SolidJS client and Electron desktop shell

**Status:** proposed. Adopt the architecture after the browser slice and packaged desktop trial pass the criteria below.

**Date:** 2026-11-27

> **Index note (2026-12-23, neutral pointer only):** the docs index
> ([`../README.md`](../README.md), "Open decision: ADR 0015") flags a
> contradiction between this ADR's status above and Electron/Solid
> shipping language in `AGENTS.md`/`README.md`. This note changes neither
> this ADR's status nor those shipping claims; resolution is a project-lead
> decision recorded in the index.

## Context

Radion already has a Python/FastAPI runtime, an MCP server, a worker, a
Postgres-backed queue, SSE traces, and a server-rendered reading room. The
remaining harness work needs resumable sessions, a shared event model, and a
desktop client that can ship with the local runtime. Replacing the runtime with
Node would duplicate or risk the DICOM, geometry, evidence, and benchmark
implementation.

OpenCode V2 has a [service API for sessions, permissions and events](https://opencode.ai/docs/api).
Its [desktop package](https://github.com/anomalyco/opencode/blob/08cc1967e2bbf97e12381d25f9ae58cb5c74a51b/packages/desktop/package.json)
uses Electron, electron-builder and SolidJS. The [shared app](https://github.com/anomalyco/opencode/blob/08cc1967e2bbf97e12381d25f9ae58cb5c74a51b/packages/app/package.json)
uses `vite-plugin-solid`, and the [preload](https://github.com/anomalyco/opencode/blob/08cc1967e2bbf97e12381d25f9ae58cb5c74a51b/packages/desktop/src/preload/index.ts)
exposes native capabilities through a bridge. Radion can use the same process boundary with its own Python service.

## Decision

1. Keep Python as the source of truth for DICOM, geometry, evidence, tools,
   benchmark execution, queueing, and inference.
2. Build a SolidJS/TypeScript client with Vite. Generate request/response types from FastAPI's OpenAPI schema and contract-test the typed event stream separately. Keep the UI usable in a browser without Electron.
3. Add Electron as a thin native shell that starts and supervises the local
   Python service through the existing launcher lifecycle, owns native menus and file pickers, and exposes only typed preload calls for those operations. Python keeps ownership of the worker and database lifecycle.
4. Keep the FastAPI server-rendered client operational until the Solid client
   passes the reading-room and desktop release gates.
5. Run long inference and evaluation work in Python worker processes. The
   Electron main process must never block on DICOM decoding, Postgres, or model
   execution.
6. Keep OHIF as an independent viewer with its existing DICOMweb integration. The first packaged slice uses Radion's local viewport and does not require Orthanc or a remote viewer.

## Alternatives and effort

| Option | Fit for Radion |
|---|---|
| Existing browser launcher | Already runs the portable Python/Postgres bundle. Lowest release overhead; retain as fallback and measure against it. |
| Electron + SolidJS | A window pointed at the existing console is a small prototype. Porting the workstation and shipping reliable installers is a separate, larger job. Chromium gives the viewer a consistent engine; shipping it adds installer size, memory and update work. |
| Tauri + SolidJS | [Supports sidecars](https://v2.tauri.app/develop/sidecar/) and uses the platform WebView. May reduce shell size, but adds a Rust build and renderer differences across Windows, macOS and Linux. It still has to ship Radion's Python wheels, codecs and Postgres. Revisit if measured Electron overhead is unacceptable for a pilot. |
| React client | Reconsider if the product needs to build inside OHIF's extension stack. The current [OHIF integration](../integration/ohif.md) is through DICOMweb and links, so it does not dictate Radion's UI framework. |

## Security and packaging constraints

- `nodeIntegration: false`, `contextIsolation: true`, and sandboxed renderers.
- Use packaged local assets and an authenticated loopback API with an ephemeral port and per-launch credential. Keep the credential out of renderer JavaScript, URLs and logs; use a narrow main-process proxy that allows only approved Radion routes and streaming. Reject foreign origins, unexpected navigation and unauthorized IPC senders. Follow [Electron's security guidance](https://www.electronjs.org/docs/latest/tutorial/security).
- Use a restrictive content policy; keep report text, tool output and image annotations inert. The preload exposes neither raw IPC nor arbitrary filesystem or process access. Keep provider secrets and the study store in Python.
- Start with the bundle produced by [`tools/bundle.py`](../../tools/bundle.py). Stage the existing portable Python, native wheels, viewer assets and trimmed Postgres outside the Electron archive for each OS and architecture. Keep heavyweight model weights optional. Use one owner for the data directory and process lifecycle so the desktop and old launcher cannot start competing workers.

## Proof before migration

Prototype the shell against the existing console first. On a clean standard-user account, launch without system Python, Postgres or network access; import a synthetic exam, navigate the series and inspect a grounded measurement. Open the app twice, kill the service during a run, then prove restart and shutdown leave the data root usable and no orphan processes. Record installer size, idle memory, cold start and slice-scroll behavior next to the browser launcher. If the shell passes, package the same Solid build used in the browser; retain the current launcher until workflow parity and the [release checklist](../DESKTOP-RELEASE.md) pass. Signing and notarization are release work and remain separate from proving the harness.
