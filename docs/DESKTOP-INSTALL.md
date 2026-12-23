# A desktop install a radiologist can run

Status: current. Owner: desktop install build and clean-machine evidence. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when a new install build is exercised; index entry in `docs/README.md` (integration docs: `../README.md`).

Status: option A is built (`tools/bundle.py`, `radion desktop`) and ran on a
clean, non-admin Windows 11 account and a clean macOS profile, 2026-11-22.
Decision 2 is taken: **bundle Postgres**, no embedded-database port. Decisions
1 (signing) and 3 (data protection) are still open. The release checklist is
`docs/DESKTOP-RELEASE.md`.

## What a radiologist can do today, with the current branches

Verified by running it, not by reading it:

| step | state |
| --- | --- |
| install | unzip one download and double-click `Radion.cmd` / `Radion.app` / `radion`: no Python, no Postgres, no admin, no terminal |
| `radion init-db` | works |
| `radion serve --with-worker` (PR #18) | one command: console, reading room and analysis |
| drop a DICOM folder, `.zip` or radiograph on the worklist | works; the exam is `restricted` (ADR 0014) and analysed in place (PR #17) |
| reading room shows the study without a manual reload | works (PR #19) |
| slice renders in the Live Viewport | works, verified in Chromium, headless Edge on Windows 11 and headless Chrome on macOS |
| findings, report, steps, replay, instruments | work |
| API without `RADION_API_KEY` | answers 503 by design; the console and reading room keep working, which is the right default for one machine |

So the *reading* experience is complete. The gap is everything before line 1 of
that table.

## What blocked a download-and-launch install (before option A was built)

1. **There is no artifact.** Nothing to download. Building one is the task.
2. **Postgres.** The schema, the queue (`SELECT … FOR UPDATE SKIP LOCKED`), the
   JSON columns and the migrations are Postgres-shaped. Measured surface in
   `src/radion`: 17 `jsonb`, 29 `::` casts, 7 `ON CONFLICT`, 4 `SKIP LOCKED`,
   2 `make_interval`, 3 `RETURNING`. Bounded, but a port, not a flag.
3. **First run.** `init-db`, then a browser tab, then a key that is not needed
   for the console. Fine for us; a wizard for a radiologist.
4. **Where the data lives.** The per-OS defaults exist (`platform.paths`, PR #13)
   but nothing creates them or shows them to the user on first run.

Measured costs, from this machine and the Windows 11 box:

| piece | size | note |
| --- | --- | --- |
| Python 3.12 install (Windows, full) | 901 MB | the embeddable zip is ~10 MB, stdlib only |
| portable PostgreSQL 17 (Windows, full EDB layout) | 848 MB | `bin` + `lib` + `share` alone is ~150–200 MB; `pgAdmin 4`, `StackBuilder`, `doc`, `include` are dead weight |

## Options

**A. Bundle the pieces (recommended).** Embeddable Python + vendored wheels +
trimmed portable PostgreSQL + a launcher, per OS. No admin, no registry, no
Python on the machine. This is the option I have the most evidence for: on the
Windows 11 test box, a portable PostgreSQL 17 and a portable `uv` already run as
an unprivileged user, with the database on port 55432 and the work in a user
directory, and the whole matrix (serve, worker, MCP, analyse, bench, pytest) ran
that way.
Cost: one build script per OS, ~250–350 MB per artifact, no compiler needed on
the target machine.

**B. One-folder freeze (PyInstaller).** Single artifact, no Postgres replaced, so
it still needs A's Postgres. Known friction: uvicorn's dynamic imports, Jinja
templates and SQLAlchemy dialects need explicit data/hidden-import handling, and
SciPy needs packaging hooks. This approach would still need portable Postgres.

**C. Drop Postgres for an embedded database.** Would make the artifact ~100 MB
and the first run trivial, but it touches the queue's locking semantics (the
`SKIP LOCKED` claim is what makes "one worker or three" safe), the JSON columns,
and every `::` cast. It also changes the Linux deployment, which is frozen: the
`deploy/` and `Dockerfile` story depends on Postgres today. I would not do this
without a decision, and I do not think it is worth it before someone has used A.

## What I am not deciding, and why

These three are the reason this document exists rather than a finished installer:

1. **Signing and notarization.** A macOS `.app` that is not signed with a
   Developer ID and notarized will be blocked by Gatekeeper; a Windows `.exe`
   without an Authenticode certificate shows SmartScreen warnings until it has
   reputation. The identity and the release-gate machinery exist for the other
   apps in this account, so this is an operational task on that machinery, not a
   new capability. It also decides the shape of the artifact (`.dmg` + `.pkg`
   versus a zip that the user unzips and runs).
2. **The database.** A or C. A is my recommendation, C is a real option if the
   priority is "one small file", and the answer changes the release calendar.
3. **The data-protection scope of a clinical install.** What a radiologist's
   workstation build must promise: encryption at rest for the work directory,
   audit retention, a no-telemetry statement, de-identification before any model
   sees pixels (ADR 0014 is the current gate), and the exact "not a medical
   device" wording. That is a product and compliance decision, not an
   engineering one.

## What was built, and where this plan was wrong

The builder packages the Python runtime and Postgres for Windows x86-64,
macOS arm64, and Linux x86-64. See `tools/bundle.py` for the archive names and
each target's dependency lock.

Corrections to the plan below, found by building and running it:

- **"Embeddable Python" only exists for Windows**, and python.org's embeddable
  zip stopped at 3.12.10 (security-only releases ship no binaries). The bundle
  uses python-build-standalone 3.12.16 `install_only_stripped` on all three
  OSes, trimmed of tkinter, idle, tests and pip.
- **A trimmed portable Postgres already exists**: zonky's embedded-postgres
  binaries on Maven Central are `bin` (initdb, pg_ctl, postgres) + `lib` +
  `share`, 60–137 MB per OS once trimmed and de-duplicated. No EDB layout to trim (the Windows build still
  carries pgAdmin's wxWidgets DLLs; the bundle removes them).
- **macOS kills what a finished app started.** A `.app` whose script starts
  radion in the background and exits has radion and `initdb` SIGTERMed a second
  later, even in a new session. The app process has to *be* radion, and a plain
  process cannot answer the Dock's Quit, so the macOS app keeps a native dialog
  on screen ("Open worklist" / "Stop radion") and has no Dock icon.
- **Windows will not let pg_ctl open a log another process holds open**, so the
  server log (`postgres.log`) and the tools' output (`pg_ctl.log`) are separate.
- **`ricam5`'s `ricar` is an administrator**, so it cannot prove a non-admin
  install; the clean runs use a fresh standard user, `radtest`.

The plan as it was written:

1. `tools/bundle.py`: assemble `python/`, `site-packages/`, `pgsql/` (trimmed),
   `data/` and a launcher into `dist/radion-<os>-<arch>/`. Deterministic, built
   from a pinned lock file, no network at run time.
2. Launcher: starts Postgres on a free port with a data directory under the
   per-OS path, runs `init-db` once, starts `serve --with-worker`, opens the
   browser, and stops everything on exit. Windows gets a `.cmd` plus a tray-less
   `pythonw` stub; macOS a `.app` wrapper around the same script; Linux a
   `.desktop` entry.
3. `radion doctor` (PR #13) grows the first-run checks: writable data directory,
   Postgres answering, port free, and the exact line to read if one fails.
4. A release checklist that runs the radiologist path on a clean Windows and a
   clean macOS box before any download link is published, in the same spirit as
   the release gate for the store apps.

Steps 1, 3 and 4 are mechanical once A is chosen. Step 2 is where the platform
detail lives, and it is the part I would want reviewed rather than invented.
