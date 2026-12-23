# Running radion on Linux, Windows and macOS

Status: current. Owner: platform paths and start/stop differences. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when a platform path or launcher changes; index entry in `docs/README.md` (integration docs: `../README.md`).

One table, three short sections. radion is the same program on all three: the
differences are where it keeps its files and how the operating system starts and
stops a long-running process.

Linux is frozen. `Dockerfile`, `docker-compose.yml` and every existing
deployment name these paths, so they do not move. Windows and macOS resolve
their own root, and an `RADION_*` environment variable still wins on all three.
`radion doctor` prints exactly what any given install resolved.

## Where the data lives

| | Linux (unchanged) | Windows 11 | macOS |
| --- | --- | --- | --- |
| root | `/var/lib/radion` | `%LOCALAPPDATA%\radion` | `~/Library/Application Support/radion` |
| artifacts | `/var/lib/radion/artifacts` | `…\radion\artifacts` | `…/radion/artifacts` |
| ingest inbox | `/data/inbox` | `…\radion\inbox` | `…/radion/inbox` |
| work | `/var/lib/radion/work` | `…\radion\work` | `…/radion/work` |
| benchmark packs | `/var/lib/radion/packs` | `…\radion\packs` | `…/radion/packs` |
| benchmark answers | `/var/lib/radion/bench-private` | `…\radion\bench-private` | `…/radion/bench-private` |
| runtime control files | `/run/radion` | `…\radion\run` | `…/radion/run` |

`RADION_ARTIFACTS_DIR`, `RADION_INGEST_DIR`, `RADION_WORK_DIR`,
`RADION_BENCH_PACKS_DIR` and `RADION_BENCH_PRIVATE_DIR` override each row. A
container is not a platform: inside it the Linux paths apply, which is why
`docker-compose.yml` sets them explicitly.

## The three processes, and how each OS starts, stops and logs them

| | serve (API + console) | worker (queue) | mcp (agent surface) |
| --- | --- | --- | --- |
| Linux start | `docker compose up -d api` | `docker compose up -d worker` | `docker compose up -d mcp` |
| Linux stop | `docker compose stop api` | `docker compose stop worker` | `docker compose stop mcp` |
| Linux logs | `docker compose logs -f api` | `docker compose logs -f worker` | `docker compose logs -f mcp` |
| Windows start | `schtasks /run /tn radion-serve` | `schtasks /run /tn radion-worker` | `schtasks /run /tn radion-mcp` |
| Windows stop | `schtasks /end /tn radion-serve` | `radion worker --stop`, then `/end` | `schtasks /end /tn radion-mcp` |
| Windows logs | the task's `.cmd` redirect, or `radion serve` in a terminal | same | same |
| macOS start | `launchctl load ~/Library/LaunchAgents/io.radion.serve.plist` | `…io.radion.worker.plist` | `…io.radion.mcp.plist` |
| macOS stop | `launchctl unload …serve.plist` | `radion worker --stop`, then unload | `launchctl unload …mcp.plist` |
| macOS logs | `~/Library/Logs/radion/serve.log` | `…/worker.log` | `…/mcp.log` |

`radion worker --stop` writes `<work dir>/worker.stop`, which the loop checks
between jobs, so a worker finishes the job it is on and then exits. On Linux and
macOS `SIGTERM` does the same thing; on Windows `SIGTERM` is never delivered,
which is why the stop file exists and why every Windows recipe uses it.

## Linux

Docker Compose is the reference deployment: `docker compose up -d` starts
Postgres, Orthanc, the API, the worker, the MCP endpoint and the OHIF viewer.
`deploy/nginx` and `deploy/ohif` are the sidecars. A bare-metal install runs the
same commands under any supervisor that sends `SIGTERM`; `radion worker --stop`
works there too.

## Windows 11

Native Python 3.12 and a native Postgres (or Docker Desktop) both work; nothing
in the product path needs WSL or bash.

```powershell
git config core.longpaths true        # content-addressed artifacts get deep
uv venv --python 3.12
uv pip install -e ".[dev,cxr,mcp]"
$env:RADION_DATABASE_URL = "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion"
radion init-db

radion doctor                          # paths, codecs, database, ports
radion phantom --out data\inbox\phantom
radion analyse --dir data\inbox\phantom
radion serve                           # http://localhost:8811
```

`deploy\windows\install-service.ps1` registers `serve`, `worker` and the MCP
HTTP endpoint as Task Scheduler tasks at logon, running as the user who owns the
data (a Windows *service* would need an administrator and a stored password for
the same job). `deploy\windows\uninstall-service.ps1` stops the worker politely
and removes them.

Long paths: either enable the machine policy
(`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled = 1`) or
rely on `radion.platform.fs.long_path`, which prefixes computed paths with
`\\?\`. `radion doctor` reports which is in effect.

## macOS

Apple silicon and Intel both run the same code; `uv` installs a native Python
3.12 either way.

```bash
brew install postgresql@17
uv venv --python 3.12
uv pip install -e ".[dev,cxr,mcp]"
export RADION_DATABASE_URL="postgresql+psycopg://radion:radion@127.0.0.1:55432/radion"
radion init-db
radion doctor
```

`deploy/macos/install.sh --radion ~/radion/.venv/bin/radion` renders the
`io.radion.{serve,worker,mcp}` launchd agents into `~/Library/LaunchAgents`,
lints them with `plutil` and loads them. Logs land in `~/Library/Logs/radion`.
A local agent client should use `radion mcp --transport stdio` — launchd cannot
hand a process to another process's pipes.

### The console on a native install

Every page of the evidence console and the reading room is served by `radion
serve` itself: no Node, no build step, no external assets. The reading-room
**Live Viewport** renders slices from the volume, and the agent steps, findings
and report panels are the same on all three OSes.

The one thing that does not move is OHIF. The "OHIF Viewer" tab and the "OHIF
tab ↗" link point at `viewer_url` (`http://localhost:3000`), which only exists
when the compose stack's `ohif` service is running — on a bare-metal Linux
install it is just as absent as on Windows or macOS. The Live Viewport is the
viewer that always works.

## What is known to differ, and what is not

- **DICOM codecs**: the same wheels exist for all three OSes, and `radion doctor`
  imports them and reports which plugins each transfer syntax has.
- **Postgres**: any reachable Postgres works. The parity runs used
  `postgres:17-alpine` on Linux, a native Windows build of PostgreSQL 17.6 and
  Homebrew's `postgresql@17` on macOS.
- **Peak memory**: `resource` does not exist on Windows. `radion.platform.process`
  reads `GetProcessMemoryInfo` there and reports `null` if even that fails. An
  absent number is honest; a fabricated one is not.
