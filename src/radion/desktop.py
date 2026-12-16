"""``radion desktop``: the double-click workstation install.

One process does everything a radiologist needs on one machine:

1. starts the bundled PostgreSQL on a free loopback port, with its data
   directory under the per-user desktop root (``platform.desktop``);
2. creates the database and the schema the first time (``init-db``);
3. serves the console and the reading room on another free loopback port,
   with the analysis worker on a thread (``serve --with-worker``);
4. opens the assistant in the browser;
5. on exit - Ctrl+C, a stop request, the dialog's "Stop radion" - stops the
   server, lets a job in flight finish, then stops PostgreSQL.

Launching it again while it runs does not start a second copy: it offers to
open the assistant or stop radion. Nothing here needs an API key; ``/api/v1``
answers 503 without one, by design, and the console does not use it.

A failure during start-up is written to ``logs/startup-error.html`` and opened
in the browser, with the ``radion doctor`` output, because under ``pythonw``
or a Finder double-click there is no terminal for a traceback to land in.
"""

from __future__ import annotations

import argparse
import contextlib
import html
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from dataclasses import dataclass
from pathlib import Path

from radion.platform import desktop as platform_desktop

logger = logging.getLogger("radion.desktop")

PG_USER = "radion"
PG_DATABASE = "radion"
PREFERRED_HTTP_PORT = 8811
PREFERRED_PG_PORT = 55432
# How long a stop waits for the analysis it interrupted. A job still running
# after this is re-claimed on the next start (the queue's visibility timeout).
JOB_GRACE_S = 600.0


@dataclass(frozen=True)
class Layout:
    """Every path the desktop install writes, under one root."""

    root: Path

    @property
    def pgdata(self) -> Path:
        return self.root / "pgdata"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def run(self) -> Path:
        return self.root / "run"

    @property
    def password_file(self) -> Path:
        return self.root / "pg.password"

    @property
    def state_file(self) -> Path:
        return self.run / "desktop.json"

    @property
    def stop_file(self) -> Path:
        return self.run / "desktop.stop"

    @property
    def error_page(self) -> Path:
        return self.logs / "startup-error.html"

    def create(self) -> None:
        for path in (self.root, self.logs, self.run):
            path.mkdir(parents=True, exist_ok=True)


def bundle_dir() -> Path:
    """The unpacked download: ``python/`` and ``pgsql/`` sit side by side."""
    override = os.environ.get("RADION_BUNDLE_DIR")
    return Path(override) if override else Path(sys.prefix).resolve().parent


def pg_tool(name: str) -> Path:
    return bundle_dir() / "pgsql" / "bin" / platform_desktop.executable(name)


def free_port(preferred: int) -> int:
    """``preferred`` if nothing listens on it, otherwise one the OS picks."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return sock.getsockname()[1]
    raise OSError("no free TCP port on 127.0.0.1")


def database_url(password: str, port: int) -> str:
    return f"postgresql+psycopg://{PG_USER}:{password}@127.0.0.1:{port}/{PG_DATABASE}"


def environment(layout: Layout, *, pg_port: int, http_port: int, password: str) -> dict[str, str]:
    """The ``RADION_*`` settings a desktop install runs with.

    Every path is set explicitly, so the frozen Linux server defaults are never
    consulted and the whole install lives under one folder the user owns.
    """
    root = layout.root
    return {
        "RADION_DESKTOP_ROOT": str(root),
        "RADION_DATABASE_URL": database_url(password, pg_port),
        "RADION_HOST": "127.0.0.1",
        "RADION_PORT": str(http_port),
        "RADION_ARTIFACTS_DIR": str(root / "artifacts"),
        "RADION_INGEST_DIR": str(root / "inbox"),
        "RADION_WORK_DIR": str(root / "work"),
        "RADION_BENCH_PACKS_DIR": str(root / "packs"),
        "RADION_BENCH_PRIVATE_DIR": str(root / "bench-private"),
        "RADION_DICOMWEB_URL": os.environ.get("RADION_DICOMWEB_URL", ""),
        # Model weights fetched on first use (the radiograph encoder) land here.
        "HF_HOME": str(root / "hf"),
    }


# -- state of a running install ------------------------------------------------


def read_state(layout: Layout) -> dict | None:
    try:
        return json.loads(layout.state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def home_url(http_port: int) -> str:
    """The screen the desktop shell and the browser open on: the assistant start page."""
    return f"http://127.0.0.1:{http_port}/assistant"


def answering(http_port: int, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{http_port}/healthz", timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


# A launcher that has written its state but is not answering yet is starting;
# after this long without an answer the state is a leftover whose pid was
# reused by another process (Windows reuses pids quickly after a reboot).
STARTING_GRACE_S = 180.0


def running(layout: Layout) -> tuple[str, int | None]:
    """``("up", port)``, ``("starting", None)``, ``("stale", None)`` or ``("down", None)``."""
    state = read_state(layout)
    if not state:
        return "down", None
    if not platform_desktop.pid_alive(int(state.get("pid", -1))):
        return "stale", None
    if answering(int(state["http_port"])):
        return "up", int(state["http_port"])
    with contextlib.suppress(OSError):
        if time.time() - layout.state_file.stat().st_mtime < STARTING_GRACE_S:
            return "starting", None
    return "stale", None


def claim_state(layout: Layout, *, http_port: int, pg_port: int) -> bool:
    """Create the state file, or return False if another launch just did.

    Exclusive create, so two launches a double-click apart cannot both start:
    the second would otherwise find the first one's Postgres and stop it.
    """
    try:
        fd = os.open(layout.state_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump({"pid": os.getpid(), "http_port": http_port, "pg_port": pg_port}, out)
    return True


# -- PostgreSQL ------------------------------------------------------------------


def _run_pg(args: list[str], log: Path) -> None:
    # Output to a file, never a pipe: on Windows the postmaster inherits the
    # handle, and a pipe would keep `run` waiting for as long as it lives.
    with log.open("a", encoding="utf-8", errors="replace") as out:
        out.write(f"\n$ {' '.join(args)}\n")
        out.flush()
        subprocess.run(
            args, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=True,
            **platform_desktop.quiet_child(),
        )


def _password(layout: Layout) -> str:
    if layout.password_file.exists():
        return layout.password_file.read_text(encoding="utf-8").strip()
    password = secrets.token_urlsafe(24)
    layout.password_file.write_text(password, encoding="utf-8")
    with contextlib.suppress(OSError):
        layout.password_file.chmod(0o600)
    return password


def init_cluster(layout: Layout, password: str) -> bool:
    """Create the cluster once. Returns True when it was created now."""
    if (layout.pgdata / "PG_VERSION").exists():
        return False
    log = layout.logs / "pg_ctl.log"
    _run_pg(
        [
            str(pg_tool("initdb")), "-D", str(layout.pgdata), "-U", PG_USER,
            f"--pwfile={layout.password_file}", "--auth=scram-sha-256",
            "-E", "UTF8", "--locale=C", "--no-instructions",
        ],
        log,
    )
    with (layout.pgdata / "postgresql.conf").open("a", encoding="utf-8") as conf:
        # Loopback TCP only; no Unix socket, whose compiled-in directory may not
        # exist or be writable on a workstation.
        conf.write("\n# radion desktop\nlisten_addresses = '127.0.0.1'\nunix_socket_directories = ''\n")
    return True


def start_postgres(layout: Layout, port: int) -> None:
    # Two logs: the server's own (-l), and what initdb/pg_ctl print. One file for
    # both fails on Windows, which will not let pg_ctl open a log we hold open.
    log = layout.logs / "pg_ctl.log"
    server_log = layout.logs / "postgres.log"
    pg_ctl = str(pg_tool("pg_ctl"))
    # A postmaster left by a launcher that was killed (logoff, power loss) still
    # holds the data directory. Nothing else uses it, so stop it first.
    status = subprocess.run(
        [pg_ctl, "status", "-D", str(layout.pgdata)], capture_output=True, check=False,
        **platform_desktop.quiet_child(),
    )
    if status.returncode == 0:
        _run_pg([pg_ctl, "stop", "-D", str(layout.pgdata), "-m", "fast", "-w"], log)
    _run_pg(
        [pg_ctl, "start", "-D", str(layout.pgdata), "-l", str(server_log), "-o", f"-p {port}", "-w", "-t", "60"],
        log,
    )


def stop_postgres(layout: Layout) -> None:
    with contextlib.suppress(OSError, subprocess.CalledProcessError):
        _run_pg(
            [str(pg_tool("pg_ctl")), "stop", "-D", str(layout.pgdata), "-m", "fast", "-w", "-t", "60"],
            layout.logs / "pg_ctl.log",
        )


def ensure_database(password: str, port: int) -> None:
    import psycopg

    with psycopg.connect(
        host="127.0.0.1", port=port, user=PG_USER, password=password, dbname="postgres",
        autocommit=True, connect_timeout=10,
    ) as conn:
        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (PG_DATABASE,)).fetchone() is None:
            conn.execute(f'CREATE DATABASE "{PG_DATABASE}"')


# -- the run -------------------------------------------------------------------


def _log_to_file(layout: Layout) -> None:
    """Without a terminal (pythonw, Finder) stdout is gone; keep it in a file."""
    stream = sys.stderr
    if stream is None or not stream.isatty():
        out = (layout.logs / "radion.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = out
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _write_error_page(layout: Layout, error: BaseException) -> Path:
    from radion.doctor import format_checks, run_doctor

    try:
        _code, checks = run_doctor()
        doctor = format_checks(checks)
    except Exception as exc:  # noqa: BLE001 - the page must be written whatever failed
        doctor = f"radion doctor could not run: {exc}"
    tails = []
    for name in ("postgres.log", "pg_ctl.log"):
        with contextlib.suppress(OSError):
            # Not UTF-8 on every machine: pg_ctl speaks the Windows UI language.
            text = (layout.logs / name).read_text(encoding="utf-8", errors="replace")
            tails.append(f"== {name}\n" + "".join(text.splitlines(True)[-30:]))
    tail = "\n".join(tails)
    body = (
        "<!doctype html><meta charset=utf-8><title>radion did not start</title>"
        "<body style='font:15px system-ui;max-width:60rem;margin:2rem auto;padding:0 1rem'>"
        "<h1>radion did not start</h1>"
        f"<p>{html.escape(f'{type(error).__name__}: {error}')}</p>"
        f"<p>Everything radion writes is in <code>{html.escape(str(layout.root))}</code>. "
        "Send this page to whoever supports your install.</p>"
        f"<h2>radion doctor</h2><pre>{html.escape(doctor)}</pre>"
        f"<h2>Postgres logs (last lines)</h2><pre>{html.escape(tail)}</pre>"
        f"<h2>traceback</h2><pre>{html.escape(''.join(traceback.format_exception(error)))}</pre>"
    )
    layout.error_page.write_text(body, encoding="utf-8")
    return layout.error_page


def _watch_stop(layout: Layout, server, stopped: threading.Event) -> None:
    while not stopped.wait(1.0):
        with contextlib.suppress(OSError):
            target_pid = layout.stop_file.read_text(encoding="utf-8").strip()
            if target_pid != str(os.getpid()):
                continue
            logger.info("stop requested via %s", layout.stop_file)
            server.should_exit = True
            return


def _open_when_up(http_port: int, browser: bool) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if answering(http_port, timeout=1.0):
            logger.info("radion is ready at %s", home_url(http_port))
            if browser:
                webbrowser.open(home_url(http_port))
            return
        time.sleep(0.5)
    logger.error("the console did not answer within 120 s; see radion.log")


def _control_dialog(layout: Layout, http_port: int, server, stopped: threading.Event, shown: list) -> None:
    """The macOS app's only window: open the assistant, or stop radion.

    macOS keeps a launched app's descendants alive only while the app process
    lives, and a plain process cannot answer the Dock's Quit, so the app *is*
    this process and this dialog is how it is told to stop.
    """
    deadline = time.monotonic() + 120
    while not answering(http_port, timeout=1.0):
        if stopped.wait(0.5) or time.monotonic() > deadline:
            return
    message = f"radion is running at {home_url(http_port)}\n\nExams are stored in {layout.root}"
    while not stopped.is_set():
        choice = platform_desktop.ask_open_or_stop(message, started=shown.append)
        if stopped.is_set() or choice == "cancel":
            return
        if choice == "stop":
            logger.info("stop chosen in the dialog")
            server.should_exit = True
            return
        webbrowser.open(home_url(http_port))


def serve(layout: Layout, *, browser: bool = True, control: bool = False, supervised: bool = False) -> int:
    """Start everything, block until asked to stop, then stop everything."""
    pg_port = free_port(PREFERRED_PG_PORT)
    http_port = free_port(PREFERRED_HTTP_PORT)
    status, _ = running(layout)
    if status in ("down", "stale"):
        # A crashed process can leave its stop request behind. Remove it before
        # publishing this launcher's state, otherwise a reused PID could stop
        # the new runtime immediately.
        with contextlib.suppress(OSError):
            layout.stop_file.unlink()
        if status == "stale":
            with contextlib.suppress(OSError):
                layout.state_file.unlink()
    if not claim_state(layout, http_port=http_port, pg_port=pg_port):
        print("radion is starting; the assistant opens when it is ready")
        return 0
    logger.info("data directory: %s", layout.root)
    try:
        password = _password(layout)
        os.environ.update(environment(layout, pg_port=pg_port, http_port=http_port, password=password))
        from radion.config import reset_settings_cache

        reset_settings_cache()
        created = init_cluster(layout, password)
        start_postgres(layout, pg_port)
        ensure_database(password, pg_port)
        if created:
            logger.info("first run: creating the schema")
        from radion.storage.db import Store

        Store(os.environ["RADION_DATABASE_URL"]).migrate()  # init-db; idempotent

        import uvicorn

        from radion.worker import ask_stop, start_background_worker

        config = uvicorn.Config(
            "radion.api.app:create_app", factory=True, host="127.0.0.1", port=http_port, log_level="info",
            timeout_graceful_shutdown=5,
        )
        server = uvicorn.Server(config)
        stopped = threading.Event()
        threading.Thread(target=_watch_stop, args=(layout, server, stopped), daemon=True).start()
        if supervised:
            # The desktop shell owns this pipe. EOF also handles shell crashes.
            def stop_on_eof() -> None:
                try:
                    platform_desktop.wait_for_supervisor_stop(sys.stdin.fileno())
                finally:
                    server.should_exit = True

            def announce_ready() -> None:
                while not stopped.wait(0.05):
                    if server.started:
                        print(home_url(http_port), file=sys.__stdout__, flush=True)
                        return

            threading.Thread(target=stop_on_eof, daemon=True).start()
            threading.Thread(target=announce_ready, daemon=True).start()
        else:
            threading.Thread(target=_open_when_up, args=(http_port, browser), daemon=True).start()
        dialogs: list = []
        if control:
            threading.Thread(
                target=_control_dialog, args=(layout, http_port, server, stopped, dialogs), daemon=True
            ).start()
        # The desktop already migrated before starting Uvicorn. Avoid a second
        # concurrent migration from the worker during API startup.
        worker_thread = start_background_worker("desktop", migrate=False)
        try:
            server.run()
        finally:
            stopped.set()
            for dialog in dialogs:
                with contextlib.suppress(OSError):
                    dialog.terminate()  # radion stopped some other way: close its window
            logger.info("console stopped; waiting for the analysis in flight")
            ask_stop()
            worker_thread.join(JOB_GRACE_S)
            if worker_thread.is_alive():
                logger.warning("a job was still running after %.0f s; it is re-queued on next start", JOB_GRACE_S)
    finally:
        stop_postgres(layout)
        with contextlib.suppress(OSError):
            layout.stop_file.unlink()
        with contextlib.suppress(OSError):
            layout.state_file.unlink()
        logger.info("radion stopped")
    return 0


def request_stop(layout: Layout, wait_s: float = JOB_GRACE_S + 60) -> bool:
    """Ask a running install to stop, and wait until it has."""
    state = read_state(layout)
    if not state or running(layout)[0] in ("down", "stale"):
        return True
    layout.stop_file.write_text(f"{state['pid']}\n", encoding="utf-8")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if read_state(layout) != state:
            return True
        time.sleep(0.5)
    return False


def doctor(layout: Layout) -> int:
    """``radion doctor`` with the settings the desktop install runs with."""
    from radion.config import reset_settings_cache
    from radion.doctor import format_checks, run_doctor

    state = read_state(layout) or {}
    password = layout.password_file.read_text(encoding="utf-8").strip() if layout.password_file.exists() else ""
    os.environ.update(
        environment(
            layout,
            pg_port=int(state.get("pg_port", PREFERRED_PG_PORT)),
            http_port=int(state.get("http_port", PREFERRED_HTTP_PORT)),
            password=password,
        )
    )
    reset_settings_cache()
    code, checks = run_doctor()
    print(format_checks(checks))
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="radion desktop", description=__doc__.split("\n\n")[0])
    parser.add_argument("--stop", action="store_true", help="stop a running install and wait for it")
    parser.add_argument("--doctor", action="store_true", help="run radion doctor with the desktop settings")
    parser.add_argument("--no-browser", action="store_true", help="do not open the assistant")
    parser.add_argument("--supervised", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--control", action="store_true",
        help="keep an open-or-stop dialog on screen while radion runs (the macOS app)",
    )
    parser.add_argument("--root", type=Path, default=os.environ.get("RADION_DESKTOP_ROOT"),
                        help="data directory (default: platform per-user directory)")
    args = parser.parse_args(argv)

    layout = Layout((args.root or platform_desktop.desktop_root()).resolve())
    if args.stop:
        stopped = request_stop(layout)
        print("radion stopped" if stopped else f"radion did not stop; see {layout.logs / 'radion.log'}")
        return 0 if stopped else 1
    if args.doctor:
        return doctor(layout)

    layout.create()
    status, port = running(layout)
    if args.supervised and status in ("starting", "up"):
        print("Another Radion runtime is already using this data directory", file=sys.stderr)
        return 1
    if status == "starting":
        print("radion is starting; the assistant opens when it is ready")
        return 0
    if status == "up":
        if args.no_browser:
            print(f"radion is already running at {home_url(port)}")
            return 0
        choice = platform_desktop.ask_open_or_stop(f"radion is running at {home_url(port)}")
        if choice == "open":
            webbrowser.open(home_url(port))
        elif choice == "stop":
            request_stop(layout)
        return 0

    if status == "stale":
        with contextlib.suppress(OSError):
            layout.state_file.unlink()  # left by a run that was killed
    _log_to_file(layout)
    try:
        return serve(layout, browser=not args.no_browser, control=args.control, supervised=args.supervised)
    except Exception as exc:
        logger.exception("radion did not start")
        page = _write_error_page(layout, exc)
        if not args.no_browser:
            webbrowser.open(page.as_uri())
        print(f"radion did not start: {exc}\nsee {page}", file=sys.__stderr__ or sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
