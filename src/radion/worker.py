"""Background worker.

One process, one job at a time by default (which is what a single GPU
workstation wants), claiming from the Postgres queue. Scaling out means running
another worker - the queue's ``SKIP LOCKED`` claim already supports it, and GPU
contention is then a deployment decision rather than a code change.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
from pathlib import Path

from radion.config import Settings, get_settings
from radion.platform import process as platform_process
from radion.service import process_job
from radion.storage.db import JobQueue, Store

logger = logging.getLogger(__name__)

_STOP = False

# Written by `radion worker --stop` and by the Windows service wrapper, which
# cannot deliver a signal. Cleared by the worker when it exits, so a restart
# does not stop immediately.
_STOP_FILE_NAME = "worker.stop"


def stop_file(settings: Settings) -> Path:
    """Where the stop request lives: the work dir, which is always writable."""
    return Path(settings.work_dir) / _STOP_FILE_NAME


def request_stop(settings: Settings) -> Path:
    """Ask a running worker to finish its current job and exit.

    On POSIX this is the polite alternative to SIGTERM when the caller has no
    way to signal (a container exec, a script). On Windows it is the only path
    that works when the worker runs without a console.
    """
    path = stop_file(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"stop requested by pid {os.getpid()}\n", encoding="utf-8")
    return path


def _stop_requested(settings: Settings) -> bool:
    return stop_file(settings).exists()


def _clear_stop_file(settings: Settings) -> None:
    with contextlib.suppress(OSError):
        stop_file(settings).unlink()


def _handle_signal(signum: int) -> None:
    global _STOP
    logger.info("received signal %s; finishing current job then exiting", signum)
    _STOP = True


def ask_stop() -> None:
    """Ask a running worker loop to exit after the job it is holding."""
    global _STOP
    _STOP = True


def start_background_worker(worker_id: str = "in-process", *, migrate: bool = True) -> threading.Thread:
    """Run the worker loop on a thread of a long-lived process.

    A workstation install is one command: the console, the reading room and the
    analysis all come from `radion serve --with-worker`. The thread is a daemon
    so an unclean exit cannot hang the process, and it shares the queue's
    ``SKIP LOCKED`` claim, so a separate `radion worker` can still be run next to
    it without either claiming the same job twice.
    """
    global _STOP
    _STOP = False

    def _run() -> None:
        try:
            run_worker(worker_id=worker_id, migrate=migrate)
        except Exception:  # noqa: BLE001 - a dead analyser must not kill the console
            logger.exception("in-process worker stopped on an error")

    thread = threading.Thread(target=_run, name="in-process-worker", daemon=True)
    thread.start()
    logger.info("in-process worker started")
    return thread


def run_worker(
    *, poll_interval: float = 2.0, once: bool = False, worker_id: str | None = None, migrate: bool = True
) -> int:
    settings = get_settings()
    store = Store(settings.database_url)
    if migrate:
        store.migrate()
    queue = JobQueue(store, worker_id=worker_id)

    if threading.current_thread() is threading.main_thread():
        # Signals only belong to the main thread; `radion serve --with-worker`
        # runs this loop on a thread and shuts it down through `ask_stop`.
        # POSIX gets SIGTERM/SIGINT. Windows surfaces console control events as
        # SIGINT/SIGBREAK, and a service stop arrives through the SCM, so the
        # loop also honours the stop file that `radion worker --stop` writes.
        installed = platform_process.install_stop_handlers(_handle_signal)
        logger.debug("stop handlers installed: %s", installed)

    stop_inbox = threading.Event()
    inbox_thread = None
    if settings.inbox_watching:
        # A workstation imports whatever is dropped in the inbox.
        from radion.inbox import InboxWatcher

        inbox_thread = threading.Thread(
            target=InboxWatcher(Store(settings.database_url), settings).run_forever,
            args=(stop_inbox,),
            name="inbox-watcher",
            daemon=True,
        )
        inbox_thread.start()
        logger.info("inbox watching enabled (%s)", settings.inbox_dir)

    logger.info("worker %s started", queue.worker_id)
    processed = 0
    while not _STOP:
        if _stop_requested(settings):
            logger.info("stop requested via %s; exiting", stop_file(settings))
            break
        job = queue.claim()
        if job is None:
            if once:
                break
            time.sleep(poll_interval)
            continue

        logger.info("claimed job %s (%s) for study %s", job["id"], job["kind"], job["study_uid"])
        started = time.monotonic()
        try:
            bundle_id = process_job(job, settings=settings, store=store)
            queue.complete(job["id"])
            processed += 1
            logger.info(
                "job %s done in %.1fs -> %s", job["id"], time.monotonic() - started, bundle_id
            )
        except Exception as exc:  # noqa: BLE001 - one bad study must not kill the worker
            logger.exception("job %s failed", job["id"])
            status = queue.fail(job["id"], f"{type(exc).__name__}: {exc}")
            store.audit(
                action="job_failed",
                study_uid=job["study_uid"],
                detail={"job_id": job["id"], "error": str(exc), "outcome": status},
                success=False,
            )
        if once:
            break

    stop_inbox.set()
    if inbox_thread is not None:
        inbox_thread.join(timeout=5)
    _clear_stop_file(settings)
    logger.info("worker stopped after %d job(s)", processed)
    return processed


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    # Keep per-request archive and provider logs out of normal worker output.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if "--stop" in sys.argv:
        path = request_stop(get_settings())
        print(f"asked the worker to stop; it will finish its current job ({path})")
        return 0
    once = "--once" in sys.argv
    return 0 if run_worker(once=once) >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
