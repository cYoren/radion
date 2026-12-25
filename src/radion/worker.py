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
import uuid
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


# In-process worker liveness, for /healthz. ``None`` means this process never
# started one (a separate `radion worker` is not this process's to report).
_IN_PROCESS: dict[str, object] = {"thread": None, "beat": 0.0}
#: A loop that has not come round for this long is stuck, not just busy idle.
#: A job in progress beats too (see ``run_worker``), so a long analysis is
#: not mistaken for a dead worker.
STALE_AFTER_S = 120.0


def _beat() -> None:
    _IN_PROCESS["beat"] = time.monotonic()


def in_process_worker_state() -> str | None:
    """``alive``, ``stale`` or ``dead`` for this process's worker thread; else None."""
    thread = _IN_PROCESS.get("thread")
    if thread is None:
        return None
    if not thread.is_alive():  # type: ignore[attr-defined]
        return "dead"
    if time.monotonic() - float(_IN_PROCESS.get("beat") or 0.0) > STALE_AFTER_S:
        return "stale"
    return "alive"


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
    # Job leases are compare-and-set on the worker id, so two processes must
    # never share one: a fixed "in-process" or "desktop" in two consoles on one
    # database would let a stalled worker close a job the other now holds.
    unique_worker_id = f"{worker_id}-{os.getpid()}-{uuid.uuid4().hex[:6]}"

    def _run() -> None:
        try:
            run_worker(worker_id=unique_worker_id, migrate=migrate)
        except Exception:  # noqa: BLE001 - a dead analyser must not kill the console
            logger.exception("in-process worker stopped on an error")
            return
        # Stopped on request: that is not a dead worker, so /healthz has
        # nothing to report for it any more.
        if _IN_PROCESS.get("thread") is threading.current_thread():
            _IN_PROCESS["thread"] = None

    thread = threading.Thread(target=_run, name="in-process-worker", daemon=True)
    _beat()
    _IN_PROCESS["thread"] = thread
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
        _beat()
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
        heartbeat = _Heartbeat(
            lambda job_id=job["id"]: queue.renew(job_id),
            max_runtime_s=getattr(settings, "job_max_runtime_s", None),
            label=str(job["id"]),
        )
        heartbeat.start()
        try:
            try:
                persisted = process_job(job, settings=settings, store=store)
            finally:
                heartbeat.stop()
            note = "; ".join(persisted.problems) or None
            # Compare-and-set on the lease: if this worker stalled past the
            # visibility timeout, the job was requeued (and maybe finished by
            # another worker); our late answer must not overwrite that.
            if queue.complete(job["id"], outcome=persisted.outcome, note=note):
                processed += 1
                logger.info(
                    "job %s %s in %.1fs -> %s",
                    job["id"],
                    persisted.outcome,
                    time.monotonic() - started,
                    persisted.bundle_id,
                )
                if persisted.outcome != "done":
                    store.audit(
                        action=f"job_{persisted.outcome}",
                        study_uid=job["study_uid"],
                        detail={"job_id": job["id"], "problems": persisted.problems},
                        success=False,
                    )
            else:
                _lease_lost(store, job, persisted.outcome)
        except Exception as exc:  # noqa: BLE001 - one bad study must not kill the worker
            logger.exception("job %s failed", job["id"])
            status = queue.fail(job["id"], f"{type(exc).__name__}: {exc}")
            if status == "lease_lost":
                _lease_lost(store, job, "failed")
            else:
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


class _Heartbeat:
    """Keeps the liveness beat and the job's lease fresh while one job runs."""

    def __init__(
        self,
        renew=None,
        interval_s: float = 15.0,
        *,
        max_runtime_s: float | None = None,
        label: str = "",
    ) -> None:
        self._stop = threading.Event()
        self._interval = interval_s
        self._renew = renew
        self._max_runtime_s = max_runtime_s
        self._label = label
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        started = time.monotonic()

        def _run() -> None:
            while not self._stop.wait(self._interval):
                if self._max_runtime_s is not None and time.monotonic() - started > self._max_runtime_s:
                    # A job this long is hung, not slow. Stop vouching for it:
                    # the lease runs out and the job is reclaimed (or failed on
                    # its last attempt), and /healthz reports the worker stale.
                    logger.warning(
                        "job %s has run past %.0fs; no longer renewing its lease",
                        self._label,
                        self._max_runtime_s,
                    )
                    return
                _beat()
                if self._renew is not None:
                    # Extend the job's lease so a long analysis is not reclaimed
                    # and run twice; a lost lease stays lost (renew is a CAS).
                    try:
                        self._renew()
                    except Exception:  # noqa: BLE001 - a missed renewal is retried next beat
                        logger.debug("lease renewal failed", exc_info=True)

        self._thread = threading.Thread(target=_run, name="worker-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def _lease_lost(store: Store, job: dict, outcome: str) -> None:
    logger.warning(
        "job %s: lease lost before it could be closed as %s; the newer state was kept",
        job["id"],
        outcome,
    )
    store.audit(
        action="job_lease_lost",
        study_uid=job["study_uid"],
        detail={"job_id": job["id"], "would_have_been": outcome},
        success=False,
    )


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
