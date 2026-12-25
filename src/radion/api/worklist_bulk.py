"""Bulk actions on the worklist, and the honest progress reading of them.

Four actions, each with a different promise, because "run on these 50" is really
four questions:

* ``analyse`` - queue an analysis unless the study already has one pending or
  running. Idempotent by construction: the decision lives in the queue's
  idempotency key, not in a second check that can drift from it.
* ``reanalyse`` - supersede a *pending* job with a fresh one. A running job is
  reported and left alone: killing it mid-analysis throws away the work and
  still leaves the study unread.
* ``retry`` - put a failed job back on the queue with its attempts reset.
* ``cancel`` - cancel pending jobs only, and say how many were already running.

The reading of progress makes the same distinction. A study is *finished* when
its job is done, failed, cancelled or superseded, or when the worklist has never
heard of the uid; it is not finished while a job is pending or running, and a
study known to the worklist but with no job at all is not finished either. That
way the bar cannot reach n/n while work is still in flight.

The batch caps at 500 uids. Doing more than that in one request hides which of
2000 studies went wrong, and the page is a screen of rows, not a PACS migration.

A study the database has never seen is reported per item: a bulk action must
never turn one bad uid into a 500 for the other 49.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from radion.service import analysis_job, enqueue_analysis
from radion.storage.db import JobQueue, Store

BULK_ACTIONS = ("analyse", "reanalyse", "retry", "cancel")
MAX_BATCH = 500

# Statuses that will not change again without a new action.
TERMINAL_STATUSES = ("done", "partial", "failed", "cancelled", "superseded")
# Statuses a study can be in that no job row will ever resolve.
UNRESOLVED_NO_JOB = "no_job"
UNKNOWN_STUDY = "unknown_study"


class BulkError(ValueError):
    """A request that cannot be served, with the HTTP status it deserves."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _study_uids(raw: Any) -> list[str]:
    """Normalise the several ways a client legitimately passes a list of uids.

    A JSON body sends a list; a query string sends commas or repeated params.
    Order is kept as given, duplicates are dropped: asking twice for one study
    is not two studies.
    """
    if raw is None:
        return []
    items: list[str] = []
    if isinstance(raw, str):
        items = raw.split(",")
    elif isinstance(raw, list | tuple):
        for entry in raw:
            items.extend(str(entry).split(","))
    else:
        raise BulkError("study_uids must be a list of study uids", 422)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        uid = str(item).strip()
        if uid and uid not in seen:
            seen.add(uid)
            out.append(uid)
    return out


def _checked_uids(raw: Any) -> list[str]:
    uids = _study_uids(raw)
    if not uids:
        raise BulkError("study_uids must hold at least one study uid", 422)
    if len(uids) > MAX_BATCH:
        raise BulkError(
            f"batch_too_large: at most {MAX_BATCH} study_uids per request (got {len(uids)})",
            400,
        )
    return uids


def _batch_id(action: str, study_uids: list[str]) -> str:
    """A stable id for one selection: re-posting the same batch reaches one record."""
    digest = hashlib.sha1("\n".join([action, *sorted(study_uids)]).encode("utf-8"))
    return f"{action}-{digest.hexdigest()[:16]}"


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def _latest_jobs(jobs: dict[str, list[dict]]) -> dict[str, dict]:
    """One job per study: the newest, which is the one that speaks for it now."""
    return {study_uid: rows[0] for study_uid, rows in jobs.items() if rows}


def run_bulk_action(store: Store, payload: dict) -> dict:
    """Apply one action to a selection and report what happened to every item."""
    action = str(payload.get("action") or "").strip().lower()
    if action not in BULK_ACTIONS:
        raise BulkError(f"action must be one of {', '.join(BULK_ACTIONS)}", 422)
    uids = _checked_uids(payload.get("study_uids"))

    known = store.existing_study_uids(uids)
    queue = JobQueue(store)
    latest = _latest_jobs(queue.jobs_for_studies(uids))
    results: list[dict] = []
    for uid in uids:
        if uid not in known:
            results.append(
                {
                    "study_uid": uid,
                    "outcome": UNKNOWN_STUDY,
                    "job_id": None,
                    "detail": "no such study in the worklist",
                }
            )
            continue
        current = latest.get(uid)
        results.append(_apply(store, queue, action, uid, current))

    batch_id = _batch_id(action, uids)
    summary: dict[str, int] = {}
    for item in results:
        summary[item["outcome"]] = summary.get(item["outcome"], 0) + 1
    store.save_bulk_batch(
        batch_id,
        {"action": action, "study_uids": uids, "summary": summary},
    )
    store.audit(
        action=f"worklist.{action}",
        detail={"batch_id": batch_id, "summary": summary},
        # One bad uid in a selection is a property of the batch, not a failure
        # of the action: the other items did happen.
        success=summary.get(UNKNOWN_STUDY, 0) == 0,
    )
    return {
        "batch_id": batch_id,
        "action": action,
        "requested": len(uids),
        "summary": summary,
        "results": results,
    }


def _apply(
    store: Store, queue: JobQueue, action: str, study_uid: str, current: dict | None
) -> dict:
    """One item of one action. ``current`` is the study's newest job, if any."""
    active = current["status"] if current and current["status"] in ("pending", "running") else None
    if action == "analyse":
        if active == "running":
            return _item(study_uid, "already_running", current["id"])
        if active == "pending":
            return _item(study_uid, "already_queued", current["id"])
        job_id = enqueue_analysis(store=store, study_uid=study_uid)
        if job_id is None:  # queued between our read and our write
            return _item(study_uid, "already_queued", None)
        return _item(study_uid, "queued", job_id)

    if action == "reanalyse":
        outcome = queue.supersede_pending(**analysis_job(study_uid))
        detail = None
        if outcome["outcome"] == "running":
            detail = "a job is already running; re-analysis did not disturb it"
        elif outcome["superseded"]:
            detail = "replaced a pending job"
        return _item(study_uid, outcome["outcome"], outcome["job_id"], detail)

    if action == "retry":
        outcome = queue.retry_failed(study_uid=study_uid)
        detail = None
        if outcome["outcome"] == "nothing_to_retry":
            detail = "no failed job to retry"
        elif outcome["outcome"] == "already_queued":
            detail = "a job is already pending or running"
        return _item(study_uid, outcome["outcome"], outcome["job_id"], detail)

    outcome = queue.cancel_pending_for_study(study_uid=study_uid)
    detail = None
    if outcome["cancelled"]:
        detail = f"cancelled {outcome['cancelled']} pending job(s)"
    if outcome["running"]:
        extra = f"{outcome['running']} already running; cancel does not stop work in flight"
        detail = f"{detail}; {extra}" if detail else extra
    elif outcome["outcome"] == "nothing_to_cancel":
        detail = "nothing pending to cancel"
    return _item(study_uid, outcome["outcome"], outcome["job_id"], detail)


def _item(study_uid: str, outcome: str, job_id: str | None, detail: str | None = None) -> dict:
    return {"study_uid": study_uid, "outcome": outcome, "job_id": job_id, "detail": detail}


def queue_snapshot(
    store: Store,
    *,
    batch_id: str | None = None,
    study_uids: Any = None,
    kind: str = "analyse",
) -> dict:
    """Per-status counts for a selection, plus every failure with its reason.

    The selection is either a batch id from a previous action, or the uids
    themselves (a page reloaded mid-run has the rows, not the batch).
    """
    action: str | None = None
    if batch_id:
        record = store.get_bulk_batch(batch_id)
        if record is None:
            raise BulkError("unknown batch", 404)
        uids = list(record.get("study_uids") or [])
        action = record.get("action")
    else:
        uids = _checked_uids(study_uids)

    known = store.existing_study_uids(uids)
    latest = _latest_jobs(JobQueue(store).jobs_for_studies(uids, kind=kind))

    counts: dict[str, int] = {}
    studies: list[dict] = []
    failed: list[dict] = []
    for uid in uids:
        if uid not in known:
            entry = {
                "study_uid": uid,
                "status": UNKNOWN_STUDY,
                "job_id": None,
                "attempts": None,
                "max_attempts": None,
                "reason": "no such study in the worklist",
                "updated_at": None,
            }
        elif uid not in latest:
            entry = {
                "study_uid": uid,
                "status": UNRESOLVED_NO_JOB,
                "job_id": None,
                "attempts": None,
                "max_attempts": None,
                "reason": None,
                "updated_at": None,
            }
        else:
            job = latest[uid]
            entry = {
                "study_uid": uid,
                "status": job["status"],
                "job_id": job["id"],
                "attempts": job["attempts"],
                "max_attempts": job["max_attempts"],
                "reason": job.get("last_error") if job["status"] in ("failed", "partial") else None,
                "updated_at": _iso(job.get("updated_at")),
            }
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        studies.append(entry)
        if entry["status"] == "failed":
            failed.append(
                {
                    "study_uid": uid,
                    "job_id": entry["job_id"],
                    "reason": entry["reason"] or "failed without a recorded reason",
                    "attempts": entry["attempts"],
                    "max_attempts": entry["max_attempts"],
                }
            )

    finished = sum(counts.get(status, 0) for status in (*TERMINAL_STATUSES, UNKNOWN_STUDY))
    total = len(uids)
    return {
        "batch_id": batch_id,
        "action": action,
        "total": total,
        "counts": counts,
        "progress": {
            "finished": finished,
            "total": total,
            "percent": round(100 * finished / total) if total else 0,
        },
        "failed": failed,
        "studies": studies,
    }
