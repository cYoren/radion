"""Worklist bulk actions: select fifty, act, and read the queue honestly.

These run against a real Postgres queue, because the promises here are queue
semantics: analyse is idempotent, re-analyse supersedes a *pending* job only,
retry re-enqueues a failed one, cancel never kills work in flight, and a uid the
worklist has never seen is reported as one line rather than a 500 for the batch.

The studies are registered straight through ``Store.upsert_study``: bulk actions
are about the queue and the worklist row, not about DICOM.
"""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import text

from radion.api.worklist_bulk import MAX_BATCH, BulkError, queue_snapshot, run_bulk_action
from radion.storage.db import JobQueue, Store

BATCH = 50


@pytest.fixture(scope="session")
def bulk_db_url() -> str:
    """The scratch database this worktree owns.

    conftest's ``store`` excludes any database whose name lacks "test"; this
    worktree runs on its own named database instead, so the opt-in is the
    environment variable rather than a name check.
    """
    url = os.environ.get("RADION_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set RADION_TEST_DATABASE_URL to a scratch Postgres to run the bulk tests")
    return url


@pytest.fixture
def store(bulk_db_url: str) -> Store:
    store = Store(bulk_db_url)
    if not store.healthy():
        pytest.skip(f"postgres not reachable at {bulk_db_url.split('@')[-1]}")
    store.migrate()
    return store


@pytest.fixture
def queue(store: Store) -> JobQueue:
    return JobQueue(store, worker_id="pytest-bulk")


def _register(store: Store, count: int) -> list[str]:
    uids: list[str] = []
    for _ in range(count):
        uid = f"1.3.6.1.4.1.99999.{uuid.uuid4().hex}"
        store.upsert_study(
            {
                "study_uid": uid,
                "study_date": None,
                "description": "bulk test",
                "modality": "CT",
                "body_region": "chest",
                "primary_series_uid": None,
                "classification": "{}",
                "series": "[]",
            }
        )
        uids.append(uid)
    return uids


def _set_running(store: Store, job_id: str) -> None:
    """Claim-like state without claiming a neighbour's job."""
    with store.conn() as connection:
        connection.execute(
            text(
                """UPDATE jobs SET status = 'running', attempts = attempts + 1,
                                  locked_at = now(), locked_by = 'pytest-bulk'
                   WHERE id = :id"""
            ),
            {"id": job_id},
        )


def _hold(store: Store, queue: JobQueue, job_id: str) -> None:
    """Put a job in this worker's hands, as a claim would."""
    with store.conn() as connection:
        connection.execute(
            text(
                """UPDATE jobs SET status = 'running', locked_by = :worker, locked_at = now()
                   WHERE id = :id"""
            ),
            {"id": job_id, "worker": queue.worker_id},
        )


def _fail(store: Store, queue: JobQueue, job_id: str, reason: str) -> None:
    """Exhaust the attempts, then fail: the honest way to reach a failed job."""
    with store.conn() as connection:
        connection.execute(
            text(
                """UPDATE jobs SET attempts = max_attempts, status = 'running',
                                  locked_by = :worker, locked_at = now()
                   WHERE id = :id"""
            ),
            {"id": job_id, "worker": queue.worker_id},
        )
    assert queue.fail(job_id, reason) == "failed"


def _statuses(store: Store, uids: list[str]) -> dict[str, int]:
    with store.conn() as connection:
        rows = connection.execute(
            text(
                """SELECT status, count(*) AS n FROM jobs
                   WHERE kind = 'analyse' AND study_uid = ANY(:uids)
                   GROUP BY status"""
            ),
            {"uids": uids},
        ).all()
        return {str(status): int(count) for status, count in rows}


def test_analyse_fifty_and_read_the_whole_batch_through_to_fifty_of_fifty(
    store: Store, queue: JobQueue
) -> None:
    uids = _register(store, BATCH)

    result = run_bulk_action(store, {"study_uids": uids, "action": "analyse"})
    assert result["requested"] == BATCH
    assert result["summary"] == {"queued": BATCH}
    assert _statuses(store, uids) == {"pending": BATCH}

    # Nothing is finished yet: a queued job is not progress.
    queued = queue_snapshot(store, batch_id=result["batch_id"])
    assert queued["action"] == "analyse"
    assert queued["total"] == BATCH
    assert queued["counts"] == {"pending": BATCH}
    assert queued["progress"] == {"finished": 0, "total": BATCH, "percent": 0}

    job_ids = [item["job_id"] for item in result["results"]]
    for job_id in job_ids[:45]:
        _hold(store, queue, job_id)
        assert queue.complete(job_id)
    reason = "the source study is not reachable from this workstation"
    for job_id in job_ids[45:]:
        _fail(store, queue, job_id, reason)

    done = queue_snapshot(store, study_uids=uids)
    assert done["counts"] == {"done": 45, "failed": 5}
    assert done["progress"] == {"finished": BATCH, "total": BATCH, "percent": 100}
    # Every failure is listed with the reason it failed, not just a count.
    assert len(done["failed"]) == 5
    assert {item["reason"] for item in done["failed"]} == {reason}
    assert {item["study_uid"] for item in done["failed"]} == set(uids[45:])


def test_analyse_is_idempotent_for_a_pending_or_running_job(store: Store, queue: JobQueue) -> None:
    uids = _register(store, 3)
    first = run_bulk_action(store, {"study_uids": uids, "action": "analyse"})
    assert first["summary"] == {"queued": 3}

    again = run_bulk_action(store, {"study_uids": uids, "action": "analyse"})
    assert again["summary"] == {"already_queued": 3}
    assert _statuses(store, uids) == {"pending": 3}

    _set_running(store, first["results"][0]["job_id"])
    running = run_bulk_action(store, {"study_uids": uids, "action": "analyse"})
    assert running["summary"] == {"already_queued": 2, "already_running": 1}
    assert _statuses(store, uids) == {"pending": 2, "running": 1}


def test_reanalyse_supersedes_a_pending_job_and_leaves_the_running_one(
    store: Store, queue: JobQueue
) -> None:
    uids = _register(store, 3)
    first = run_bulk_action(store, {"study_uids": uids, "action": "analyse"})
    running_id = first["results"][0]["job_id"]
    _set_running(store, running_id)

    again = run_bulk_action(store, {"study_uids": uids, "action": "reanalyse"})
    assert again["summary"] == {"queued": 2, "running": 1}
    # The two pending jobs were replaced, not duplicated, and the running job is
    # still the same job in the same state.
    assert _statuses(store, uids) == {"superseded": 2, "running": 1, "pending": 2}
    item = next(entry for entry in again["results"] if entry["study_uid"] == uids[0])
    assert item["job_id"] == running_id
    assert "did not disturb it" in item["detail"]
    replaced = next(entry for entry in again["results"] if entry["study_uid"] == uids[1])
    assert replaced["job_id"] not in {r["job_id"] for r in first["results"]}


def test_retry_re_enqueues_a_failed_job_once(store: Store, queue: JobQueue) -> None:
    uids = _register(store, 1)
    queued = run_bulk_action(store, {"study_uids": uids, "action": "analyse"})
    _fail(store, queue, queued["results"][0]["job_id"], "phantom series is corrupt")

    retried = run_bulk_action(store, {"study_uids": uids, "action": "retry"})
    assert retried["summary"] == {"requeued": 1}
    assert _statuses(store, uids) == {"pending": 1}
    with store.conn() as connection:
        attempts = connection.execute(
            text("SELECT attempts FROM jobs WHERE study_uid = :uid"), {"uid": uids[0]}
        ).scalar()
    assert attempts == 0, "a retry starts with a full set of attempts again"

    # Nothing failed any more, so a second retry has nothing to do and says so.
    nothing = run_bulk_action(store, {"study_uids": uids, "action": "retry"})
    assert nothing["summary"] == {"nothing_to_retry": 1}


def test_cancel_removes_pending_jobs_and_reports_what_was_running(
    store: Store, queue: JobQueue
) -> None:
    uids = _register(store, 3)
    queued = run_bulk_action(store, {"study_uids": uids, "action": "analyse"})
    running_id = queued["results"][0]["job_id"]
    _set_running(store, running_id)

    cancelled = run_bulk_action(store, {"study_uids": uids, "action": "cancel"})
    assert cancelled["summary"] == {"cancelled": 2, "running": 1}
    assert _statuses(store, uids) == {"cancelled": 2, "running": 1}
    with store.conn() as connection:
        still_running = connection.execute(
            text("SELECT status FROM jobs WHERE id = :id"), {"id": running_id}
        ).scalar()
    assert still_running == "running", "cancel must not kill work in flight"

    snapshot = queue_snapshot(store, study_uids=uids)
    assert snapshot["counts"] == {"cancelled": 2, "running": 1}
    assert snapshot["progress"]["finished"] == 2


def test_an_unknown_study_is_one_line_not_a_failed_batch(store: Store) -> None:
    uids = _register(store, 2)
    ghost = f"1.3.6.1.4.1.99999.{uuid.uuid4().hex}"

    result = run_bulk_action(store, {"study_uids": [*uids, ghost], "action": "analyse"})
    assert result["summary"] == {"queued": 2, "unknown_study": 1}
    item = next(entry for entry in result["results"] if entry["study_uid"] == ghost)
    assert item["detail"] == "no such study in the worklist"

    snapshot = queue_snapshot(store, study_uids=[*uids, ghost])
    assert snapshot["counts"]["unknown_study"] == 1
    assert snapshot["counts"]["pending"] == 2


def test_a_batch_is_capped_and_a_bad_action_is_named(store: Store) -> None:
    too_many = [f"1.2.3.{index}" for index in range(MAX_BATCH + 1)]
    with pytest.raises(BulkError) as capped:
        run_bulk_action(store, {"study_uids": too_many, "action": "analyse"})
    assert capped.value.status_code == 400
    assert str(capped.value).startswith("batch_too_large:")

    with pytest.raises(BulkError) as bad_action:
        run_bulk_action(store, {"study_uids": ["1.2.3"], "action": "delete"})
    assert bad_action.value.status_code == 422

    with pytest.raises(BulkError):
        run_bulk_action(store, {"study_uids": [], "action": "analyse"})


def test_the_http_routes_take_a_selection_and_answer_progress(
    monkeypatch: pytest.MonkeyPatch, bulk_db_url: str, tmp_path
) -> None:
    from fastapi.testclient import TestClient

    from radion.config import reset_settings_cache

    monkeypatch.setenv("RADION_DATABASE_URL", bulk_db_url)
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(tmp_path))
    monkeypatch.setenv("RADION_API_KEY", "test-key")
    monkeypatch.delenv("RADION_CONSOLE_PASSWORD", raising=False)
    monkeypatch.setenv("RADION_ORTHANC_URL", "http://archive.invalid")
    monkeypatch.setenv("RADION_DICOMWEB_URL", "http://127.0.0.1:9/dicom-web")
    reset_settings_cache()

    if not Store(bulk_db_url).healthy():
        pytest.skip(f"postgres not reachable at {bulk_db_url.split('@')[-1]}")

    from radion.api.app import create_app

    try:
        with TestClient(create_app()) as client:
            store = Store(bulk_db_url)
            store.migrate()
            uids = _register(store, 3)

            assert (
                TestClient(client.app)
                .post("/api/v1/worklist/actions", json={"study_uids": uids, "action": "analyse"})
                .status_code
                == 401
            )

            response = client.post(
                "/api/v1/worklist/actions",
                json={"study_uids": uids, "action": "analyse"},
                headers={"X-API-Key": "test-key"},
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["summary"] == {"queued": 3}

            queue_response = client.get(
                "/api/v1/worklist/queue",
                params={"batch_id": body["batch_id"]},
                headers={"X-API-Key": "test-key"},
            )
            assert queue_response.status_code == 200, queue_response.text
            assert queue_response.json()["progress"]["total"] == 3
            assert queue_response.json()["counts"]["pending"] == 3

            # The page polls the console route, which a browser can reach without
            # an API key: same payloads, console credential instead.
            console_response = client.get(
                "/ui/worklist/queue", params={"study_uids": ",".join(uids)}
            )
            assert console_response.status_code == 200, console_response.text
            assert console_response.json()["total"] == 3

            oversized = client.post(
                "/api/v1/worklist/actions",
                json={
                    "study_uids": [f"1.2.3.{n}" for n in range(MAX_BATCH + 1)],
                    "action": "analyse",
                },
                headers={"X-API-Key": "test-key"},
            )
            assert oversized.status_code == 400
            assert oversized.json()["detail"].startswith("batch_too_large:")
    finally:
        reset_settings_cache()
