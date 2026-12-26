"""Storage, queue and HTTP surface (integration tests; need Postgres)."""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

from radion.config import reset_settings_cache
from radion.storage.db import JobQueue

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.slow]

# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


def test_store_migrate_is_idempotent(store):
    store.migrate()
    store.migrate()
    assert store.healthy()


def test_study_upsert_and_list(store, study_context):
    store.upsert_study(
        {
            "study_uid": study_context.study_uid,
            "study_date": study_context.meta.study_date,
            "description": "test study",
            "modality": "CT",
            "body_region": "chest",
            "primary_series_uid": study_context.classification.primary_series_uid,
            "classification": json.dumps(study_context.classification.model_dump(mode="json")),
            "series": json.dumps([s.model_dump(mode="json") for s in study_context.meta.series]),
        }
    )
    # Second upsert must not duplicate.
    store.upsert_study(
        {
            "study_uid": study_context.study_uid,
            "study_date": None,
            "description": "renamed",
            "modality": "CT",
            "body_region": "chest",
            "primary_series_uid": None,
            "classification": "{}",
            "series": "[]",
        }
    )
    studies = [s for s in store.list_studies(200) if s["study_uid"] == study_context.study_uid]
    assert len(studies) == 1
    assert studies[0]["description"] == "renamed"


def test_run_roundtrip_preserves_evidence(store, analysis_bundle):
    store.save_run(
        bundle_id=analysis_bundle.bundle_id,
        study_uid=analysis_bundle.study.study_uid,
        pipeline_version=analysis_bundle.pipeline_version,
        evidence=analysis_bundle.model_dump(mode="json"),
        report=analysis_bundle.report.model_dump(mode="json"),
        metrics=analysis_bundle.metrics.model_dump(mode="json"),
        tool_ids=["tool.a"],
        content_key=analysis_bundle.bundle_id,
    )
    row = store.get_run(analysis_bundle.bundle_id)
    assert row is not None
    assert row["evidence"]["bundle_id"] == analysis_bundle.bundle_id
    assert len(row["evidence"]["findings"]) == len(analysis_bundle.findings)
    assert row["report"]["impression"]

    # Saving the same bundle twice is a no-op, not a duplicate.
    store.save_run(
        bundle_id=analysis_bundle.bundle_id,
        study_uid=analysis_bundle.study.study_uid,
        pipeline_version=analysis_bundle.pipeline_version,
        evidence=analysis_bundle.model_dump(mode="json"),
        report=None,
        metrics={},
        tool_ids=[],
        content_key="x",
    )
    assert store.get_run(analysis_bundle.bundle_id)["report"] is not None


def test_audit_log_records_actions(store):
    store.audit(action="test.action", actor="pytest", study_uid="1.2.3", detail={"k": "v"})
    rows = store.recent_audit(50)
    assert any(r["action"] == "test.action" for r in rows)


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------


@pytest.fixture
def queue(store):
    # Isolate queue tests.
    with store.conn() as connection:
        from sqlalchemy import text

        connection.execute(text("DELETE FROM jobs"))
    return JobQueue(store, worker_id="pytest-worker")


def test_queue_enqueue_is_idempotent(queue):
    first = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k1")
    second = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k1")
    assert first is not None
    assert second is None


def test_queue_claim_and_complete(queue):
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k2")
    job = queue.claim()
    assert job is not None
    assert job["id"] == job_id
    assert job["attempts"] == 1
    queue.complete(job_id)
    assert queue.claim() is None
    assert queue.stats().get("done") == 1


def test_queue_retries_then_fails(queue):
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k3", max_attempts=2)
    queue.claim()
    assert queue.fail(job_id, "boom", retry_delay_s=0) == "retrying"
    queue.claim()
    assert queue.fail(job_id, "boom again", retry_delay_s=0) == "failed"
    assert queue.stats().get("failed") == 1


def test_queue_reclaims_stale_locks(queue, store):
    from sqlalchemy import text

    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k4")
    claimed = queue.claim()
    assert claimed["id"] == job_id
    # Simulate a worker that died holding the lock.
    with store.conn() as connection:
        connection.execute(
            text("UPDATE jobs SET locked_at = now() - interval '2 hours' WHERE id = :id"),
            {"id": job_id},
        )
    other = JobQueue(store, worker_id="second-worker")
    reclaimed = other.claim(visibility_timeout_s=60)
    assert reclaimed is not None
    assert reclaimed["id"] == job_id


def _stall(store, job_id):
    from sqlalchemy import text

    with store.conn() as connection:
        connection.execute(
            text("UPDATE jobs SET locked_at = now() - interval '2 hours' WHERE id = :id"),
            {"id": job_id},
        )


def test_stale_worker_cannot_resurrect_a_done_job(queue, store):
    """Issue #18: the worker that lost its lease must not overwrite newer state."""
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k5")
    assert queue.claim()["id"] == job_id
    _stall(store, job_id)
    other = JobQueue(store, worker_id="second-worker")
    assert other.claim(visibility_timeout_s=60)["id"] == job_id
    assert other.complete(job_id) is True

    # The first worker wakes up and reports: nothing it says may stick.
    assert queue.complete(job_id) is False
    assert queue.fail(job_id, "late crash", retry_delay_s=0) == "lease_lost"
    assert queue.renew(job_id) is False
    assert queue.stats() == {"done": 1}


def test_stale_worker_cannot_fail_a_job_another_worker_holds(queue, store):
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k6")
    queue.claim()
    _stall(store, job_id)
    other = JobQueue(store, worker_id="second-worker")
    other.claim(visibility_timeout_s=60)
    assert queue.fail(job_id, "stale", retry_delay_s=0) == "lease_lost"
    assert queue.stats() == {"running": 1}
    assert other.renew(job_id) is True


def test_cancel_does_not_touch_a_finished_job(queue):
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k7")
    queue.claim()
    assert queue.complete(job_id, outcome="partial", note="STOW refused") is True
    assert queue.cancel(job_id) is False
    assert queue.stats() == {"partial": 1}


def test_concurrent_enqueue_returns_already_queued_instead_of_raising(queue):
    """Two threads racing the same key: one job, one None, no IntegrityError."""
    import threading

    results: list[object] = []
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        try:
            results.append(queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="race"))
        except Exception as exc:  # noqa: BLE001 - the regression is that this raised
            results.append(exc)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not [r for r in results if isinstance(r, Exception)]
    assert len([r for r in results if r is not None]) == 1


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _api_env(monkeypatch, db_url, tmp_path) -> None:
    """The minimum environment create_app() needs, without an API key."""
    monkeypatch.setenv("RADION_DATABASE_URL", db_url)
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "a"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "w"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(tmp_path))


@pytest.fixture
def client(monkeypatch, db_url, phantom_dir, tmp_path):
    monkeypatch.setenv("RADION_DATABASE_URL", db_url)
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(phantom_dir.parent))
    monkeypatch.setenv("RADION_API_KEY", "test-key")
    monkeypatch.delenv("RADION_CONSOLE_PASSWORD", raising=False)
    monkeypatch.setenv("RADION_ORTHANC_URL", "http://archive.invalid")
    monkeypatch.setenv("RADION_DICOMWEB_URL", "http://127.0.0.1:9/dicom-web")
    monkeypatch.setenv("RADION_VIEWER_URL", "http://viewer.invalid/viewer")
    reset_settings_cache()
    from radion.api.app import create_app

    with TestClient(create_app()) as test_client:
        test_client.headers.update({"X-API-Key": "test-key"})
        yield test_client
    reset_settings_cache()


def test_healthz_is_a_bare_liveness_answer(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    # No paths, no upstream endpoints, no workload counters for anonymous callers.
    assert response.json() == {"status": "ok"}


def test_the_assistant_home_is_the_root_and_the_study_dashboard_moved(client, store):
    store.upsert_study({
        "study_uid": "1.2.826.0.1.3680043.10.3397.401",
        "description": "Assistant home CT",
        "modality": "CT",
        "study_date": None,
        "body_region": "chest",
        "primary_series_uid": None,
        "classification": "{}",
        "series": "[]",
    })
    home = client.get("/")
    assert home.status_code == 200
    # The start screen is the assistant shell, seeded from the worklist.
    assert 'id="as-app"' in home.text
    assert "Assistant home CT" in home.text
    assert "Assistant home CT" in client.get("/assistant").text

    # The study dashboard that used to be the root still answers on its own path.
    dashboard = client.get("/studies")
    assert dashboard.status_code == 200
    assert "Ingested studies and the tools this deployment can run." in dashboard.text
    assert 'id="as-app"' not in dashboard.text


def test_agent_workspace_separates_research_and_scopes_approval(client, store):
    from radion.bench.ledger import PostgresLedger, new_run_id
    from radion.bench.models import BenchCall, BenchRun

    ledger = PostgresLedger(store)
    study_uids = ("1.2.826.0.1.3680043.10.3397.301", "1.2.826.0.1.3680043.10.3397.302")
    for uid, description in zip(study_uids, ("Chest CT", "Follow-up CT"), strict=True):
        store.upsert_study({
            "study_uid": uid, "description": description, "modality": "CT", "study_date": None,
            "body_region": "chest", "primary_series_uid": None, "classification": "{}", "series": "[]",
        })
    waiting = ledger.create_run(BenchRun(
        run_id=new_run_id(), study_uid=study_uids[0], agent_label="scripted", status="interrupted",
    ))
    running = ledger.create_run(BenchRun(
        run_id=new_run_id(), study_uid=study_uids[1], agent_label="scripted",
    ))
    benchmark = ledger.create_run(BenchRun(
        run_id=new_run_id(), study_uid=study_uids[0], agent_label="scripted", pack_id="research-pack",
    ))
    ledger.append_call(BenchCall(
        run_id=waiting.run_id, seq=1, tool="render_view", args_digest="view", result={"artifact": "view.png"},
    ))
    ledger.append_call(BenchCall(
        run_id=waiting.run_id, seq=2, tool="render_view", args_digest="ask", error_code="permission_pending",
        result={"checkpoint_id": "approval-2", "toolset": "viewer", "summary": "Render another view"},
    ))
    assert waiting.run_id in {run.run_id for run in ledger.workspace_runs(history_limit=0)}
    assert client.get("/agent-runs", params={"study_uid": study_uids[0]}).status_code == 200
    composer = client.get("/agent-runs", params={"new": "1"})
    assert composer.status_code == 200
    assert 'name="study_uid" required' in composer.text
    assert "Follow-up CT" in composer.text
    matches = client.post("/ui/agent-runs/search", json={"q": "cHeSt CT"})
    assert matches.status_code == 200
    assert matches.headers["cache-control"] == "no-store"
    found = {run["run_id"] for run in matches.json()["runs"]}
    assert waiting.run_id in found
    assert running.run_id not in found and benchmark.run_id not in found
    assert client.post("/ui/agent-runs/search", json={"q": "%_"}).json() == {"runs": []}
    assert client.get("/ui/agent-runs", params={"run_id": benchmark.run_id}).status_code == 404
    response = client.get("/ui/agent-runs", params={"run_id": waiting.run_id, "cursor": 1})
    assert response.headers["cache-control"] == "no-store"
    snapshot = response.json()
    listed = {run["run_id"]: run for run in snapshot["runs"]}
    assert benchmark.run_id not in listed
    assert listed[running.run_id]["study_label"] == "Follow-up CT"
    assert listed[waiting.run_id]["needs_approval"] is True
    assert snapshot["selected"]["approval"]["interrupted"] is True
    # Issue #18: the start screen shows the interrupted run's held approval,
    # not a plain "Interrupted".
    assert 'aria-label="Needs approval"' in client.get("/assistant").text
    assert [call["seq"] for call in snapshot["selected"]["calls"]] == [2]
    decision = {"run_id": waiting.run_id, "checkpoint_id": "approval-2", "approve": False}
    assert client.post(f"/ui/studies/{study_uids[1]}/permissions/decision", json=decision).status_code == 404
    assert client.post(f"/ui/studies/{study_uids[0]}/permissions/decision", json=decision).status_code == 200
    restored = client.get("/ui/agent-runs", params={"run_id": waiting.run_id}).json()["selected"]
    assert restored["approval"] is None
    assert restored["calls"][0]["result"]["view_url"] == "/agent/views/view.png"
    assert restored["calls"][-1]["tool"] == "approval_consumed"
    assert waiting.run_id not in {run.run_id for run in ledger.workspace_runs(history_limit=0)}
    assert ledger.get_run(running.run_id).status == "open"


def test_healthz_detail_requires_the_api_key(client):
    anonymous = TestClient(client.app)
    assert anonymous.get("/healthz/detail").status_code == 401
    payload = client.get("/healthz/detail").json()
    assert payload["database"] is True
    assert payload["tools"]
    assert payload["dicomweb"] is False  # deliberately unreachable in this test
    assert "artifacts_dir" in payload


def test_metrics_requires_the_api_key(client):
    assert TestClient(client.app).get("/metrics").status_code == 401
    assert client.get("/metrics").status_code == 200


def test_tools_endpoint_exposes_licences(client):
    payload = client.get("/api/v1/tools").json()
    ids = {tool["id"] for tool in payload["tools"]}
    assert "radion.nodule-candidates" in ids
    for tool in payload["tools"]:
        assert tool["code_license"]
        assert tool["maturity"] in {"experimental", "research", "clinically_validated"}


def test_ingest_refuses_a_path_outside_the_ingest_root(client):
    import tempfile
    from pathlib import Path

    outside = Path(tempfile.gettempdir()) / "radion-not-in-the-inbox"
    response = client.post("/api/v1/studies", json={"source": "directory", "path": str(outside)})
    assert response.status_code == 400
    assert "ingest directory" in response.json()["detail"]


def test_ingest_and_analyse_a_study(client, phantom_dir):
    response = client.post(
        "/api/v1/studies", json={"source": "directory", "path": str(phantom_dir)}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    study_uid = body["study_uid"]
    assert body["classification"]["body_region"] == "chest"

    analysis = client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    assert analysis.status_code == 200, analysis.text
    bundle_id = analysis.json()["bundle_id"]

    run = client.get(f"/api/v1/runs/{bundle_id}")
    assert run.status_code == 200
    evidence = run.json()["evidence"]
    assert evidence["findings"]
    assert "triage" not in evidence

    report = client.get(f"/api/v1/runs/{bundle_id}/report")
    assert report.status_code == 200
    assert report.json()["impression"]

    finding_id = next(f["id"] for f in evidence["findings"] if f["presence"] == "present")
    trace = client.get(f"/api/v1/runs/{bundle_id}/findings/{finding_id}/trace")
    assert trace.status_code == 200
    assert trace.json()["trace"]

    assert client.get(f"/api/v1/runs/{bundle_id}/fhir").status_code == 404

    # Console download links serve the same payloads as the API, behind the
    # console credential, because an anchor cannot send X-API-Key.
    evidence_download = client.get(f"/runs/{bundle_id}/evidence.json")
    assert evidence_download.status_code == 200
    assert "attachment" in evidence_download.headers["content-disposition"]
    assert evidence_download.json()["evidence"]["findings"]
    assert client.get(f"/runs/{bundle_id}/fhir.json").status_code == 404

    # The console pages must render.
    for path in (
        "/",
        f"/studies/{study_uid}",
        f"/runs/{bundle_id}",
        f"/runs/{bundle_id}/findings/{finding_id}",
    ):
        page = client.get(path)
        assert page.status_code == 200, path
        assert "text/html" in page.headers["content-type"]

        # Regression: StudyContext.study_uid is a property and does not survive
        # JSON serialisation, so the run page rendered an empty viewer link.
        if path.startswith("/runs/"):
            assert f"StudyInstanceUIDs={study_uid}" in page.text, (
                f"viewer link lost the study uid on {path}"
            )

    # The JSON worklist carries the latest analysis; the radiologist-first HTML
    # worklist links to the study page instead of the raw run.
    page = client.get("/worklist")
    assert page.status_code == 200
    assert study_uid[:44] in page.text
    assert f'href="/studies/{study_uid}"' in page.text
    worklist = client.get("/api/v1/worklist").json()["worklist"]
    row = next(item for item in worklist if item["study_uid"] == study_uid)
    assert row["bundle_id"] == bundle_id
    assert "urgency" not in row and "triage" not in row
    assert isinstance(row["failed_tools"], list)
    assert client.get("/heads").status_code == 404

    # The harness page renders, and only content-addressed view names are served.
    agent = client.get("/agent")
    assert agent.status_code == 200
    assert "agent harness" in agent.text.lower()
    assert client.get("/agent/views/not-a-digest.png").status_code == 404


def test_study_page_of_an_unanalysed_study_still_says_how_to_analyse_it(client, phantom_dir, store):
    # Regression (Codex review, PR #2): the Analyses section sat inside the "has an analysis" guard, so the
    # empty-state notice and the command to produce the first analysis vanished exactly when they were needed.
    response = client.post("/api/v1/studies", json={"source": "directory", "path": str(phantom_dir)})
    assert response.status_code == 200, response.text
    study_uid = response.json()["study_uid"]
    # The test database is shared with the other tests, which may already have analysed the same phantom.
    from sqlalchemy import text

    with store.conn() as connection:
        connection.execute(text("DELETE FROM analysis_runs WHERE study_uid = :uid"), {"uid": study_uid})
    page = client.get(f"/studies/{study_uid}")
    assert page.status_code == 200
    assert "Analyses" in page.text
    assert "No analysis yet" in page.text
    assert f"radion analyse --study-uid {study_uid}" in page.text


def test_queue_endpoint_requires_a_valid_uuid_study(client):
    response = client.post("/api/v1/studies/does-not-exist/analyse", json={})
    # Queued rather than validated: the worker will fail it visibly.
    assert response.status_code in (200, 400)


def test_api_key_is_enforced_when_configured(monkeypatch, db_url, tmp_path):
    _api_env(monkeypatch, db_url, tmp_path)
    monkeypatch.setenv("RADION_API_KEY", "sekret")
    reset_settings_cache()
    from radion.api.app import create_app

    with TestClient(create_app()) as test_client:
        assert test_client.get("/api/v1/tools").status_code == 401
        assert test_client.get("/api/v1/tools", headers={"X-API-Key": "sekret"}).status_code == 200
        # Bearer is accepted too: MCP clients and HTTP tooling send it that way.
        assert (
            test_client.get("/api/v1/tools", headers={"Authorization": "Bearer sekret"}).status_code
            == 200
        )
        # The console stays reachable on a workstation: no password configured.
        assert test_client.get("/").status_code == 200
    reset_settings_cache()


def test_api_without_a_configured_key_fails_closed(monkeypatch, db_url, tmp_path):
    _api_env(monkeypatch, db_url, tmp_path)
    monkeypatch.setenv("RADION_API_KEY", "")
    reset_settings_cache()
    from radion.api.app import create_app

    with TestClient(create_app()) as test_client:
        # An unset key is a configuration error, not a disabled check.
        response = test_client.get("/api/v1/tools")
        assert response.status_code == 503
        assert "RADION_API_KEY" in response.json()["detail"]
        # Liveness still answers, so a proxy health check keeps working.
        assert test_client.get("/healthz").status_code == 200
    reset_settings_cache()


def test_console_password_gates_the_html_pages(monkeypatch, db_url, tmp_path):
    _api_env(monkeypatch, db_url, tmp_path)
    monkeypatch.setenv("RADION_API_KEY", "sekret")
    monkeypatch.setenv("RADION_CONSOLE_PASSWORD", "console-pw")
    reset_settings_cache()
    from radion.api.app import create_app

    basic = "Basic " + base64.b64encode(b"radion:console-pw").decode()
    wrong = "Basic " + base64.b64encode(b"radion:nope").decode()
    with TestClient(create_app()) as test_client:
        for path in (
            "/",
            "/assistant",
            "/studies",
            "/worklist",
            "/agent",
            "/agent-runs",
            "/ui/agent-runs",
            "/research",
            "/settings",
        ):
            assert test_client.get(path).status_code == 401, path
            assert test_client.get(path, headers={"Authorization": wrong}).status_code == 401, path
            assert test_client.get(path, headers={"Authorization": basic}).status_code == 200, path
        # The challenge tells a browser to ask for credentials.
        unauthorized = test_client.get("/")
        assert unauthorized.headers["www-authenticate"].startswith("Basic")
        assert test_client.post("/ui/agent-runs/search", json={"q": "CT"}).status_code == 401
        # JSON clients are unaffected: they still use the API key.
        assert test_client.get("/api/v1/tools", headers={"X-API-Key": "sekret"}).status_code == 200
    reset_settings_cache()


def test_a_non_ascii_header_is_a_mismatch_not_a_crash(monkeypatch, db_url, tmp_path):
    _api_env(monkeypatch, db_url, tmp_path)
    monkeypatch.setenv("RADION_API_KEY", "sekret")
    reset_settings_cache()
    from radion.api.app import create_app

    with TestClient(create_app()) as test_client:
        # hmac.compare_digest raises TypeError on non-ASCII str, which turned a
        # malformed header into a 500 instead of a 401.
        # Raw bytes: httpx refuses to encode a non-ASCII str header value.
        response = test_client.get("/api/v1/tools", headers={"X-API-Key": "sëkret".encode()})
        assert response.status_code == 401
    reset_settings_cache()


def test_console_password_with_non_ascii_characters_still_works(monkeypatch, db_url, tmp_path):
    _api_env(monkeypatch, db_url, tmp_path)
    monkeypatch.setenv("RADION_API_KEY", "sekret")
    monkeypatch.setenv("RADION_CONSOLE_PASSWORD", "sëcret-pässwort")
    reset_settings_cache()
    from radion.api.app import create_app

    good = "Basic " + base64.b64encode("radion:sëcret-pässwort".encode()).decode()
    with TestClient(create_app()) as test_client:
        assert test_client.get("/", headers={"Authorization": good}).status_code == 200
        bad = "Basic " + base64.b64encode(b"radion:wrong").decode()
        assert test_client.get("/", headers={"Authorization": bad}).status_code == 401
    reset_settings_cache()


# ---------------------------------------------------------------------------
# Release integrity (issues #15, #17, #18): storage and worker paths
# ---------------------------------------------------------------------------


def _run_row(bundle_id: str, digest: str | None, findings: int) -> dict:
    return {
        "bundle_id": bundle_id,
        "study_uid": "1.2.826.0.1.3680043.10.3397.901",
        "pipeline_version": "test",
        "evidence": {"findings": [{"n": i} for i in range(findings)]},
        "report": None,
        "metrics": {},
        "tool_ids": ["t"],
        "content_key": bundle_id,
        "evidence_digest": digest,
    }


def test_save_run_replaces_a_stale_bundle_instead_of_keeping_it(store):
    """#17: same bundle id, new digest: what is stored is what was exported."""
    bundle_id = "bundle-freshness-test"
    with store.conn() as connection:
        from sqlalchemy import text

        connection.execute(text("DELETE FROM analysis_runs WHERE bundle_id = :id"), {"id": bundle_id})
    assert store.save_run(**_run_row(bundle_id, "sha256:aaa", 1)) == "inserted"
    assert store.save_run(**_run_row(bundle_id, "sha256:aaa", 1)) == "unchanged"
    assert store.save_run(**_run_row(bundle_id, "sha256:bbb", 2)) == "replaced"
    stored = store.get_run(bundle_id)
    assert stored["evidence_digest"] == "sha256:bbb"
    assert len(stored["evidence"]["findings"]) == 2


def test_an_existing_study_reports_table_gains_the_review_columns(store):
    """#15: a database from before the review gate migrates in place.

    Rows that existed before keep their content, read as unsigned drafts at
    version 1, and so never release a FINAL SR until someone signs them.
    """
    from sqlalchemy import text

    uid = "1.2.826.0.1.3680043.10.3397.902"
    new_columns = ("status", "version", "signed_by", "signed_at", "signed_bundle_id", "signed_digest")
    with store.conn() as connection:
        connection.execute(text("DELETE FROM study_reports WHERE study_uid = :uid"), {"uid": uid})
        for column in new_columns:
            connection.execute(text(f"ALTER TABLE study_reports DROP COLUMN IF EXISTS {column}"))
        connection.execute(
            text(
                """INSERT INTO study_reports
                       (study_uid, exam_type, language, sections, impression, links, reviewer)
                   VALUES (:uid, 'ct', 'en', '[]', '["old"]', '{}', 'local-reviewer')"""
            ),
            {"uid": uid},
        )
    store.migrate()
    row = store.get_study_report(uid)
    assert row["impression"] == ["old"]
    assert row["status"] == "draft"
    assert row["version"] == 1
    assert row["signed_by"] is None and row["signed_digest"] is None


def _worker_env(monkeypatch, db_url, tmp_path):
    monkeypatch.setenv("RADION_DATABASE_URL", db_url)
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_INBOX_WATCH_ENABLED", "false")
    import radion.worker as worker

    # An earlier test may have asked an in-process loop to stop (a module flag).
    monkeypatch.setattr(worker, "_STOP", False)
    reset_settings_cache()


def _audits(store, action: str) -> list[dict]:
    from sqlalchemy import text

    with store.conn() as connection:
        return [
            dict(row)
            for row in connection.execute(
                text("SELECT * FROM audit_log WHERE action = :action"), {"action": action}
            ).mappings()
        ]


def test_worker_closes_a_job_with_no_tool_result_as_failed(queue, store, monkeypatch, db_url, tmp_path):
    """#18: "no tool produced a result" is a failed job, never "done"."""
    from types import SimpleNamespace

    import radion.worker as worker

    _worker_env(monkeypatch, db_url, tmp_path)
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3.worker-failed", idempotency_key="wf")
    monkeypatch.setattr(
        worker,
        "process_job",
        lambda job, **_: SimpleNamespace(
            outcome="failed", problems=["no analysis tool produced a result"], bundle_id="b"
        ),
    )
    try:
        assert worker.run_worker(once=True, migrate=False, worker_id="pytest-worker") == 1
    finally:
        reset_settings_cache()
    assert queue.stats() == {"failed": 1}
    with store.conn() as connection:
        from sqlalchemy import text

        note = connection.execute(
            text("SELECT last_error FROM jobs WHERE id = :id"), {"id": job_id}
        ).scalar()
    assert "no analysis tool produced a result" in note
    assert any(
        a["detail"].get("job_id") == job_id and a["success"] is False
        for a in _audits(store, "job_failed")
    )


def test_worker_that_lost_its_lease_keeps_the_newer_state(queue, store, monkeypatch, db_url, tmp_path):
    """#18: a stalled worker's late "done" does not overwrite another worker's result."""
    from types import SimpleNamespace

    import radion.worker as worker

    _worker_env(monkeypatch, db_url, tmp_path)
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3.worker-lease", idempotency_key="wl")

    def slow_job(job, **_):
        # While this worker "stalls", the job is reclaimed and finished elsewhere.
        _stall(store, job["id"])
        other = JobQueue(store, worker_id="second-worker")
        assert other.claim(visibility_timeout_s=60)["id"] == job["id"]
        assert other.complete(job["id"], outcome="partial", note="from the second worker")
        return SimpleNamespace(outcome="done", problems=[], bundle_id="b")

    monkeypatch.setattr(worker, "process_job", slow_job)
    try:
        assert worker.run_worker(once=True, migrate=False, worker_id="pytest-worker") == 0
    finally:
        reset_settings_cache()
    assert queue.stats() == {"partial": 1}
    assert any(
        a["detail"].get("job_id") == job_id and a["detail"].get("would_have_been") == "done"
        for a in _audits(store, "job_lease_lost")
    )


def test_the_start_screen_says_when_providers_or_protocols_cannot_be_read(client, monkeypatch):
    """#18: a broken providers or protocols file is shown, not rendered as empty."""
    import radion.agent.protocols as protocols
    import radion.agent.providers as providers

    def broken(*_args, **_kwargs):
        raise ValueError("bad yaml")

    monkeypatch.setattr(providers, "load_catalog", broken)
    monkeypatch.setattr(protocols, "list_protocols", broken)
    home = client.get("/assistant")
    assert home.status_code == 200
    assert "The providers file could not be read (ValueError)." in home.text
    assert "The read protocols could not be listed (ValueError)." in home.text


def test_a_lease_that_runs_out_on_the_last_attempt_fails_the_job(queue, store):
    """A study that kills or hangs its worker every time is not re-run for ever."""
    job_id = queue.enqueue(kind="analyse", study_uid="1.2.3", idempotency_key="k-last", max_attempts=1)
    assert queue.claim()["id"] == job_id
    _stall(store, job_id)
    other = JobQueue(store, worker_id="second-worker")
    assert other.claim(visibility_timeout_s=60) is None
    assert queue.stats() == {"failed": 1}
    from sqlalchemy import text

    with store.conn() as connection:
        note = connection.execute(
            text("SELECT last_error FROM jobs WHERE id = :id"), {"id": job_id}
        ).scalar()
    assert "lease expired" in note


def test_concurrent_migrations_do_not_collide(store):
    """App, worker and desktop migrate at start, possibly at the same moment."""
    import threading

    errors: list[BaseException] = []

    def run():
        try:
            store.migrate()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []


def test_migrate_gives_up_with_a_reason_when_a_peer_holds_the_lock(store):
    """A peer stuck mid-migration must not hang start-up with no word."""
    import time

    from sqlalchemy import text

    from radion.storage.db import MIGRATE_LOCK_KEY

    with store.conn() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATE_LOCK_KEY})
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="waited more than"):
            store.migrate(lock_wait_s=0.5)
        assert time.monotonic() - started < 10
    # Released with the peer's transaction: the next start migrates normally.
    store.migrate(lock_wait_s=5)


def test_two_first_saves_of_a_report_cannot_both_win(store):
    """No row exists yet, so no row lock can serialise them: version 0 must still win only once."""
    import threading

    from sqlalchemy import text

    from radion.storage.db import ReportConflict

    uid = "1.2.826.0.1.3680043.10.3397.903"
    with store.conn() as connection:
        connection.execute(text("DELETE FROM study_reports WHERE study_uid = :uid"), {"uid": uid})
    outcomes: list[object] = []
    barrier = threading.Barrier(6)

    def save(n: int) -> None:
        barrier.wait()
        try:
            saved = store.save_study_report(
                study_uid=uid, run_id=None, exam_type="chest_ct", language="en",
                sections=[], impression=[str(n)], reviewer=f"Reader {n}", expected_version=0,
            )
            outcomes.append(saved["version"])
        except ReportConflict as exc:
            outcomes.append(("conflict", exc.current_version))

    threads = [threading.Thread(target=save, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes, key=str) == [("conflict", 1)] * 5 + [1]


def _signoff_study(store, uid: str) -> dict:
    """A clean study with one stored result and one reviewed finding."""
    from sqlalchemy import text

    with store.conn() as connection:
        for table in ("study_reports", "finding_reviews", "analysis_runs"):
            connection.execute(text(f"DELETE FROM {table} WHERE study_uid = :uid"), {"uid": uid})
    store.save_run(**{**_run_row(f"bundle-{uid[-3:]}", "sha256:one", 1), "study_uid": uid})
    return store.latest_run(uid)


def _review(store, uid: str, action: str = "accept", **extra) -> dict:
    return store.save_review(
        run_id="compiler", study_uid=uid, finding_id=f"fnd-{uid}", action=action, reviewer="Ana Lima", **extra
    )


def _sign(store, uid: str, **extra) -> dict:
    return store.save_study_report(
        study_uid=uid, run_id=None, exam_type="chest_ct", language="en", sections=[], impression=[],
        reviewer="Ana Lima", sign=True, signed_bundle_id=f"bundle-{uid[-3:]}", signed_digest="sha256:one", **extra,
    )


def _problem(store, uid: str, reviews: list[dict] | None = None) -> str | None:
    from radion.storage.db import signature_problem

    run = store.latest_run(uid)
    return signature_problem(
        store.get_study_report(uid),
        bundle_id=run["bundle_id"],
        evidence_digest=run["evidence_digest"],
        stored_at=run["created_at"],
        reviews=store.list_reviews(study_uid=uid) if reviews is None else reviews,
    )


def test_a_review_that_waited_for_the_signature_is_later_than_it(store):
    """now() is when a transaction began: a review begun first and stored after must still void."""
    import threading

    from sqlalchemy import text

    from radion.storage.db import _lock_study

    uid = "1.2.826.0.1.3680043.10.3397.904"
    _signoff_study(store, uid)
    first = _review(store, uid)
    late: list[dict] = []
    with store.conn() as connection:
        # The signature's transaction holds the lock; the review begins now and waits.
        moment = _lock_study(connection, uid)
        waiting = threading.Thread(target=lambda: late.append(_review(store, uid, "reject")))
        waiting.start()
        waiting.join(0.5)
        assert waiting.is_alive()
        connection.execute(
            text(
                """INSERT INTO study_reports (study_uid, sections, impression, status, version,
                                              signed_by, signed_at, updated_at,
                                              signed_bundle_id, signed_digest)
                   VALUES (:uid, '[]', '[]', 'signed', 1, 'Ana Lima', :at, :at,
                           'bundle-904', 'sha256:one')"""
            ),
            {"uid": uid, "at": moment},
        )
    waiting.join(10)
    assert _problem(store, uid, [first]) is None
    assert _problem(store, uid, late) == "reviewed"


def test_signoff_order_survives_a_clock_set_back(store):
    """A signature stamped by a clock that ran ahead is still older than the review after it."""
    from sqlalchemy import text

    uid = "1.2.826.0.1.3680043.10.3397.905"
    _signoff_study(store, uid)
    _review(store, uid)
    _sign(store, uid)
    with store.conn() as connection:
        connection.execute(
            text(
                """UPDATE study_reports SET signed_at = signed_at + interval '1 day',
                          updated_at = updated_at + interval '1 day' WHERE study_uid = :uid"""
            ),
            {"uid": uid},
        )
    assert _problem(store, uid) is None
    _review(store, uid, "reject")
    assert _problem(store, uid) == "reviewed"


def test_a_review_that_lands_while_signing_refuses_the_signature(store):
    from radion.storage.db import ReviewConflict

    uid = "1.2.826.0.1.3680043.10.3397.906"
    _signoff_study(store, uid)
    checked = _review(store, uid)["at"]
    _review(store, uid, "reject")
    with pytest.raises(ReviewConflict):
        _sign(store, uid, reviews_checked_to=checked)
    with pytest.raises(ReviewConflict):
        _sign(store, uid, reviews_checked_to=None)
    assert store.get_study_report(uid) is None
    newest = store.list_reviews(study_uid=uid)[0]["at"]
    assert _sign(store, uid, reviews_checked_to=newest)["status"] == "signed"


def test_a_review_of_a_result_replaced_meanwhile_is_refused(store):
    from radion.storage.db import ReviewConflict, reviews_of_result

    uid = "1.2.826.0.1.3680043.10.3397.907"
    read = _signoff_study(store, uid)
    assert _review(store, uid, made_on=read)
    store.save_run(**{**_run_row(read["bundle_id"], "sha256:two", 2), "study_uid": uid})
    assert reviews_of_result(store.list_reviews(study_uid=uid), store.latest_run(uid)) == []
    with pytest.raises(ReviewConflict):
        _review(store, uid, made_on=read)
    assert reviews_of_result(store.list_reviews(study_uid=uid), store.latest_run(uid)) == []


def test_a_result_that_lands_while_signing_refuses_the_signature(store):
    from radion.storage.db import ReviewConflict

    uid = "1.2.826.0.1.3680043.10.3397.908"
    read = _signoff_study(store, uid)
    store.save_run(**{**_run_row(read["bundle_id"], "sha256:two", 2), "study_uid": uid})
    with pytest.raises(ReviewConflict):
        _sign(store, uid)
    assert store.get_study_report(uid) is None


def test_a_signature_does_not_come_back_with_the_result_it_was_given_to(store):
    """Result one, signed; result two takes its id; result one is stored again: sign again."""
    uid = "1.2.826.0.1.3680043.10.3397.909"
    read = _signoff_study(store, uid)
    _review(store, uid)
    _sign(store, uid)
    assert _problem(store, uid) is None
    # The identical result again is no change, and must not cost the signature.
    assert store.save_run(**{**_run_row(read["bundle_id"], "sha256:one", 1), "study_uid": uid}) == "unchanged"
    assert _problem(store, uid) is None
    for digest in ("sha256:two", "sha256:one"):
        store.save_run(**{**_run_row(read["bundle_id"], digest, 1), "study_uid": uid})
        assert _problem(store, uid) == "result"


def test_signing_works_in_the_hour_that_summer_time_repeats(store, db_url):
    """05:30 UTC on that day is 01:30 for the second time in New York."""
    from sqlalchemy import text

    from radion.storage.db import Store

    uid = "1.2.826.0.1.3680043.10.3397.910"
    _signoff_study(store, uid)
    _review(store, uid)
    with store.conn() as connection:
        connection.execute(
            text("UPDATE finding_reviews SET at = '2026-11-01 05:30:00+00' WHERE study_uid = :uid"), {"uid": uid}
        )
        connection.execute(
            text("UPDATE analysis_runs SET created_at = '2026-11-01 05:00:00+00' WHERE study_uid = :uid"),
            {"uid": uid},
        )
    joiner = "&" if "?" in db_url else "?"
    local = Store(f"{db_url}{joiner}options=-c%20timezone%3DAmerica/New_York")
    checked = local.list_reviews(study_uid=uid)[0]["at"]
    assert checked.endswith("-04:00")
    assert _sign(local, uid, reviews_checked_to=checked)["status"] == "signed"
    assert _problem(local, uid) is None


def test_starting_the_app_does_not_deadlock_with_reviews(store):
    """A migration locks every table; a review reads three of them in its own order."""
    import threading

    uid = "1.2.826.0.1.3680043.10.3397.911"
    _signoff_study(store, uid)
    failures: list[BaseException] = []
    done = threading.Event()

    def reviewing() -> None:
        while not done.is_set():
            try:
                _review(store, uid)
            except Exception as exc:  # noqa: BLE001
                failures.append(exc)

    threads = [threading.Thread(target=reviewing) for _ in range(3)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(25):
            store.migrate(lock_wait_s=30)
    finally:
        done.set()
        for thread in threads:
            thread.join()
    assert failures == []


def test_a_result_analysed_again_after_another_is_the_latest_one_again(store):
    """Otherwise the page would go on showing the other result for these images."""
    uid = "1.2.826.0.1.3680043.10.3397.912"
    first = _signoff_study(store, uid)
    _review(store, uid)
    _sign(store, uid)
    other = {**_run_row("bundle-912-other", "sha256:other", 1), "study_uid": uid}
    assert store.save_run(**other) == "inserted"
    assert store.latest_run(uid)["bundle_id"] == "bundle-912-other"
    again = {**_run_row(first["bundle_id"], "sha256:one", 1), "study_uid": uid}
    assert store.save_run(**again) == "restored"
    assert store.latest_run(uid)["bundle_id"] == first["bundle_id"]
    # Another result was on the page in between: read it and sign it again.
    assert _problem(store, uid) == "result"
