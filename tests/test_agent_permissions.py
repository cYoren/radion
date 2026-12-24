"""Package 3.3: per-toolset permissions (allow / ask / deny) in the reading room.

The ``ask`` tests drive the pause with a real thread and a short, bounded wait;
none of them sleeps for the production timeout.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import yaml

from radion.agent.permissions import (
    BROKER,
    ApprovalBroker,
    check_permission,
    load_permissions,
    summarise_call,
)
from radion.bench.models import BenchRun
from radion.config import reset_settings_cache
from radion.mcp.tools import WritesDisabled

pytestmark = pytest.mark.slow

RUN_ID = "run_permissions_test"


def _write(path: Path, mapping: dict) -> Path:
    path.write_text(yaml.safe_dump(mapping, sort_keys=True), encoding="utf-8")
    return path


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class _FakeLedger:
    """The recorder's ledger surface, without Postgres."""

    def __init__(self) -> None:
        self.calls: list = []

    def append_call(self, call) -> None:  # noqa: ANN001
        self.calls.append(call)

    def save_run(self, run) -> None:  # noqa: ANN001
        self.saved = run


class _FakeTools:
    def __init__(self) -> None:
        self.executed: list[str] = []

    def get_study(self, **kwargs):  # noqa: ANN003, ANN201
        self.executed.append("get_study")
        return {"study_uid": kwargs.get("study_uid")}

    def propose_finding(self, **kwargs):  # noqa: ANN003, ANN201
        self.executed.append("propose_finding")
        raise WritesDisabled(
            "propose_finding is a write tool and RADION_MCP_ALLOW_WRITES is false"
        )


def _recorder(settings, broker: ApprovalBroker | None = None):  # noqa: ANN001, ANN202
    from radion.agent.runner import _StepRecorder

    ledger = _FakeLedger()
    tools = _FakeTools()
    run = BenchRun(run_id=RUN_ID, study_uid="1.2.3.4.5", agent_label="scripted")
    recorder = _StepRecorder(
        run=run,
        ledger=ledger,
        tools=tools,
        settings=settings,
        enforce_budget=False,
        permission_broker=broker,
        restricted_study=True,
    )
    return recorder, tools, ledger


# -- the file ---------------------------------------------------------------


def test_no_file_means_every_toolset_is_allowed(tmp_path, monkeypatch, settings):
    monkeypatch.delenv("RADION_PERMISSIONS_FILE", raising=False)
    monkeypatch.setattr("radion.agent.permissions.platform_paths.data_root", lambda: tmp_path)
    monkeypatch.delenv("RADION_PERMISSION_TIMEOUT_S", raising=False)

    permissions = load_permissions()
    assert permissions.rules == {}
    assert permissions.errors == ()
    assert permissions.verb("get_study")[0] == "allow"
    assert permissions.verb("list_structures")[0] == "allow"

    # An install that never writes the file behaves exactly as before: a tool
    # call is recorded once and nothing waits for the reader.
    recorder, tools, ledger = _recorder(settings, ApprovalBroker())
    result = recorder.call("get_study", study_uid="1.2.3.4.5")
    assert result == {"study_uid": "1.2.3.4.5"}
    assert tools.executed == ["get_study"]
    assert len(ledger.calls) == 1
    assert ledger.calls[0].error_code is None


def test_unknown_keys_and_bad_values_are_named_errors_not_crashes(tmp_path, monkeypatch):
    path = _write(
        tmp_path / "permissions.yaml",
        {"core": "deny", "not_a_toolset": "ask", "anatomy": "maybe", "vascular": "ASK"},
    )
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))

    permissions = load_permissions()
    assert permissions.rules == {"core": "deny", "vascular": "ask"}
    assert len(permissions.errors) == 2
    assert any("unknown toolset 'not_a_toolset'" in error for error in permissions.errors)
    assert any("'anatomy' is 'maybe'" in error for error in permissions.errors)
    assert permissions.verb("get_study")[0] == "deny"
    assert permissions.verb("measure_histogram")[0] == "deny"
    assert all(row["permission"] == "deny" for row in permissions.rows())


def test_missing_configured_permissions_file_refuses_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(tmp_path / "absent.yaml"))
    assert load_permissions().verb("get_study")[0] == "deny"


def test_empty_configured_permissions_file_refuses_calls(tmp_path, monkeypatch):
    path = tmp_path / "empty.yaml"
    path.write_text("# no rules yet\n", encoding="utf-8")
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))
    assert load_permissions().verb("get_study")[0] == "deny"


def test_a_tool_in_several_toolsets_takes_the_strictest(tmp_path, monkeypatch):
    path = _write(tmp_path / "permissions.yaml", {"core": "allow", "functional": "ask"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))

    permissions = load_permissions()
    assert permissions.verb("measure_histogram") == ("ask", "functional")
    assert permissions.verb("measure_distance") == ("allow", "core")


# -- deny -------------------------------------------------------------------


def test_deny_refuses_with_a_named_reason_and_records_the_step(tmp_path, monkeypatch, settings):
    path = _write(tmp_path / "permissions.yaml", {"core": "deny"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))

    recorder, tools, ledger = _recorder(settings)
    result = recorder.call("get_study", study_uid="1.2.3.4.5")

    assert tools.executed == []
    error = result["error"]
    assert error["code"] == "permission_denied"
    assert error["permission"] == "deny"
    assert error["toolset"] == "core"
    assert "set to deny" in error["message"]
    assert ledger.calls[-1].error_code == "permission_denied"


# -- ask --------------------------------------------------------------------


def test_ask_pauses_the_run_until_the_reader_approves(tmp_path, monkeypatch, settings):
    path = _write(tmp_path / "permissions.yaml", {"core": "ask"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))
    monkeypatch.setenv("RADION_PERMISSION_TIMEOUT_S", "10")

    broker = ApprovalBroker()
    recorder, tools, ledger = _recorder(settings, broker)
    outcome: dict = {}

    thread = threading.Thread(
        target=lambda: outcome.update(value=recorder.call("get_study", study_uid="1.2.3.4.5")),
        daemon=True,
    )
    thread.start()

    # The run is paused and the reading room has a question to show.
    assert _wait_for(lambda: broker.pending(RUN_ID) is not None)
    assert thread.is_alive()
    assert tools.executed == []
    pending = broker.pending(RUN_ID)
    assert pending.toolset == "core"
    assert pending.tool == "get_study"
    assert "get_study(" in pending.summary
    assert ledger.calls[-1].error_code == "permission_pending"
    assert ledger.calls[-1].result["summary"] == pending.summary

    # The reader approves; the call runs and the approval is kept for this run.
    assert broker.resolve(RUN_ID, approve=True, answered_by="dr.reader")
    thread.join(5)
    assert not thread.is_alive()
    assert outcome["value"] == {"study_uid": "1.2.3.4.5"}
    assert tools.executed == ["get_study"]
    assert broker.approved(RUN_ID, "core") is True
    assert broker.pending(RUN_ID) is None


def test_ask_denied_by_the_reader_refuses_the_call(tmp_path, monkeypatch, settings):
    path = _write(tmp_path / "permissions.yaml", {"core": "ask"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))
    monkeypatch.setenv("RADION_PERMISSION_TIMEOUT_S", "10")

    broker = ApprovalBroker()
    recorder, tools, ledger = _recorder(settings, broker)
    outcome: dict = {}
    thread = threading.Thread(
        target=lambda: outcome.update(value=recorder.call("get_study", study_uid="1.2.3.4.5")),
        daemon=True,
    )
    thread.start()
    assert _wait_for(lambda: broker.pending(RUN_ID) is not None)

    assert broker.resolve(RUN_ID, approve=False)
    thread.join(5)
    assert not thread.is_alive()
    error = outcome["value"]["error"]
    assert error["code"] == "permission_denied"
    assert error["permission"] == "ask"
    assert error["reason"] == "denied by the reader"
    assert tools.executed == []
    assert ledger.calls[-1].error_code == "permission_denied"
    assert broker.approved(RUN_ID, "core") is False


def test_ask_times_out_with_no_answer_from_the_reader(tmp_path, monkeypatch):
    path = _write(tmp_path / "permissions.yaml", {"core": "ask"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))

    broker = ApprovalBroker()
    started = time.monotonic()
    refusal = check_permission(
        "get_study",
        run_id=RUN_ID,
        study_uid="1.2.3.4.5",
        arguments={"study_uid": "1.2.3.4.5"},
        broker=broker,
        timeout_s=0.05,
    )
    assert time.monotonic() - started < 2.0
    assert refusal is not None
    assert refusal["code"] == "permission_denied"
    assert refusal["reason"] == "no answer from the reader"
    assert broker.pending(RUN_ID) is None


def test_an_approval_is_remembered_for_that_run_only(tmp_path, monkeypatch, settings):
    path = _write(tmp_path / "permissions.yaml", {"core": "ask"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))
    monkeypatch.setenv("RADION_PERMISSION_TIMEOUT_S", "10")

    broker = ApprovalBroker()
    recorder, tools, _ledger = _recorder(settings, broker)
    outcome: dict = {}
    thread = threading.Thread(
        target=lambda: outcome.update(value=recorder.call("get_study", study_uid="1.2.3.4.5")),
        daemon=True,
    )
    thread.start()
    assert _wait_for(lambda: broker.pending(RUN_ID) is not None)
    broker.resolve(RUN_ID, approve=True)
    thread.join(5)

    # Same run, same toolset: no second question.
    second = recorder.call("get_study", study_uid="1.2.3.4.5")
    assert second == {"study_uid": "1.2.3.4.5"}
    assert broker.pending(RUN_ID) is None
    assert tools.executed == ["get_study", "get_study"]

    # Never across runs: forgetting the run (what execute_study_run does at the
    # end) drops the approval, and another run was never covered by it.
    assert broker.approved("some_other_run", "core") is False
    broker.forget(RUN_ID)
    assert broker.approved(RUN_ID, "core") is False
    refusal = check_permission(
        "get_study",
        run_id=RUN_ID,
        study_uid="1.2.3.4.5",
        broker=broker,
        timeout_s=0.05,
    )
    assert refusal is not None and refusal["reason"] == "no answer from the reader"


# -- it can only tighten ----------------------------------------------------


def test_permission_cannot_allow_what_the_writes_gate_refuses(tmp_path, monkeypatch, settings):
    path = _write(tmp_path / "permissions.yaml", {"core": "allow"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(path))

    recorder, tools, ledger = _recorder(settings)
    result = recorder.call("propose_finding", study_uid="1.2.3.4.5")

    assert tools.executed == ["propose_finding"]
    assert result["error"]["code"] == "refused"
    assert "write tool" in result["error"]["message"]
    assert ledger.calls[-1].error_code == "refused"


# -- the prompt -------------------------------------------------------------


def test_restricted_summary_redacts_identifiers_the_tool_does_not_need():
    arguments = {
        "study_uid": "1.2.3.4.5.6",
        "series_uid": "1.2.840.113619.2.55.3.604688",
        "slice_index": 12,
    }
    open_summary = summarise_call("render_view", arguments)
    assert "1.2.840.113619.2.55.3.604688" in open_summary

    restricted = summarise_call("render_view", arguments, restricted_study=True)
    assert "study_uid=1.2.3.4.5.6" in restricted  # the run is already bound to it
    assert "1.2.840.113619.2.55.3.604688" not in restricted
    assert "series_uid=#" in restricted
    assert "slice_index=12" in restricted


# -- the console endpoints --------------------------------------------------


@pytest.fixture
def permission_client(monkeypatch, db_url, tmp_path):
    from fastapi.testclient import TestClient

    permissions_file = tmp_path / "permissions.yaml"
    monkeypatch.setenv("RADION_DATABASE_URL", db_url)
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(tmp_path))
    monkeypatch.setenv("RADION_BENCH_PACKS_DIR", str(tmp_path / "packs"))
    monkeypatch.setenv("RADION_BENCH_PRIVATE_DIR", str(tmp_path / "bench-private"))
    monkeypatch.setenv("RADION_API_KEY", "permission-secret")
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(permissions_file))
    monkeypatch.delenv("RADION_CONSOLE_PASSWORD", raising=False)
    reset_settings_cache()
    from radion.api.app import create_app

    with TestClient(create_app()) as client:
        client.headers.update({"X-API-Key": "permission-secret"})
        yield client, permissions_file
    reset_settings_cache()


def test_console_reads_the_map_and_answers_a_pending_question(permission_client):
    client, permissions_file = permission_client
    _write(permissions_file, {"core": "ask", "nonsense": "deny"})

    body = client.get("/ui/permissions").json()
    assert body["rules"] == {"core": "ask"}
    assert any("unknown toolset" in error for error in body["errors"])
    assert {row["name"] for row in body["rows"]} >= {"core", "anatomy", "benchmark"}
    assert next(row for row in body["rows"] if row["name"] == "core")["permission"] == "deny"
    _write(permissions_file, {"core": "ask"})

    run_id = "run_console_ask"
    broker = BROKER
    try:
        held: dict = {}

        def waiter() -> None:
            held["pending"] = broker.ask(
                run_id=run_id,
                study_uid="study-console",
                tool="get_study",
                toolset="core",
                summary="get_study(study_uid=study-console)",
                timeout_s=10,
            )

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        assert _wait_for(lambda: broker.pending(run_id) is not None)

        pending_body = client.get("/ui/studies/study-console/permissions/pending").json()
        assert [item["run_id"] for item in pending_body["pending"]] == [run_id]
        assert pending_body["pending"][0]["toolset"] == "core"

        # The question is bound to its study: another study cannot answer it.
        wrong = client.post(
            "/ui/studies/other-study/permissions/decision",
            json={"run_id": run_id, "approve": True},
        )
        assert wrong.status_code == 404

        answer = client.post(
            "/ui/studies/study-console/permissions/decision",
            json={"run_id": run_id, "approve": True},
        )
        assert answer.status_code == 200, answer.text
        assert answer.json()["resolved"] is True
        thread.join(5)
        assert not thread.is_alive()
        assert held["pending"] is not None and held["pending"].decision is True
    finally:
        broker.forget(run_id)


def test_console_decision_validates_its_payload(permission_client):
    client, _path = permission_client
    missing = client.post(
        "/ui/studies/any-study/permissions/decision", json={"approve": True}
    )
    assert missing.status_code == 422
    not_bool = client.post(
        "/ui/studies/any-study/permissions/decision",
        json={"run_id": "r1", "approve": "yes"},
    )
    assert not_bool.status_code == 422
    unknown = client.post(
        "/ui/studies/any-study/permissions/decision",
        json={"run_id": "no-such-run", "approve": True},
    )
    assert unknown.status_code == 404


def test_a_real_run_pauses_on_the_asked_toolset_and_finishes_after_approval(
    monkeypatch, db_url, analysis_run, phantom_dir, tmp_path
):
    """The exit test, end to end: a toolset set to ``ask`` pauses a real run."""
    from radion.agent.runner import create_study_run, execute_study_run
    from radion.bench.ledger import open_ledger
    from radion.config import Settings
    from radion.dicom.ingest import DirectorySource
    from radion.harness import load_target
    from radion.mcp.session import HarnessSession
    from radion.storage.artifacts import ArtifactStore
    from radion.storage.db import Store

    permissions_file = _write(tmp_path / "permissions.yaml", {"core": "ask"})
    monkeypatch.setenv("RADION_PERMISSIONS_FILE", str(permissions_file))
    monkeypatch.setenv("RADION_PERMISSION_TIMEOUT_S", "20")

    target = load_target(DirectorySource(phantom_dir))
    evidence = analysis_run.bundle.model_dump(mode="json")
    settings = Settings(
        database_url=db_url,
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
        mcp_allow_writes=True,
    )
    store = Store(db_url)
    store.migrate()
    ledger = open_ledger(settings, store=store)
    session = HarnessSession(
        settings,
        data_class=lambda _uid: "public",
        artifacts=ArtifactStore(analysis_run.artifacts_dir),
        target_loader=lambda _uid: target,
        evidence_loader=lambda _uid: evidence,
    )
    run = create_study_run(
        target.study.study_uid, agent="scripted", settings=settings, store=store, ledger=ledger
    )
    run_id = run.run_id
    outcome: dict = {}
    thread = threading.Thread(
        target=lambda: outcome.update(
            run=execute_study_run(
                run,
                agent="scripted",
                settings=settings,
                store=store,
                ledger=ledger,
                session=session,
                step_pause_s=0.0,
            )
        ),
        daemon=True,
    )
    try:
        thread.start()
        assert _wait_for(lambda: BROKER.pending(run_id) is not None, timeout=10)
        assert thread.is_alive()
        paused_calls = ledger.calls(run_id)
        assert any(call.error_code == "permission_pending" for call in paused_calls)

        assert BROKER.resolve(run_id, approve=True)
        thread.join(30)
        assert not thread.is_alive()

        finished = outcome["run"]
        assert finished.status == "answered", finished.note
        assert finished.cost["calls"] > 1
        assert BROKER.pending(run_id) is None
        # The approval lived for this run only.
        assert BROKER.approved(run_id, "core") is False
    finally:
        BROKER.forget(run_id)
