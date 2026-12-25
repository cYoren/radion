"""B1: the benchmark over MCP, the toolset filter and the image delivery modes.

The exit criterion is that an external MCP client completes a task end to end and
that the ledger replays the score. `scripts/mcp-smoke.py` is the external client;
these tests drive the same server object the smoke test drives, over a real
in-process MCP session, so a regression in the surface fails here rather than
only in a manual run.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from radion.bench.service import BenchRefusal, open_service
from radion.config import Settings
from radion.mcp.toolsets import TOOLSETS, ToolsetState

pytestmark = [pytest.mark.slow, pytest.mark.integration]


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("bench-b1")
    settings = Settings(
        artifacts_dir=root / "artifacts",
        work_dir=root / "work",
        ingest_dir=root,
        bench_packs_dir=root / "packs",
        bench_private_dir=root / "private",
        mcp_toolsets="core,benchmark",
        api_key="test-key",
    )
    from radion.bench.build_phantom import build_phantom_pack

    build_phantom_pack(Path(settings.bench_packs_dir) / "phantom-chest-ct", settings=settings)
    return settings


@pytest.fixture(scope="module")
def service(settings: Settings):
    return open_service(settings)


@pytest.fixture(scope="module")
def server(service):
    from radion.mcp.server import build_server

    return build_server(service=service)


def _call(server, name: str, arguments: dict):  # noqa: ANN001
    """Call a tool the way the MCP layer does, returning (payloads, is_error).

    A tool that raises ``ToolError`` surfaces from ``call_tool`` as an exception
    rather than as a result, and its message carries the JSON body the model
    would read. Handling that here is what makes these tests a real check of the
    refusal path.
    """
    import anyio
    from mcp.server.mcpserver.exceptions import ToolError

    async def run():
        try:
            return await server.call_tool(name, arguments)
        except ToolError as exc:
            # The SDK prefixes the message: "Error executing tool <name>: <body>".
            text = str(exc)
            marker = ": "
            body = text.split(marker, 1)[1] if marker in text else text
            try:
                return _FakeResult([json.loads(body)], True)
            except json.JSONDecodeError:
                return _FakeResult([{"raw": text}], True)

    if _in_loop():  # pragma: no cover - tests are synchronous
        raise RuntimeError("call_tool needs its own event loop here")
    result = anyio.run(run)
    payloads = []
    for item in result.content:
        kind = getattr(item, "type", None)
        if kind == "image":
            payloads.append({"__image__": True})
        elif kind == "text":
            try:
                payloads.append(json.loads(item.text))
            except json.JSONDecodeError:
                payloads.append(item.text)
    if result.structured_content:
        payloads.append(result.structured_content)
    return payloads, result.is_error


class _TextItem:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResult:
    """A tool result shaped like the SDK's, so the caller can treat both alike."""

    def __init__(self, payloads: list, is_error: bool) -> None:
        self.is_error = is_error
        self.structured_content = None
        self.content = [_TextItem(json.dumps(payload)) for payload in payloads]


def _in_loop() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


# -- toolsets --------------------------------------------------------------


def test_pack_metadata_and_explicit_series_stay_offline(service, monkeypatch):
    from radion.mcp.server import _pack_resolver
    from radion.mcp.session import HarnessSession
    from radion.mcp.tools import HarnessTools

    def no_archive(*args, **kwargs):
        pytest.fail("a pack study must not query the archive")

    monkeypatch.setattr("radion.mcp.session.open_source", no_archive)
    session = HarnessSession(service.settings, pack_resolver=_pack_resolver(service))
    uid = service.pack("phantom-chest-ct").tasks[0].study
    target = session.target(uid)
    metadata = HarnessTools(session).get_study(uid)
    assert json.loads(json.dumps(metadata))["study_date"] == target.study.meta.study_date.isoformat()
    series = target.series.series_uid
    assert session.target(uid, series_uid=series).series.series_uid == series


def test_missing_pack_study_never_falls_back_to_archive(service, monkeypatch):
    from radion.bench.runtime import StudyMissing
    from radion.mcp.server import _pack_resolver
    from radion.mcp.session import HarnessError, HarnessSession

    def no_archive(*args, **kwargs):
        pytest.fail("a known pack study must never fall back to DICOMweb")

    def missing_target(*args, **kwargs):
        raise StudyMissing("pack study files missing")

    monkeypatch.setattr("radion.mcp.session.open_source", no_archive)
    monkeypatch.setattr("radion.bench.runtime.load_task_target", missing_target)
    session = HarnessSession(service.settings, pack_resolver=_pack_resolver(service))
    uid = service.pack("phantom-chest-ct").tasks[0].study
    assert session.is_pack_study(uid) is True
    assert session.data_class(uid) == "public"
    with pytest.raises(HarnessError, match="pack study files missing"):
        session.target(uid)


def test_private_nifti_invalid_series_uid_raises_study_missing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from radion.bench.runtime import StudyMissing, load_task_target
    from radion.config import Settings

    work_dir = tmp_path / "work"
    private_dir = tmp_path / "private"
    pack_root = private_dir / "priv-pack"
    study = "case-01"
    local_uid = "nifti-case-01"
    (pack_root / "studies").mkdir(parents=True)
    (pack_root / "studies" / f"{study}.json").write_text(
        json.dumps({"local_study_uid": local_uid}), encoding="utf-8"
    )
    local_meta_dir = work_dir / "local_studies" / local_uid
    local_meta_dir.mkdir(parents=True)
    nifti_file = tmp_path / "scan.nii.gz"
    nifti_file.write_bytes(b"fake")
    (local_meta_dir / "source.json").write_text(
        json.dumps({"kind": "nifti", "path": str(nifti_file), "series_uid": f"{local_uid}.1"}),
        encoding="utf-8",
    )

    valid_series = SimpleNamespace(series_uid=f"{local_uid}.1")
    fake_bundle = SimpleNamespace(
        study=SimpleNamespace(primary_series_uid=f"{local_uid}.1", series=[valid_series]),
        volumes={f"{local_uid}.1": object()},
    )
    monkeypatch.setattr(
        "radion.dicom.upload.load_nifti_study_bundle",
        lambda *a, **kw: fake_bundle,
        raising=False,
    )

    settings = Settings(work_dir=work_dir, bench_private_dir=private_dir)
    pack = SimpleNamespace(id="priv-pack", root=pack_root)
    with pytest.raises(StudyMissing, match="bogus-series"):
        load_task_target(study, settings, pack, series_uid="bogus-series")


def test_core_cannot_be_disabled():
    state = ToolsetState.from_setting("core,benchmark")
    with pytest.raises(ValueError, match="core"):
        state.disable("core")


def test_an_unknown_toolset_is_refused_by_name():
    with pytest.raises(ValueError, match="unknown toolset"):
        ToolsetState.from_setting("core,telepathy")


def test_the_benchmark_toolset_adds_only_four_tools():
    state = ToolsetState.from_setting("core,benchmark")
    benchmark = set(TOOLSETS["benchmark"])
    assert benchmark == {"list_tasks", "start_task", "submit_answer", "get_scorecard"}
    core_only = ToolsetState.from_setting("core")
    for tool in benchmark:
        assert core_only.has(tool) is False
        assert state.has(tool) is True


def test_a_toolset_can_be_enabled_and_announces_a_change(service):
    from radion.mcp.server import build_server

    server = build_server(service=service)
    rows, error = _call(server, "list_toolsets", {})
    assert not error
    enabled = {row["name"] for row in rows[0] if row.get("enabled")} if isinstance(rows[0], list) else set()
    # `list_toolsets` returns one row per toolset; re-read them all.
    flat: list[dict] = []
    for entry in rows:
        if isinstance(entry, dict):
            flat.append(entry)
        elif isinstance(entry, list):
            flat.extend(entry)
    enabled = {row["name"] for row in flat if row.get("enabled")}
    assert "core" in enabled
    # Anatomy is off in this server, so enabling it must announce the change.
    import anyio

    before = {t.name for t in anyio.run(server.list_tools)}
    assert "anatomy" not in enabled
    # Anatomy is declared but not built here: enabling it is refused, not faked.
    payloads, error = _call(server, "enable_toolset", {"name": "anatomy"})
    assert error, payloads
    assert "nothing was enabled" in json.dumps(payloads)

    # Issue #18: enabling a real toolset must add its tools, not only say so.
    narrow = build_server(
        service=open_service(service.settings.model_copy(update={"mcp_toolsets": "core"}))
    )
    before = {t.name for t in anyio.run(narrow.list_tools)}
    hidden = [t for t in TOOLSETS["benchmark"] if t not in before]
    assert hidden, "the benchmark toolset is off in a core-only server"
    server = narrow
    payloads, error = _call(server, "enable_toolset", {"name": "benchmark"})
    assert not error, payloads
    after = {t.name for t in anyio.run(server.list_tools)}
    assert set(hidden) <= after


def test_enabling_an_unknown_toolset_is_an_error_not_a_success(service):
    from radion.mcp.server import build_server

    server = build_server(service=service)
    payloads, error = _call(server, "enable_toolset", {"name": "no-such-toolset"})
    assert error


# -- the four benchmark tools ---------------------------------------------


def test_list_tasks_never_returns_an_answer(service, server):
    payloads, error = _call(server, "list_tasks", {"limit": 5})
    assert not error
    rows: list[dict] = []
    for payload in payloads:
        if isinstance(payload, list):
            rows.extend(payload)
        elif isinstance(payload, dict) and "task_id" in payload:
            rows.append(payload)
    assert rows
    text = json.dumps(rows)
    assert "value" not in text
    assert "point_mm" not in text
    assert "tolerance" not in text


def test_start_task_returns_the_question_and_no_truth(service):
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    )
    opened = service.start_task(
        task.id, "mcp-client", session_key="mcp", mode="no_hints"
    )
    assert opened["question"].startswith("Find")
    assert opened["definition_text"]
    assert opened["target_hint"]["kind"] == "none"
    assert opened["answer"]["kind"] == "point"
    assert "truth" not in json.dumps(opened).lower()
    service.abandon("mcp", note="test teardown")


def test_start_task_twice_supersedes_the_first_run_as_abandoned(service):
    tasks = [
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    ]
    first = service.start_task(tasks[0].id, "mcp-twice", session_key="twice", mode="no_hints")
    second = service.start_task(tasks[1].id, "mcp-twice", session_key="twice", mode="no_hints")
    assert first["run_id"] != second["run_id"]
    first_run = service.ledger.get_run(first["run_id"])
    assert first_run is not None
    assert first_run.status == "abandoned"
    assert "superseded" in (first_run.note or "")
    service.abandon("twice", note="test teardown")


def test_an_answer_must_be_a_measurement_made_inside_the_run(service):
    task = next(
        task
        for task in service.pack("phantom-chest-ct").tasks
        if task.answer.quantity == "equivalent_diameter"
    )
    service.start_task(task.id, "mcp-typed", session_key="typed", mode="hints")
    with pytest.raises(BenchRefusal) as caught:
        service.submit_answer("typed", measurement_id="meas_from_elsewhere")
    assert caught.value.code == "unknown_ref"
    assert "typed number is not an answer" in str(caught.value)
    service.abandon("typed", note="test teardown")


def test_the_wrong_quantity_is_refused_with_the_tool_that_would_work(service):
    task = next(
        task
        for task in service.pack("phantom-chest-ct").tasks
        if task.answer.quantity == "volume"
    )
    service.start_task(task.id, "mcp-wrong", session_key="wrong", mode="hints")
    live = service.open_for("wrong")
    assert live is not None
    service.remember_measurement(
        "wrong",
        "meas_bi",
        {
            "kind": "bidimensional",
            "long_mm": 20.0,
            "short_mm": 10.0,
            "slice_index": 0,
            "frame_of_reference_uid": "x",
        },
        study_uid=task.study,
    )
    with pytest.raises(BenchRefusal) as caught:
        service.submit_answer("wrong", measurement_id="meas_bi")
    assert caught.value.code == "wrong_quantity"
    assert "measure_mask" in caught.value.try_tools
    service.abandon("wrong", note="test teardown")


def test_a_correct_answer_returns_the_error_and_never_the_truth(service):
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    )
    service.start_task(task.id, "mcp-point", session_key="point", mode="no_hints")
    answer = service.answers(service.pack("phantom-chest-ct"))[task.id]
    # A point inside the reference is a hit; the response still may not say where.
    response = service.submit_answer("point", point_mm=answer.point_mm)
    assert response["status"] == "answered"
    assert response["truth_disclosed"] is False
    assert response["score"]["metrics"]["hit"] is True
    blob = json.dumps(response)
    assert str(answer.point_mm[0]) not in blob


def test_get_scorecard_aggregates_per_skill_and_mode(service):
    rows = service.scorecard(agent_label="oracle", pack_id="phantom-chest-ct")
    if not rows:
        pytest.skip("no oracle run recorded in this service")
    skills = {row["skill"] for row in rows}
    assert skills <= {"measure", "locate", "interpret"}
    assert all("mode" in row for row in rows)
    assert all("cost" in row for row in rows)


# -- the ledger ------------------------------------------------------------


def test_the_ledger_is_jsonl_without_a_database(settings):
    from radion.bench.ledger import JsonlLedger, open_ledger

    ledger = open_ledger(settings)
    assert isinstance(ledger, JsonlLedger)


def test_a_run_records_every_call_in_order(service):
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    )
    opened = service.start_task(task.id, "mcp-ledger", session_key="ledger", mode="no_hints")
    service.record(
        "ledger", tool="render_view", args={"slice_index": 60, "window": "lung"}, result={"v": 1}
    )
    service.record("ledger", tool="measure_distance", args={"p1": [0, 0, 0]}, result={"mm": 12.5})
    calls = service.ledger.calls(opened["run_id"])
    assert [call.seq for call in calls] == [1, 2]
    assert calls[0].tool == "render_view"
    assert calls[1].args == {"p1": [0, 0, 0]}
    service.abandon("ledger", note="test teardown")


def test_an_unexpected_tool_crash_is_recorded_in_the_trace(service, monkeypatch):
    """Issue #18: a call that crashed is a step of the run, not a gap in it."""
    from radion.mcp.server import build_server
    from radion.mcp.tools import HarnessTools

    def crash(self, *args, **kwargs):
        raise ZeroDivisionError("bug in renderer")

    monkeypatch.setattr(HarnessTools, "render_view", crash)
    server = build_server(service=service)
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    )
    opened = service.start_task(task.id, "mcp-crash", session_key="default", mode="no_hints")
    try:
        # The SDK may surface the crash as an error result or as an exception.
        with contextlib.suppress(Exception):
            _call(server, "render_view", {"study_uid": opened["study_uid"], "slice_index": 1})
        calls = service.ledger.calls(opened["run_id"])
        crashed = [call for call in calls if call.tool == "render_view"]
        assert crashed, [call.tool for call in calls]
        assert "ZeroDivisionError" in json.dumps(crashed[-1].result)
    finally:
        service.abandon("default", note="test teardown")


def test_replay_of_a_recorded_run_compares_digests(service):
    from radion.bench.baselines import run_baseline

    run_baseline(service, pack_id="phantom-chest-ct", agent="oracle", mode="hints")
    run = next(
        run
        for run in service.ledger.runs()
        if run.agent_label == "oracle" and run.status == "answered"
    )
    replay = service.replay(run.run_id)
    assert replay["pack_digest"] == run.pack_digest
    assert replay["calls"] >= 1
    assert replay["differed"] == []
    methods = {step["method"] for step in replay["steps"]}
    assert "re-executed" in methods
    assert "re-hashed-stored-result" in methods


# -- image delivery --------------------------------------------------------


@pytest.mark.parametrize("mode", ["inline", "resource", "path"])
def test_each_image_mode_returns_a_usable_descriptor(settings, mode):
    from radion.mcp.server import build_server

    local = settings.model_copy(update={"mcp_image_mode": mode})
    service = open_service(local)
    server = build_server(service=service)
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    )
    payloads, error = _call(
        server, "render_view", {"study_uid": task.study, "window": "lung"}
    )
    assert not error
    descriptor = next(
        (payload for payload in payloads if isinstance(payload, dict) and "view_id" in payload),
        None,
    )
    assert descriptor is not None
    assert descriptor["scale_bar_mm"] is not None
    images = [payload for payload in payloads if payload == {"__image__": True}]
    attachments = [
        payload
        for payload in payloads
        if isinstance(payload, dict) and payload.get("mode") in ("resource", "path")
    ]
    if mode == "inline":
        assert images, "inline mode must return image content"
    else:
        assert not images
        assert attachments or any(
            isinstance(payload, dict) and ("uri" in payload or "path" in payload)
            for payload in payloads
        )


def test_an_oversized_image_says_so_instead_of_disappearing(settings):
    from radion.mcp.server import build_server

    local = settings.model_copy(
        update={"mcp_image_mode": "inline", "mcp_image_max_bytes": 64}
    )
    service = open_service(local)
    server = build_server(service=service)
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    )
    payloads, error = _call(
        server, "render_view", {"study_uid": task.study, "window": "lung"}
    )
    assert not error
    too_large = [
        payload
        for payload in payloads
        if isinstance(payload, dict) and payload.get("mode") == "too_large"
    ]
    assert too_large, "a PNG over the cap must report the size and a way to reduce it"
    assert too_large[0]["max_bytes"] == 64
    assert "out_size" in too_large[0]["hint"]


# -- refusals --------------------------------------------------------------


def test_a_refusal_carries_a_code_and_a_way_forward(settings):
    from radion.mcp.server import build_server

    service = open_service(settings)
    server = build_server(service=service)
    payloads, error = _call(server, "measure_distance", {"study_uid": "not-a-study"})
    assert error
    body = next((payload for payload in payloads if isinstance(payload, dict)), None)
    assert body is not None
    assert body["code"] in {"restricted_study", "refused", "burned_in_text"}
    assert body["message"]


def test_a_no_hints_run_refuses_the_hint_tools_over_mcp(settings):
    from radion.mcp.server import build_server

    service = open_service(settings)
    server = build_server(service=service)
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "locate"
    )
    payloads, error = _call(
        server,
        "start_task",
        {"task_id": task.id, "agent_label": "mcp-hints", "mode": "no_hints"},
    )
    assert not error
    payloads, error = _call(server, "get_evidence", {"study_uid": task.study})
    assert error, "get_evidence is a hint and must be refused in a no-hints run"
    bodies = [payload for payload in payloads if isinstance(payload, dict)]
    refused = [body for body in bodies if body.get("code") == "not_in_run_mode"]
    assert refused, f"a no-hints refusal must carry its own code, saw {bodies[:2]}"
    assert refused[0]["try"]
    service.abandon("default", note="test teardown")


# -- prompts ---------------------------------------------------------------


def test_the_reading_skill_is_available_as_a_prompt(server):
    import anyio

    async def run():
        return await server.list_prompts()

    prompts = anyio.run(run)
    rows = prompts if isinstance(prompts, list) else getattr(prompts, "prompts", [])
    names = {prompt.name for prompt in rows}
    assert "read_chest_ct" in names
    assert "read_chest_radiograph" in names


# -- the hosted surface ----------------------------------------------------


def test_the_public_server_serves_packs_and_refuses_writes(settings, monkeypatch):
    """The one-command try-it surface: public packs, benchmark, no writes."""
    import anyio

    from radion.mcp.server import build_public_server

    # Point the process-level settings at this test's packs: build_public_server
    # reads get_settings(), and on a machine with no packs that is an empty list
    # rather than a failure, which is right for the product and wrong for a test.
    monkeypatch.setenv("RADION_BENCH_PACKS_DIR", str(settings.bench_packs_dir))
    monkeypatch.setenv("RADION_BENCH_PRIVATE_DIR", str(settings.bench_private_dir))
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(settings.artifacts_dir))
    monkeypatch.setenv("RADION_WORK_DIR", str(settings.work_dir))
    from radion.config import reset_settings_cache

    reset_settings_cache()
    service = open_service(settings)
    server = build_public_server(service=service)
    tasks = anyio.run(lambda: server.call_tool("list_tasks", {"limit": 1}))
    first = json.loads(tasks.content[0].text)
    started = anyio.run(
        lambda: server.call_tool(
            "start_task",
            {"task_id": first["task_id"], "agent_label": "hosted", "mode": "no_hints"},
        )
    )
    opened = json.loads(started.content[0].text)
    assert opened["run_id"]

    # A write on a public pack study is refused because writes are off, not
    # because the study is restricted: the two refusals must not be confused.
    with pytest.raises(Exception) as caught:
        anyio.run(
            lambda: server.call_tool(
                "propose_finding",
                {
                    "study_uid": opened["study_uid"],
                    "concept": {"system": "SCT", "code": "1", "display": "x"},
                },
            )
        )
    assert "writes_disabled" in str(caught.value)


def test_the_public_server_refuses_a_study_that_is_not_a_pack(settings):
    import anyio

    from radion.mcp.server import build_public_server

    server = build_public_server(service=open_service(settings))
    with pytest.raises(Exception) as caught:
        anyio.run(
            lambda: server.call_tool("get_study", {"study_uid": "1.2.3.not-a-pack-study"})
        )
    assert "restricted_study" in str(caught.value)


def test_the_postgres_ledger_round_trips_the_same_schema(db_url):
    """B1 says the same schema with or without a database. Prove it, not assume it."""
    from datetime import UTC, datetime

    from radion.bench.ledger import PostgresLedger
    from radion.bench.models import BenchCall, BenchRun
    from radion.storage.db import Store

    store = Store(db_url)
    store.migrate()
    ledger = PostgresLedger(store)
    run = BenchRun(
        run_id="run_pg_roundtrip",
        task_id="t.roundtrip",
        pack_id="p",
        pack_digest="d" * 64,
        agent_label="pg-roundtrip",
        mode="hints",
        status="open",
        started_at=datetime.now(UTC),
    )
    ledger.create_run(run)
    ledger.append_call(
        BenchCall(
            run_id=run.run_id,
            seq=1,
            tool="render_view",
            args_digest="a" * 64,
            args={"slice_index": 5},
            result={"v": 1},
            result_digest="b" * 64,
        )
    )
    read = ledger.get_run(run.run_id)
    assert read is not None
    assert read.agent_label == "pg-roundtrip"
    calls = ledger.calls(run.run_id)
    assert len(calls) == 1
    # The arguments survive, not only their digest: replay depends on it.
    assert calls[0].args == {"slice_index": 5}
    assert calls[0].result == {"v": 1}


def test_an_mcp_client_can_measure_and_then_submit_that_measurement(settings):
    """The whole point of a benchmark over MCP, and it did not work.

    A measurement tool's result is a frozen dataclass, `_jsonable` returned it
    unchanged, so the run never learned the measurement id and every honest
    client's `submit_answer` came back `unknown_ref`. End to end: start a task,
    segment, submit that id, get a score.
    """
    import anyio

    from radion.mcp.server import build_server

    service = open_service(settings)
    server = build_server(service=service)

    def body(result) -> dict:
        for item in result.content:
            if getattr(item, "type", None) == "text":
                try:
                    return json.loads(item.text)
                except json.JSONDecodeError:
                    continue
        return {}

    task = next(
        task
        for task in service.pack("phantom-chest-ct").tasks
        if task.answer.quantity == "equivalent_diameter"
    )
    opened = body(
        anyio.run(
            lambda: server.call_tool(
                "start_task",
                {"task_id": task.id, "agent_label": "mcp-end-to-end", "mode": "hints"},
            )
        )
    )
    segmented = body(
        anyio.run(
            lambda: server.call_tool(
                "segment_region",
                {
                    "study_uid": opened["study_uid"],
                    "hu_min": -250.0,
                    "hu_max": 250.0,
                    "seed_mm": opened["target_hint"]["point_mm"],
                    "max_radius_mm": 25.0,
                },
            )
        )
    )
    assert segmented.get("measurement_id"), "segment_region must return a measurement id"
    response = body(
        anyio.run(
            lambda: server.call_tool(
                "submit_answer",
                {"run_id": opened["run_id"], "measurement_id": segmented["measurement_id"]},
            )
        )
    )
    assert response.get("status") == "answered", response
    assert "within" in response["score"]
    assert response["truth_disclosed"] is False


def test_a_dataclass_tool_result_reaches_the_ledger_as_json():
    """`_jsonable` must handle a frozen dataclass, not only a pydantic model.

    The measurement tools serialise their payload to a dict before returning, so
    the dataclass branch is not on their path; it is exercised here directly with
    the real frozen dataclasses the harness returns, including the ones that hold
    numpy arrays and pathlib paths.
    """
    import numpy as np

    from radion.harness.measure import measure_mask
    from radion.harness.target import HarnessError
    from radion.mcp.server import _jsonable
    from radion.mcp.tools import Measured, StoredMask

    geometry = _geometry_for_json()
    mask = np.zeros((4, 16, 16), dtype=bool)
    mask[2, 4:10, 4:10] = True
    measurement = measure_mask(mask, geometry)
    payload = _jsonable(Measured("meas_1", measurement))
    assert payload["measurement_id"] == "meas_1"
    assert payload["measurement"]["kind"] == "mask"
    assert payload["measurement"]["volume_mm3"] > 0

    stored = StoredMask(
        mask_id="sha256:x", measurement_id="meas_2", measurement=measurement, label="m"
    )
    assert _jsonable(stored)["measurement_id"] == "meas_2"

    # A value that json cannot encode natively must not reach the ledger as-is, or
    # the ledger write throws after the tool already succeeded.
    import json

    assert json.dumps(payload)  # a numpy float would raise here
    try:
        _jsonable(HarnessError("x"))
    except (TypeError, ValueError):
        pass
    else:  # an Exception is not JSON: it must be refused, not passed through
        raise AssertionError("a non-serialisable leaf must not pass through _jsonable")


def _geometry_for_json():
    from radion.domain.geometry import VolumeGeometry

    return VolumeGeometry(
        frame_of_reference_uid="1.2.3",
        rows=16,
        cols=16,
        slices=4,
        row_spacing_mm=1.0,
        col_spacing_mm=1.0,
        slice_spacing_mm=2.0,
        orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin=(0.0, 0.0, 0.0),
    )
