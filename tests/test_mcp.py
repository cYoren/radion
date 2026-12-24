"""MCP surface: tool logic, the write flag, and a real stdio handshake."""

from __future__ import annotations

import contextlib
import os
import sys
import time

import pytest

from radion.config import Settings
from radion.dicom.ingest import DirectorySource
from radion.harness import GroundingError, load_target
from radion.mcp.session import HarnessSession, StudyRefused
from radion.mcp.tools import HarnessTools, WritesDisabled
from radion.storage.artifacts import ArtifactStore

pytestmark = pytest.mark.slow


@pytest.fixture
def session(analysis_run, phantom_dir, tmp_path):
    target = load_target(DirectorySource(phantom_dir))
    evidence = analysis_run.bundle.model_dump(mode="json")
    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
        mcp_allow_writes=True,
    )
    # The phantom is a public study (ADR 0014): synthetic, no patient, no
    # burned-in text. Tests that exercise the refusal set the class themselves.
    return HarnessSession(
        settings,
        data_class=lambda _uid: "public",
        artifacts=ArtifactStore(analysis_run.artifacts_dir),
        target_loader=lambda _uid: target,
        evidence_loader=lambda _uid: evidence,
    )


def _nodule_observation(evidence: dict) -> dict:
    return next(o for o in evidence["observations"] if (o.get("geometry") or {}).get("mask"))


def test_render_measure_and_propose_round_trip(session):
    tools = HarnessTools(session)
    uid = session.target("x").study.study_uid
    observation = _nodule_observation(session.evidence(uid))

    view, path = tools.render_view(uid, overlay_observation=observation["id"])
    assert path.exists()
    assert view.overlay is True

    measured = tools.measure_mask(uid, observation["id"])
    assert measured.measurement_id.startswith("meas_")
    assert measured.measurement.voxels > 0

    proposal = tools.propose_finding(
        uid,
        concept={"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
        evidence_refs=(observation["id"],),
        view_refs=(view.view_id,),
        measurement_ids=(measured.measurement_id,),
        text="Nodule measured on the crop.",
    )
    assert proposal["attributes"]["not_a_probability"] is True
    grounding = proposal["attributes"]["grounding"]
    assert "evidence_ref" in grounding["grounded_by"]
    assert "view_ref" in grounding["grounded_by"]
    assert "measurement_on_view" not in grounding["grounded_by"]  # mask has no view yet


def test_session_applies_current_study_policy_to_cached_results(session, monkeypatch):
    tools = HarnessTools(session)
    first, second = "first", "second"
    monkeypatch.setattr(session.store, "list_worklist", lambda limit: [
        {"study_uid": first}, {"study_uid": second},
    ])
    view, _ = tools.render_view(first)
    direct = session.remember_measurement(first, {"kind": "distance", "mm": 5.0})
    unrelated = session.remember_measurement(second, {"kind": "distance", "mm": 5.0})
    derived = session.remember_measurement("comparison", {"kind": "change"}, sources=frozenset({first, second}))
    assert session.may_read_view(view.artifact)
    session.data_class_override[first] = "restricted"
    assert [item["study_uid"] for item in tools.list_studies()] == [second]
    assert [item["measurement_id"] for item in tools.list_measurements()] == [unrelated]
    assert not session.may_read_view(view.artifact)
    for measurement_id in (direct, derived):
        with pytest.raises(StudyRefused):
            session.lookup_measurement(measurement_id)


def test_measurement_on_a_view_counts_as_grounding(session):
    tools = HarnessTools(session)
    uid = session.target("x").study.study_uid
    observation = _nodule_observation(session.evidence(uid))
    view, _ = tools.render_view(uid)
    p1 = observation["geometry"]["point"]
    p2 = observation["geometry"]["bbox"]["max"]
    measured = tools.measure_distance(
        uid,
        (p1["x"], p1["y"], p1["z"]),
        (p2[0], p2[1], p2[2]),
        frame="patient",
        view_id=view.view_id,
    )
    proposal = tools.propose_finding(
        uid,
        concept={"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
        view_refs=(view.view_id,),
        measurement_ids=(measured.measurement_id,),
    )
    assert "measurement_on_view" in proposal["attributes"]["grounding"]["grounded_by"]


def test_draft_report_checks_unit_numbers(session):
    tools = HarnessTools(session)
    uid = session.target("x").study.study_uid
    observation = _nodule_observation(session.evidence(uid))
    view, _ = tools.render_view(uid)
    measured = tools.measure_mask(uid, observation["id"])

    with pytest.raises(GroundingError, match="does not match any measurement"):
        tools.draft_report(
            uid,
            [
                {
                    "text": "Nodule of lung: 99.9 mm.",
                    "view_refs": [view.view_id],
                }
            ],
        )

    draft = tools.draft_report(
        uid,
        [
            {
                "text": f"Nodule of lung: {measured.measurement.equivalent_diameter_mm:.1f} mm.",
                "section": "impression",
                "evidence_refs": [observation["id"]],
                "view_refs": [view.view_id],
                "measurement_ids": [measured.measurement_id],
            }
        ],
    )
    assert draft.grounded is True
    assert len(draft.impression) == 1


def test_writes_are_refused_unless_enabled(analysis_run, phantom_dir, tmp_path):
    target = load_target(DirectorySource(phantom_dir))
    evidence = analysis_run.bundle.model_dump(mode="json")
    settings = Settings(
        artifacts_dir=tmp_path / "a",
        work_dir=tmp_path / "w",
        ingest_dir=tmp_path,
        mcp_allow_writes=False,
    )
    session = HarnessSession(
        settings,
        data_class=lambda _uid: "public",
        artifacts=ArtifactStore(analysis_run.artifacts_dir),
        target_loader=lambda _uid: target,
        evidence_loader=lambda _uid: evidence,
    )
    tools = HarnessTools(session)
    with pytest.raises(WritesDisabled, match="RADION_MCP_ALLOW_WRITES"):
        tools.propose_finding(
            target.study.study_uid,
            concept={"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
            evidence_refs=(evidence["observations"][0]["id"],),
        )


def test_segment_region_is_stored_and_measurable(session, phantom_truth):
    tools = HarnessTools(session)
    uid = session.target("x").study.study_uid
    nodule = max(phantom_truth.nodules, key=lambda n: n.radius_mm)
    measured = tools.segment_region(
        uid,
        hu_min=-200.0,
        hu_max=200.0,
        seed_mm=list(nodule.center_mm),
        max_radius_mm=15.0,
        label="nodule",
    )
    assert measured.measurement_id.startswith("meas_")
    assert measured.measurement.artifact_id.startswith("sha256:")
    assert measured.measurement.voxels > 0


def test_stdio_handshake_lists_the_tools(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ)
    env.update(
        {
            "RADION_DATABASE_URL": "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion_test",
            "RADION_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "RADION_WORK_DIR": str(tmp_path / "work"),
            "RADION_INGEST_DIR": str(tmp_path),
        }
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "from radion.cli import main; raise SystemExit(main())",
            "mcp",
            "--transport",
            "stdio",
        ],
        env=env,
    )

    async def probe():
        with anyio.fail_after(45):
            async with (
                stdio_client(params) as (read, write),
                ClientSession(read, write) as session,
            ):
                info = await session.initialize()
                tools = await session.list_tools()
                return info, tools

    info, tools = anyio.run(probe)
    assert info.server_info.name == "radion"
    names = {tool.name for tool in tools.tools}
    assert {
        "render_view",
        "measure_distance",
        "segment_region",
        "propose_finding",
        "draft_report",
    } <= names


def test_measurements_and_views_are_scoped_to_the_study(session):
    from radion.harness import HarnessError

    tools = HarnessTools(session)
    uid_a = session.target("x").study.study_uid
    uid_b = "1.2.826.0.1.3680043.8.498.999999999999"
    observation = _nodule_observation(session.evidence(uid_a))

    measured = tools.measure_mask(uid_a, observation["id"])
    with pytest.raises(HarnessError, match="unknown measurement"):
        tools.propose_finding(
            uid_b,
            concept={"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
            evidence_refs=(observation["id"],),
            measurement_ids=(measured.measurement_id,),
        )

    view, _ = tools.render_view(uid_a)
    with pytest.raises(GroundingError, match="unknown"):
        tools.propose_finding(
            uid_b,
            concept={"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
            evidence_refs=(observation["id"],),
            view_refs=(view.view_id,),
        )


def test_every_measurement_type_can_back_a_claim(session):
    tools = HarnessTools(session)
    uid = session.target("x").study.study_uid
    observation = _nodule_observation(session.evidence(uid))

    roi = tools.measure_roi(uid, observation_id=observation["id"])
    ratio = tools.measure_ratio(uid, 1.0, 2.0, label="ratio")
    area = tools.measure_area(uid, observation["id"])
    angle = tools.measure_angle(uid, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0))

    proposal = tools.propose_finding(
        uid,
        concept={"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
        evidence_refs=(observation["id"],),
        measurement_ids=(
            roi.measurement_id,
            ratio.measurement_id,
            area.measurement_id,
            angle.measurement_id,
        ),
    )
    assert len(proposal["attributes"]["measurements"]) == 4

    draft = tools.draft_report(
        uid,
        [
            {
                "text": (
                    f"Area {area.measurement.area_mm2:.1f} mm², "
                    f"angle {angle.measurement.degrees:.0f}°."
                ),
                "section": "findings",
                "evidence_refs": [observation["id"]],
                "measurement_ids": [area.measurement_id, angle.measurement_id],
            }
        ],
    )
    assert draft.grounded is True


def test_evidence_refreshes_when_a_newer_run_is_saved(analysis_run, tmp_path):
    from radion.mcp.session import HarnessSession

    class FakeStore:
        def __init__(self) -> None:
            self.bundle_id = "b1"
            self.evidence = {
                "study": {"meta": {"study_uid": "s"}},
                "findings": [],
                "observations": [{"id": "o1"}],
            }

        def latest_run(self, _uid: str) -> dict:
            return {"bundle_id": self.bundle_id, "evidence": self.evidence}

    store = FakeStore()
    settings = Settings(
        artifacts_dir=tmp_path / "a",
        work_dir=tmp_path / "w",
        ingest_dir=tmp_path,
    )
    session = HarnessSession(
        settings, store=store, artifacts=ArtifactStore(analysis_run.artifacts_dir)
    )
    assert session.evidence("s")["observations"][0]["id"] == "o1"

    store.bundle_id = "b2"
    store.evidence = {
        "study": {"meta": {"study_uid": "s"}},
        "findings": [],
        "observations": [{"id": "o2"}],
    }
    assert session.evidence("s")["observations"][0]["id"] == "o2"


def test_angle_view_is_validated_and_measurement_ids_do_not_collide(session):
    from radion.harness import HarnessError

    tools = HarnessTools(session)
    uid_a = session.target("x").study.study_uid
    uid_b = "1.2.826.0.1.3680043.8.498.888888888888"

    with pytest.raises(HarnessError, match="unknown view"):
        tools.measure_angle(
            uid_a,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            view_id="view_made_up",
        )

    first = tools.measure_ratio(uid_a, 1.0, 2.0)
    second = tools.measure_ratio(uid_b, 1.0, 2.0)
    assert first.measurement_id != second.measurement_id
    assert session.measurement(uid_a, first.measurement_id) is first.measurement
    with pytest.raises(HarnessError, match="unknown measurement"):
        session.measurement(uid_b, first.measurement_id)


def test_ratio_keeps_and_validates_its_view(session):
    from radion.harness import HarnessError

    tools = HarnessTools(session)
    uid = session.target("x").study.study_uid
    view, _ = tools.render_view(uid)
    measured = tools.measure_ratio(uid, 1.0, 2.0, view_id=view.view_id)
    assert measured.measurement.view_id == view.view_id

    proposal = tools.propose_finding(
        uid,
        concept={"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
        view_refs=(view.view_id,),
        measurement_ids=(measured.measurement_id,),
    )
    assert "measurement_on_view" in proposal["attributes"]["grounding"]["grounded_by"]

    with pytest.raises(HarnessError, match="unknown view"):
        tools.measure_ratio(uid, 1.0, 2.0, view_id="view_made_up")


def test_identical_views_in_two_studies_do_not_evict_each_other(session):
    tools = HarnessTools(session)
    uid_a = session.target("x").study.study_uid
    uid_b = "1.2.826.0.1.3680043.8.498.777777777777"

    first, _ = tools.render_view(uid_a, slice_index=60)
    second, _ = tools.render_view(uid_b, slice_index=60)
    assert first.view_id == second.view_id  # same bytes, same digest

    assert first.view_id in session.known_view_ids(uid_a)
    assert first.view_id in session.known_view_ids(uid_b)
    # Both lookups still resolve; neither study evicted the other's descriptor.
    assert session.view(uid_a, first.view_id).pixel_digest == first.pixel_digest
    assert session.view(uid_b, first.view_id).pixel_digest == first.pixel_digest


@pytest.mark.integration
@pytest.mark.slow
def test_stdio_stdout_carries_only_protocol_messages(tmp_path):
    """stdout *is* the protocol channel on stdio transport.

    A single log line written to stdout desynchronises a client, and it is the
    classic Windows-only corruption: a POSIX run looks fine because the handler
    that writes it is only reached on one platform. So this reads the raw bytes
    of a real subprocess, not a client library's tolerance.

    stdin stays open until the tools/list answer has arrived, and the reading
    happens on a thread: closing stdin early or blocking on readline makes the
    test race the server's shutdown and fail for no useful reason.
    """
    pytest.importorskip("mcp")
    import json
    import subprocess
    import threading

    env = dict(os.environ)
    env.update(
        {
            "RADION_DATABASE_URL": "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion_test",
            "RADION_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "RADION_WORK_DIR": str(tmp_path / "work"),
            "RADION_INGEST_DIR": str(tmp_path),
        }
    )
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "radion-test", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from radion.cli import main; raise SystemExit(main())",
            "mcp",
            "--transport",
            "stdio",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    lines: list[str] = []

    def read_stdout() -> None:
        for line in process.stdout:  # type: ignore[union-attr]
            lines.append(line)

    reader = threading.Thread(target=read_stdout, daemon=True)
    reader.start()
    stderr_text = ""
    try:
        for request in requests:
            process.stdin.write(json.dumps(request) + "\n")  # type: ignore[union-attr]
            process.stdin.flush()  # type: ignore[union-attr]

        answered: set[object] = set()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            for line in list(lines):
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if message.get("id") is not None:
                    answered.add(message["id"])
            if 2 in answered:
                break
            time.sleep(0.05)
        assert 2 in answered, f"no tools/list answer; stdout so far: {lines}"
    finally:
        with contextlib.suppress(OSError, ValueError):
            process.stdin.close()  # type: ignore[union-attr]
        stderr_text = process.stderr.read() or ""  # type: ignore[union-attr]
        process.wait(timeout=60)
        reader.join(timeout=5)

    assert process.returncode == 0, stderr_text
    messages = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        message = json.loads(stripped)  # a log line here would raise, which is the point
        assert message.get("jsonrpc") == "2.0", stripped
        messages.append(message)
    # The handshake and the tool list, and nothing else on the channel.
    assert [message.get("id") for message in messages if message.get("id")] == [1, 2]
    # Logs still arrive, on stderr, where they belong.
    assert "MCP on stdio" in stderr_text


def test_public_burned_in_study_serves_locally_but_not_to_a_remote_model(session, monkeypatch):
    # ADR 0014 rule 2: public studies are served to any client. The burned-in check
    # applies to a public study only while a remote model reads it.
    monkeypatch.setattr("radion.mcp.session._burned_in_flag", lambda _target: "modality US")
    uid = session.target("x").study.study_uid
    session.guard(uid)
    session.remote_model = True
    with pytest.raises(StudyRefused):
        session.guard(uid)
    session.remote_model = False
    session.data_class_override[uid] = "restricted"
    with pytest.raises(StudyRefused):
        session.guard(uid)


def test_job_result_is_rechecked_when_read(session):
    uid = session.target("x").study.study_uid
    started = session.start_job("measure", lambda: {"ok": True}, study_uid=uid)
    assert session.job(started["job_id"])["status"] == "done"
    session.data_class_override[uid] = "restricted"
    with pytest.raises(StudyRefused):
        session.job(started["job_id"])
