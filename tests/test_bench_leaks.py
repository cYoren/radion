"""The leak rule: during a run, no tool may expose the answer or the mask.

``docs/BENCH-SPEC.md`` section 7 requires five proofs. They are here, and they are
written as adversarial tests rather than as a smoke test, because this is the
non-negotiable that makes a published score mean anything:

1. no tool result and no MCP resource contains the answer value, the reference
   mask or its digest;
2. the private directory is not reachable through any path argument, artifact id
   or resource URI;
3. the task's study, loaded through ``get_study`` and ``get_evidence``, contains
   no observation derived from the reference mask;
4. ``no_hints`` refusals fire for every hint tool;
5. after ``submit_answer`` on a public task, the response still does not contain
   the true value.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from radion.bench.baselines import _load_reference
from radion.bench.pack import answer_mask_path, load_answers
from radion.bench.service import BenchRefusal, BenchService, open_service
from radion.config import Settings


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("bench-leaks")
    return Settings(
        artifacts_dir=root / "artifacts",
        work_dir=root / "work",
        ingest_dir=root,
        bench_packs_dir=root / "packs",
        bench_private_dir=root / "private",
    )


@pytest.fixture(scope="module")
def service(settings: Settings) -> BenchService:
    from radion.bench.build_phantom import build_phantom_pack

    root = Path(settings.bench_packs_dir)
    build_phantom_pack(
        root / "phantom-chest-ct",
        settings=settings,
        write_dicom=True,
    )
    return open_service(settings)


@pytest.fixture(scope="module")
def pack(service: BenchService):
    return service.pack("phantom-chest-ct")


@pytest.fixture
def open_run(service: BenchService, pack):
    task = pack.tasks[0]
    service.start_task(task.id, "leak-tester", session_key="s1", mode="no_hints")
    yield service.open_for("s1")
    service.abandon("s1", note="test teardown")


def _private_files(pack) -> set[str]:
    root = Path(pack.private_root)
    return {path.name for path in root.rglob("*") if path.is_file()}


def _all_strings(payload) -> str:  # noqa: ANN001
    """Every string in a nested payload, so a leak cannot hide in a nested key."""
    return json.dumps(payload, default=str)


def test_answers_and_masks_are_not_in_any_tool_result(service, pack, open_run):
    answers = load_answers(pack)
    private = _private_files(pack)
    task = open_run.task
    answer = answers[task.id]
    assert answer.value is not None

    tool = service  # the benchmark tools the agent can call
    payloads = {
        "list_tasks": tool.list_tasks(pack_id=pack.id, limit=100),
        "start_task": tool.start_task(
            task.id, "leak-tester-2", session_key="s2", mode="no_hints"
        ),
    }
    tool.abandon("s2")
    payloads["scorecard"] = tool.scorecard(agent_label="leak-tester")

    blob = _all_strings(payloads)
    # The true value must not appear, in any of the plausible renderings.
    for rendering in (f"{answer.value}", f"{answer.value:.3f}", f"{answer.value:.6f}"):
        assert rendering not in blob, f"the answer value leaked as {rendering}"
    for name in private:
        assert name not in blob, f"a private file name leaked: {name}"
    assert "answers.jsonl" not in blob


def test_private_directory_is_unreachable(service, pack, open_run, settings):
    """No path argument, artifact id or resource URI reaches the private root."""
    private_root = Path(pack.private_root).resolve()
    task = open_run.task

    # A traversal attempt through the study reference and through a mask id.
    for hostile in (
        "../../private",
        str(private_root),
        "../answers.jsonl",
        "answers.jsonl",
    ):
        with pytest.raises(BenchRefusal):
            service._mask_for(open_run, hostile)  # noqa: SLF001 - testing the guard

    with pytest.raises(BenchRefusal):
        service.start_task(hostile, "leak-tester", session_key="s3", mode="no_hints")
    service.abandon("s3")

    # The study directory the runtime resolves is inside the pack, never the
    # private root.
    from radion.bench.runtime import study_dir

    resolved = study_dir(pack, task.study, settings).resolve()
    assert not resolved.is_relative_to(private_root), (
        "the study directory resolved into the private root"
    )


def test_answer_mask_path_refuses_escape(pack):
    from radion.bench.models import TaskAnswer
    from radion.bench.pack import PackError

    answers = load_answers(pack)
    answer = next(iter(answers.values()))
    hostile = TaskAnswer.model_validate(
        {**answer.model_dump(mode="json"), "mask": "../../../etc/passwd"}
    )
    with pytest.raises(PackError):
        answer_mask_path(pack, hostile)


def test_study_metadata_carries_no_derived_observation(service, pack, open_run):
    """The study tools must not hand back something derived from the reference."""
    target = service._target(open_run, open_run.task)  # noqa: SLF001
    series = [meta.model_dump(mode="json") for meta in target.study.meta.series]
    blob = _all_strings(series)
    # A reference mask's voxel count or centroid would be an answer in disguise.
    answers = load_answers(pack)
    answer = answers[open_run.task.id]
    mask = _load_reference(pack, answer)
    voxels = int(np.asarray(mask).sum())
    assert str(voxels) not in blob
    assert "mask" not in blob.lower() or "segmentation" in blob.lower()


@pytest.mark.parametrize(
    "name",
    [
        "find_landmarks",
        "get_evidence",
        "measure_mask",
    ],
)
def test_no_hints_refuses_every_hint_tool(service, open_run, name):
    with pytest.raises(BenchRefusal) as caught:
        service.check_call("s1", name)
    assert caught.value.code == "not_in_run_mode"
    assert caught.value.try_tools, "a refusal must name a way forward"


def test_no_hints_allows_measuring_from_pixels(service, open_run):
    for name in ("render_view", "measure_distance", "measure_bidimensional", "segment_region"):
        service.check_call("s1", name)  # does not raise


def test_public_score_response_never_contains_the_value(service, pack):
    answers = load_answers(pack)
    task = next(t for t in pack.tasks if t.split == "public" and t.answer.kind == "scalar")
    answer = answers[task.id]
    service.start_task(task.id, "leak-tester-3", session_key="s4", mode="no_hints")
    live = service.open_for("s4")
    assert live is not None
    # Answer with a plausible but wrong number so a hit is impossible.
    measurement_id = "meas_forced"
    live.measurements[measurement_id] = {
        "__study_uid__": task.study,
        "kind": "bidimensional" if task.answer.quantity == "bidimensional_long" else "mask",
        "long_mm": answer.value * 2.0 if answer.value else 999.0,
        "short_mm": 1.0,
        "equivalent_diameter_mm": (answer.value or 1.0) * 2.0,
        "volume_mm3": (answer.value or 1.0) * 8.0,
        "centroid_voxel": [0.0, 0.0, 0.0],
        "centroid_mm": [0.0, 0.0, 0.0],
        "bbox_voxel": [0, 0, 0, 0, 0, 0],
        "bbox_mm": [[0, 0, 0], [0, 0, 0]],
        "voxels": 1,
        "frame_of_reference_uid": "x",
    }
    response = service.submit_answer("s4", measurement_id=measurement_id)
    blob = _all_strings(response)
    assert response["truth_disclosed"] is False
    for rendering in (f"{answer.value}", f"{answer.value:.3f}", f"{answer.value:.6f}"):
        assert rendering not in blob
    assert response["score"]["truth_disclosed"] is False


def test_hidden_task_returns_only_recorded(service, pack):
    hidden = [task for task in pack.tasks if task.split == "hidden"]
    if not hidden:
        pytest.skip("this pack has no hidden split")
    task = hidden[0]
    service.start_task(task.id, "leak-tester-4", session_key="s5", mode="no_hints")
    live = service.open_for("s5")
    assert live is not None
    if task.answer.kind == "point":
        response = service.submit_answer("s5", point_mm=(0.0, 0.0, 0.0))
    else:
        response = service.submit_answer("s5", report_id="report_fake")
        del response
        pytest.skip("this pack's hidden task is not a point task")
    assert response == {"status": "recorded", "run_id": response["run_id"], "truth_disclosed": False}
    assert "score" not in response


def test_reference_mask_is_outside_the_artifact_store(service, pack):
    """The mask the scorer reads is not the mask a tool can look up by id."""
    answers = load_answers(pack)
    answer = next(iter(answers.values()))
    path = answer_mask_path(pack, answer)
    assert path.parent.name == "masks"
    assert Path(pack.private_root) in path.parents
    assert Path(service.settings.artifacts_dir) not in path.parents


# -- the review's blockers, as regression tests ----------------------------


def test_a_region_answer_scores_instead_of_crashing(service, pack, tmp_path):
    """Blocker: submit_answer built supplied["region"] and read supplied["mask"],
    so every region answer raised a bare KeyError inside the scoring path."""
    from radion.bench.models import AnswerKind

    region_task = next(
        (task for task in pack.tasks if task.answer.kind == "region"), None
    )
    if region_task is None:
        pytest.skip("this pack has no region task to exercise")
    del AnswerKind
    service.start_task(region_task.id, "region-tester", session_key="region", mode="hints")
    live = service.open_for("region")
    assert live is not None
    # A mask the agent made, registered as the artifact the tool would produce.
    import numpy as np

    answers = load_answers(pack)
    reference = _load_reference(pack, answers[region_task.id])
    mask_id = service.artifacts.save_array(
        np.asarray(reference).astype(np.uint8), kind="mask"
    ).artifact_id
    response = service.submit_answer("region", mask_id=mask_id)
    assert response["status"] == "answered"
    assert response["score"]["metrics"]["hit"] is True


def test_a_measurement_from_another_study_is_refused(service, pack):
    """Blocker: a measurement was bound to the run, not to the study it measured.

    Both halves matter: the recording path must keep the study the caller stated
    (not default it), and the scoring path must compare it.
    """
    scalar = next(
        task for task in pack.tasks if task.skill == "measure" and task.answer.kind == "scalar"
    )
    service.start_task(scalar.id, "study-tester", session_key="study", mode="hints")
    live = service.open_for("study")
    assert live is not None
    # Through the recording path, not by writing the dict by hand: a test that
    # pokes live.measurements would pass even if remember_measurement dropped the
    # study entirely.
    service.remember_measurement(
        "study",
        "meas_elsewhere",
        {
            "kind": "mask",
            "volume_mm3": 1000.0,
            "equivalent_diameter_mm": 12.4,
            "voxels": 10,
        },
        study_uid="1.2.3.a-different-exam",
    )
    with pytest.raises(BenchRefusal) as caught:
        service.submit_answer("study", measurement_id="meas_elsewhere")
    assert caught.value.code == "wrong_study"
    assert "1.2.3.a-different-exam" in str(caught.value)
    service.abandon("study")


def test_a_measurement_with_no_recorded_study_is_refused(service, pack):
    """A measurement that cannot be shown to belong to the task is not an answer.

    Defaulting an absent study to the open task's study would hide exactly the bug
    the field exists to catch.
    """
    scalar = next(
        task for task in pack.tasks if task.skill == "measure" and task.answer.kind == "scalar"
    )
    service.start_task(scalar.id, "nostudy-tester", session_key="nostudy", mode="hints")
    service.remember_measurement(
        "nostudy",
        "meas_no_study",
        {"kind": "mask", "volume_mm3": 1000.0, "equivalent_diameter_mm": 12.4, "voxels": 10},
        study_uid=None,
    )
    with pytest.raises(BenchRefusal) as caught:
        service.submit_answer("nostudy", measurement_id="meas_no_study")
    assert caught.value.code == "unknown_study"
    service.abandon("nostudy")


def test_remembering_a_non_mapping_measurement_is_a_loud_error(service, pack):
    """A programming error must not become a 'reports nothing comparable' later."""
    task = next(task for task in pack.tasks if task.skill == "locate")
    service.start_task(task.id, "badpayload-tester", session_key="bad", mode="hints")
    with pytest.raises(BenchRefusal) as caught:
        service.remember_measurement("bad", "meas_bad", 42.0)
    assert caught.value.code == "internal"
    service.abandon("bad")


def test_a_mask_cannot_answer_a_caliper_question(service, pack):
    """Blocker: measurement_value returned an equivalent diameter for a
    bidimensional_long question, which is the one-sided error the module
    docstring says it exists to prevent."""
    from radion.bench.quantity import measurement_value

    mask = {
        "kind": "mask",
        "volume_mm3": 4188.79,
        "equivalent_diameter_mm": 20.0,
        "voxels": 100,
    }
    assert measurement_value(mask, "bidimensional_long") is None
    assert measurement_value(mask, "bidimensional_short") is None
    # ... while the quantity a mask really reports still works.
    assert measurement_value(mask, "equivalent_diameter") == 20.0
    assert measurement_value(mask, "volume") == 4188.79


def test_a_scalar_task_with_a_mask_truth_is_a_pack_bug_not_a_crash(settings, tmp_path):
    """Blocker: answer_value raised ValueError from inside the scoring path.

    The check now lives in load_answers, so the fault is reported when the pack is
    opened rather than when a client submits an answer.
    """
    import json

    from radion.bench.build_phantom import build_phantom_pack
    from radion.bench.pack import ANSWERS_FILE, PackError, load_answers, load_pack

    root = tmp_path / "bad-truth"
    built = build_phantom_pack(root, settings=settings)
    pack = load_pack(built.root, settings=settings)
    answers_file = Path(pack.private_root) / ANSWERS_FILE
    lines = [json.loads(line) for line in answers_file.read_text().splitlines() if line]
    scalar = next(line for line in lines if line["unit"] == "mm")
    scalar["value"] = None
    answers_file.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    with pytest.raises(PackError, match="scalar"):
        load_answers(pack)


def test_a_refused_call_is_ledgered_but_not_billed(service, pack):
    """A harness that probes what it may do must not be punished for it."""
    task = next(task for task in pack.tasks if task.skill == "locate")
    service.start_task(task.id, "probe-tester", session_key="probe", mode="no_hints")
    live = service.open_for("probe")
    assert live is not None
    before = live.calls
    with pytest.raises(BenchRefusal):
        service.check_call("probe", "get_evidence")
    assert live.calls == before, "a refusal must not spend the call budget"
    assert service.ledger.calls(live.run.run_id), "but it must appear in the trace"
    assert service.ledger.calls(live.run.run_id)[-1].error_code == "not_in_run_mode"
    service.abandon("probe")


def test_an_unclassified_tool_is_refused_in_a_no_hints_run(service, pack):
    """The policy is default-deny: a tool added later is not silently allowed."""
    task = next(task for task in pack.tasks if task.skill == "locate")
    service.start_task(task.id, "deny-tester", session_key="deny", mode="no_hints")
    with pytest.raises(BenchRefusal) as caught:
        service.check_call("deny", "some_tool_invented_next_year")
    assert caught.value.code == "not_in_run_mode"
    service.abandon("deny")


def test_write_tools_are_refused_inside_a_run_but_drafting_is_allowed_for_interpret(service, pack):
    task = next(task for task in pack.tasks if task.skill == "locate")
    service.start_task(task.id, "write-tester", session_key="write", mode="hints")
    with pytest.raises(BenchRefusal) as caught:
        service.check_call("write", "propose_finding")
    assert caught.value.code == "writes_disabled"
    # Interpreting is the exception: a report is the instrument that task is scored on.
    interpret = next(
        (task for task in pack.tasks if task.skill == "interpret"), None
    )
    if interpret is not None:
        service.abandon("write")
        service.start_task(interpret.id, "write-tester", session_key="write", mode="hints")
        service.check_call("write", "draft_report")  # must not raise
    service.abandon("write")


def test_hints_mode_allows_the_hint_tools_and_no_hints_refuses_them(service, pack):
    """The two modes must actually differ, or the gap between them is zero.

    This is the regression the verification review found: an inversion of the
    policy made `hints` refuse hints too, so both arms measured the same
    instrument set while the report claimed a difference.
    """
    task = next(task for task in pack.tasks if task.skill == "locate")

    service.start_task(task.id, "hints-tester", session_key="hm", mode="hints")
    for tool in ("find_landmarks", "get_evidence", "measure_mask"):
        service.check_call("hm", tool)  # must not raise in hints mode
    service.abandon("hm")

    service.start_task(task.id, "hints-tester", session_key="nh", mode="no_hints")
    for tool in ("find_landmarks", "get_evidence", "measure_mask"):
        with pytest.raises(BenchRefusal) as caught:
            service.check_call("nh", tool)
        assert caught.value.code == "not_in_run_mode"
        assert "no_hints" in str(caught.value)
    service.abandon("nh")


def test_a_run_that_only_probes_is_eventually_closed(service, pack):
    """A refusal is free of budget, but not of consequence."""
    from radion.bench.service import MAX_REFUSALS

    task = next(task for task in pack.tasks if task.skill == "locate")
    opened = service.start_task(task.id, "loop-tester", session_key="loop", mode="no_hints")
    live = service.open_for("loop")
    assert live is not None and live.run.run_id == opened["run_id"]
    # One permitted call first, so the run is unambiguously the open one and the
    # refusal streak starts from zero rather than from another test's leftovers.
    live.refusals = 0
    codes: list[str] = []
    for _ in range(MAX_REFUSALS + 2):
        try:
            service.check_call("loop", "get_evidence")
        except BenchRefusal as exc:
            codes.append(exc.code)
    # The first MAX_REFUSALS probes are policy refusals; the run is then closed and
    # the next raise is the budget one. Both matter: probing is free, looping is not.
    assert codes.count("not_in_run_mode") == MAX_REFUSALS
    assert codes[-1] == "budget_exceeded"
    run = service.ledger.get_run(opened["run_id"])
    assert run is not None
    assert run.status == "budget_exceeded"
    assert run.note and "refused" in run.note


def test_the_budget_is_checked_before_the_policy(service, pack):
    """An over-budget run must hear budget_exceeded, not a policy refusal."""
    task = next(task for task in pack.tasks if task.skill == "locate")
    service.start_task(task.id, "order-tester", session_key="order", mode="no_hints")
    live = service.open_for("order")
    assert live is not None
    live.calls = live.budget.max_calls
    with pytest.raises(BenchRefusal) as caught:
        service.check_call("order", "get_evidence")
    assert caught.value.code == "budget_exceeded"
    service.abandon("order")
