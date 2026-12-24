"""Offline B3 protocol tests. Only the model transport is simulated."""

import base64
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from radion.agent.providers import Endpoint
from radion.agent.runner import _run_llm_loop
from radion.bench import instruments, subjects
from radion.bench.build_phantom import build_phantom_pack
from radion.bench.models import Budget
from radion.bench.service import BenchService, open_service
from radion.config import Settings

SUBJECT = subjects.get_subject("model:openai/fixture")


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    root = tmp_path_factory.mktemp("instruments")
    settings = Settings(
        work_dir=root / "work",
        artifacts_dir=root / "artifacts",
        bench_packs_dir=root / "packs",
        bench_private_dir=root / "private",
    )
    build_phantom_pack(root / "packs" / "phantom", settings=settings)
    return settings


@pytest.fixture
def service(settings, tmp_path):
    return open_service(
        settings.model_copy(update={"work_dir": tmp_path, "artifacts_dir": tmp_path / "artifacts"})
    )


def call(name, **args):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def reply(*calls):
    return {"role": "assistant", "tool_calls": [dict(c, id=str(i)) for i, c in enumerate(calls)]}


def final(**answer):
    return {"role": "assistant", "content": json.dumps(answer)}


@pytest.fixture
def model(monkeypatch):
    requests = []
    responses = []

    def post(url, *, json, **kwargs):
        requests.append(deepcopy(json))
        assert responses, "unexpected model turn"
        message = responses.pop(0)
        if callable(message):
            message = message(json["messages"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(
        instruments,
        "resolve_endpoint",
        lambda *a, **kw: Endpoint("fixture", "http://localhost", ""),
    )
    return requests, responses


def run(service, *, kind="scalar", mode="hints", **updates):
    pack = service.pack()
    task = next(
        t
        for t in pack.tasks
        if t.answer.kind == kind
        and t.split == "public"
        and (kind != "scalar" or t.answer.quantity == "equivalent_diameter")
    )
    task = task.model_copy(update=updates)
    tasks = tuple(task if old.id == task.id else old for old in pack.tasks)
    pack = service.install_pack(pack.model_copy(update={"tasks": tasks}))
    result = instruments._run_instruments(service, SUBJECT, pack, task, mode=mode, max_tokens=400)
    row = service.ledger.get_run(result.run_id)
    assert row.status != "open" and (row.status == "answered") == result.answered
    return row


@pytest.mark.parametrize("kind", ["scalar", "region"])
def test_phantom_scoring_and_replay_are_isolated(service, model, monkeypatch, kind):
    requests, responses = model
    answers = service.answers
    scoring = []

    def scorer_only(pack):
        assert len(requests) == 3 and not responses
        scoring.append(True)
        return answers(pack)

    monkeypatch.setattr(service, "answers", scorer_only)

    def segment(messages):
        prompt = json.loads(messages[1]["content"])
        image = messages[-1]["content"][1]["image_url"]["url"]
        assert base64.b64decode(image.split(",")[1]).startswith(b"\x89PNG")
        return reply(
            call(
                "segment_region", seed_mm=prompt["target_hint"]["point_mm"], hu_min=-250, hu_max=350
            )
        )

    def cite(messages):
        key = json.loads(messages[1]["content"])["return_key"]
        return final(**{key: json.loads(messages[-1]["content"])[key]})

    responses.extend([reply(call("render_view")), segment, cite])
    row = run(service, kind=kind)
    assert scoring and row.status == "answered", row.note
    assert row.cost["turns"] == 3 and row.cost["tokens"] == 75
    assert row.cost["images"] == 1 and row.cost["image_bytes"] > 0
    assert row.score["evidence"] and row.score["within"]
    trace = service.ledger.calls(row.run_id)
    assert [c.tool for c in trace] == ["render_view", "segment_region"]
    key = "measurement_id" if kind == "scalar" else "mask_id"
    assert row.answer[key] == trace[1].result[key]
    wire = json.dumps(requests)
    truth = answers(service.pack())[row.task_id]
    assert truth.mask not in wire and truth.source not in wire
    assert service.pack().private_root not in wire and "truth_disclosed" not in wire
    replay = service.replay(row.run_id)
    assert replay["differed"] == [] and replay["reproduced"] == replay["verified_by_rehash"] == 1


@pytest.mark.parametrize("arguments", ['{"slice_index":', "[]"])
def test_malformed_arguments_are_recorded_before_valid_call(service, model, arguments):
    malformed = call("render_view")
    malformed["function"]["arguments"] = arguments
    model[1].extend([reply(malformed, call("render_view")), final(abstain=True)])
    row = run(service)
    trace = service.ledger.calls(row.run_id)
    assert [(c.seq, c.tool, c.error_code) for c in trace] == [
        (1, "render_view", "invalid_arguments"),
        (2, "render_view", None),
    ]
    assert row.cost["calls"] == row.cost["images"] == 1
    assert trace[1].result["view_id"]


def test_reopened_run_continues_from_highest_ledger_sequence(service):
    task = service.pack().tasks[0]
    key = "resume"
    run_id = service.start_task(task.id, "fixture", session_key=key)["run_id"]
    first = service.record(key, tool="get_study", args={"study_uid": task.study})
    # A sparse trace distinguishes the last sequence from the row count.
    service.ledger.append_call(first.model_copy(update={"seq": 4}))
    reopened = BenchService(service.settings, ledger=service.ledger, packs=service.packs)
    assert reopened.open_for(key).run.run_id == run_id
    reopened.record(key, tool="render_view", args={}, error_code="invalid_arguments", bill=False)
    reopened.record(key, tool="get_study", args={"study_uid": task.study})
    reopened.abandon(key)
    assert [c.seq for c in service.ledger.calls(run_id)] == [1, 4, 5, 6]


def test_rejections_do_not_overwrite_the_next_call(service, model, monkeypatch):
    requests, responses = model
    monkeypatch.setattr(
        service.artifacts, "load_array", lambda *a: pytest.fail("foreign mask read")
    )
    responses.extend(
        [
            reply(
                call("get_evidence"),
                call("submit_answer"),
                call("render_view", study_uid="other"),
                call("measure_roi", mask_id="sha256:external"),
                call("render_view"),
            ),
            final(point_mm=[1, 2, 3]),
        ]
    )
    row = run(service, kind="point", mode="no_hints")
    assert row.status == "answered" and row.cost["calls"] == 1
    assert "target_hint" not in requests[0]["messages"][1]["content"]
    assert "get_evidence" not in str(requests[0]["tools"])
    trace = service.ledger.calls(row.run_id)
    assert [c.seq for c in trace] == [1, 2, 3, 4, 5]
    assert [c.error_code for c in trace] == [
        "not_in_run_mode",
        "not_in_run_mode",
        "study_scope_violation",
        "unknown_ref",
        None,
    ]


def test_hint_tools_cannot_fetch_observations_or_inject_a_ratio(service, model):
    requests, responses = model
    responses.extend(
        [
            reply(
                call("get_evidence"),
                call("find_landmarks"),
                call("measure_ratio", numerator=2, denominator=3),
                call("render_view", overlay_mask_id="foreign"),
            ),
            final(abstain=True),
        ]
    )
    row = run(service)
    replies = [json.loads(m["content"]) for m in requests[1]["messages"] if m["role"] == "tool"]
    assert replies[0]["observations"] == [] and replies[1] == {"items": []}
    assert replies[2:] == [{"error": "invalid_arguments"}] * 2
    assert row.cost["calls"] == 2 and row.cost["images"] == 0


def test_failed_second_render_never_resends_first_png(service, model):
    requests, responses = model
    responses.extend(
        [reply(call("render_view"), call("render_view", slice_index="bad")), final(abstain=True)]
    )
    row = run(service)
    assert row.cost["images"] == 1 and row.status == "abandoned"
    assert json.dumps(requests[-1]).count("data:image/png;base64,") == 1


def test_network_failure_is_not_retried_or_scored(service, model):
    def timeout(messages):
        raise httpx.ReadTimeout("no reply")

    model[1].append(timeout)
    row = run(service)
    assert len(model[0]) == row.cost["turns"] == 1
    assert row.status == "abandoned" and row.note == "unanswered: ReadTimeout"


def test_reading_room_still_binds_study_and_records_each_turn(settings, model, tmp_path):
    requests, responses = model
    view = tmp_path / "test.png"
    view.write_bytes(b"fixture")
    recorder = Mock(settings=settings, tokens=0, report=None, last_view_path=view)
    recorder.elapsed.return_value = 0
    recorder.call.return_value = {"view_id": "view1"}
    malformed = call("render_view")
    malformed["function"]["arguments"] = "{"
    responses.extend(
        [
            reply(malformed, call("render_view"), call("render_view", study_uid="other")),
            {"content": "finished"},
        ]
    )
    _run_llm_loop(
        recorder,
        "bound",
        request_text="Inspect",
        endpoint=Endpoint("fixture", "http://localhost", ""),
    )
    recorder.call.assert_called_once_with("render_view", study_uid="bound")
    recorder._append.assert_called_once()
    assert recorder._append.call_args.kwargs["error_code"] == "invalid_arguments"
    assert recorder.tokens == 40 and recorder.record_event.call_count == 4
    assert "study_scope_violation" in json.dumps(requests[1])
    assert json.dumps(requests[1]).count("data:image/png;base64,") == 1


@pytest.mark.parametrize(
    "answer",
    [
        final(abstain=True),
        final(value=12),
        final(measurement_id="foreign"),
        {"content": "12 mm"},
        {"content": None},
    ],
)
def test_no_invented_measurement_or_scorer_access(service, model, monkeypatch, answer):
    requests, responses = model
    monkeypatch.setattr(service, "answers", lambda pack: pytest.fail("truth accessed"))
    responses.extend([reply(call("getattr"), call("render_view")), answer])
    row = run(service)
    assert row.status == "abandoned" and not row.answer and not row.score["grade"]["passed"]
    assert service.ledger.calls(row.run_id)[0].error_code == "tool_not_allowed"
    assert len(requests) == 2 and service.scorecard()[0]["misses"] == {"abandoned": 1}
    if answer == final(abstain=True):
        assert row.note == "abstained"


@pytest.mark.parametrize(
    "budget, turns",
    [(Budget(max_images=0), 0), (Budget(max_calls=1), 1), (Budget(max_images=1), 1)],
)
def test_budget_stops_even_in_a_batch(service, model, budget, turns):
    requests, responses = model
    responses.append(reply(call("render_view"), call("render_view")))
    row = run(service, budget=budget)
    assert row.status == "budget_exceeded" and not row.answer
    assert len(requests) == turns and row.cost["images"] <= 1


def test_private_pack_stops_before_first_turn(service, model):
    service.settings.bench_private_dir = Path(service.pack().root).parent
    row = run(service)
    assert not model[0] and row.note == "restricted_study"


def test_remote_requires_separate_transmission_opt_in(service, model, monkeypatch):
    service.settings.llm_allow_external_transmission = False
    monkeypatch.setattr(
        instruments,
        "resolve_endpoint",
        lambda *a, **kw: Endpoint("fixture", "https://example.invalid", "fake"),
    )
    row = run(service)
    assert not model[0] and row.note == "external_transmission"


@pytest.mark.parametrize("setting", ["runner_max_tokens", "mcp_image_max_bytes"])
def test_runner_limits_block_delivery(service, model, setting):
    setattr(service.settings, setting, 1)
    model[1].append(reply(call("render_view")))
    row = run(service)
    assert row.status == "budget_exceeded" and not row.answer
    assert len(model[0]) == 1 and row.cost["images"] == 0


def test_hidden_hint_and_foreign_region_never_reach_scorer(service, model, monkeypatch):
    monkeypatch.setattr(service, "answers", lambda pack: pytest.fail("truth accessed"))
    model[1].extend([reply(call("render_view")), final(mask_id="sha256:external")])
    row = run(service, kind="region", split="hidden")
    assert row.note == "unknown_ref" and not row.answer
    assert "target_hint" not in model[0][0]["messages"][1]["content"]


def test_subject_dispatch_records_one_miss_per_task(service, model, monkeypatch):
    # Replace the approval boundary for this fixture. No spend flag is passed.
    def fixture_guard(service, subject, pack, *, condition, allow_spend):
        assert not allow_spend and condition == "instruments"
        return subjects.estimate_cost(subject, pack, condition=condition)

    monkeypatch.setattr(subjects, "_guard", fixture_guard)
    tasks = service.pack().tasks
    model[1].extend(final(abstain=True) for task in tasks)
    out = subjects.run_subject(service, SUBJECT, condition="instruments", dry_run=False)
    assert [r.task_id for r in out["results"]] == [task.id for task in tasks]
    assert all(r.error == "abstained" and not r.answered for r in out["results"])
    assert len(service.ledger.runs()) == len(tasks)
    assert all(row.agent_label == SUBJECT.name for row in service.ledger.runs())


def test_instruments_dry_run_has_a_distinct_receipt(service, model):
    estimate = subjects.run_subject(service, SUBJECT, condition="instruments")
    assert estimate["dry_run"] and not service.ledger.runs() and not model[0]
    assert (
        estimate["estimate"]["receipt"]
        != subjects.estimate_cost(SUBJECT, service.pack())["receipt"]
    )
