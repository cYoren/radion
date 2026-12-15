from __future__ import annotations

import pytest

from radion.api.reading_room import build_live_checklist, build_session_comparison
from radion.bench.ledger import JsonlLedger
from radion.bench.models import BenchCall, BenchRun


def test_jsonl_session_replays_from_cursor_and_cancel_is_idempotent(tmp_path):
    ledger = JsonlLedger(tmp_path)
    run = ledger.create_run(BenchRun(run_id="run_session", study_uid="study", agent_label="scripted"))
    ledger.append_call(
        BenchCall(run_id=run.run_id, seq=1, tool="get_acquisition", args_digest="a", result={"ok": True})
    )
    ledger.append_call(
        BenchCall(run_id=run.run_id, seq=1, tool="get_acquisition", args_digest="a", result={"ok": True})
    )
    ledger.append_call(
        BenchCall(run_id=run.run_id, seq=2, tool="draft_report", args_digest="b", result={"sections": []})
    )

    assert [call.seq for call in ledger.calls_since(run.run_id, 1)] == [2]
    assert ledger.request_cancel(run.run_id) is True
    assert ledger.request_cancel(run.run_id) is True
    assert ledger.cancel_requested(run.run_id) is True


def test_live_checklist_is_a_projection_of_trace():
    run = BenchRun(
        run_id="run_checklist",
        agent_label="scripted",
        report={
            "sections": [
                {"title": "Lungs", "items": [{"link": {"not_checked": True}}]},
            ]
        },
    )
    calls = [
        BenchCall(run_id=run.run_id, seq=1, tool="get_acquisition", args_digest="a"),
        BenchCall(run_id=run.run_id, seq=2, tool="render_view", args_digest="b"),
    ]
    checklist = build_live_checklist(run, calls)
    assert checklist["checked"]["acquisition"] is True
    assert checklist["checked"]["visual_review"] is True
    assert "report" in checklist["not_checked"]
    assert checklist["report_not_checked"] == ["Lungs"]


def test_session_comparison_reports_trace_and_finding_differences(tmp_path):
    ledger = JsonlLedger(tmp_path)
    first = ledger.create_run(
        BenchRun(
            run_id="run_first",
            study_uid="study",
            agent_label="scripted",
            findings=(
                {
                    "finding_id": "finding_a",
                    "concept": {"display": "Nodule of lung"},
                    "text": "8 mm",
                },
            ),
        )
    )
    second = ledger.create_run(
        BenchRun(
            run_id="run_second",
            study_uid="study",
            agent_label="scripted",
            findings=(),
        )
    )
    ledger.append_call(
        BenchCall(run_id=first.run_id, seq=1, tool="render_view", args_digest="a")
    )
    ledger.append_call(
        BenchCall(run_id=second.run_id, seq=1, tool="get_acquisition", args_digest="b")
    )

    comparison = build_session_comparison(ledger, "study", [first.run_id, second.run_id])

    assert comparison["run_ids"] == ["run_first", "run_second"]
    assert comparison["tool_difference"] == {
        "left_only": ["render_view"],
        "right_only": ["get_acquisition"],
    }
    assert comparison["finding_differences"][0]["key"] == "Nodule of lung#1"
    assert comparison["finding_differences"][0]["right"] is None


def test_session_comparison_pairs_run_scoped_findings_and_reports_duplicates(tmp_path):
    ledger = JsonlLedger(tmp_path)
    first = ledger.create_run(
        BenchRun(
            run_id="run_first",
            study_uid="study",
            agent_label="scripted",
            findings=(
                {"finding_id": "af_first", "concept": {"display": "Nodule"}, "text": "8 mm"},
                {"finding_id": "af_second", "concept": {"display": "Nodule"}, "text": "5 mm"},
            ),
            report={"impression": ["Two nodules", "Two nodules"]},
        )
    )
    second = ledger.create_run(
        BenchRun(
            run_id="run_second",
            study_uid="study",
            agent_label="scripted",
            findings=(
                {"finding_id": "af_other_1", "concept": {"display": "Nodule"}, "text": "8 mm"},
                {"finding_id": "af_other_2", "concept": {"display": "Nodule"}, "text": "4 mm"},
            ),
            report={"impression": ["Two nodules", "Follow-up suggested"]},
        )
    )

    comparison = build_session_comparison(ledger, "study", [first.run_id, second.run_id])

    assert [(item["left"]["text"] if item["left"] else None, item["right"]["text"] if item["right"] else None) for item in comparison["finding_differences"]] == [
        ("5 mm", None),
        (None, "4 mm"),
    ]
    assert comparison["report_differences"] == {
        "left_only": ["Two nodules"],
        "right_only": ["Follow-up suggested"],
    }


def test_session_comparison_uses_multiset_finding_diffs(tmp_path):
    ledger = JsonlLedger(tmp_path)
    first = ledger.create_run(
        BenchRun(
            run_id="run_first",
            study_uid="study",
            agent_label="scripted",
            findings=tuple(
                {"concept": {"display": "Nodule"}, "text": text} for text in ("8 mm", "9 mm")
            ),
        )
    )
    second = ledger.create_run(
        BenchRun(
            run_id="run_second",
            study_uid="study",
            agent_label="scripted",
            findings=tuple(
                {"concept": {"display": "Nodule"}, "text": text} for text in ("7 mm", "8 mm")
            ),
        )
    )

    differences = build_session_comparison(ledger, "study", [first.run_id, second.run_id])[
        "finding_differences"
    ]

    assert [(item["left"]["text"] if item["left"] else None, item["right"]["text"] if item["right"] else None) for item in differences] == [
        ("9 mm", None),
        (None, "7 mm"),
    ]


def test_session_comparison_ignores_nested_grounding_references(tmp_path):
    ledger = JsonlLedger(tmp_path)
    finding = {
        "concept": {"display": "Nodule"},
        "text": "8 mm nodule",
        "attributes": {
            "grounding": {"view_refs": ["view_left"], "evidence_refs": ["evidence_left"]},
            "measurements": [{"value": 8, "view_id": "view_left"}],
        },
    }
    first = ledger.create_run(
        BenchRun(run_id="run_first", study_uid="study", agent_label="scripted", findings=(finding,))
    )
    second_finding = {
        **finding,
        "attributes": {
            "grounding": {"view_refs": ["view_right"], "evidence_refs": ["evidence_right"]},
            "measurements": [{"value": 8, "view_id": "view_right"}],
        },
    }
    second = ledger.create_run(
        BenchRun(
            run_id="run_second", study_uid="study", agent_label="scripted", findings=(second_finding,)
        )
    )

    assert build_session_comparison(ledger, "study", [first.run_id, second.run_id])[
        "finding_differences"
    ] == []


def test_session_comparison_includes_report_section_lines(tmp_path):
    ledger = JsonlLedger(tmp_path)
    first = ledger.create_run(
        BenchRun(
            run_id="run_first",
            study_uid="study",
            agent_label="scripted",
            report={"sections": [{"name": "lungs", "lines": ["Nodule measured on slice 25."]}]},
        )
    )
    second = ledger.create_run(
        BenchRun(
            run_id="run_second",
            study_uid="study",
            agent_label="scripted",
            report={"sections": [{"name": "lungs", "lines": ["Pleura clear on reviewed slices."]}]},
        )
    )

    assert build_session_comparison(ledger, "study", [first.run_id, second.run_id])[
        "report_differences"
    ] == {
        "left_only": ["lungs: Nodule measured on slice 25."],
        "right_only": ["lungs: Pleura clear on reviewed slices."],
    }


@pytest.mark.parametrize("status", ["interrupted", "error", "budget_exceeded", "cancelled", "abandoned"])
def test_session_comparison_marks_non_completed_runs_incomplete(tmp_path, status):
    ledger = JsonlLedger(tmp_path)
    first = ledger.create_run(
        BenchRun(run_id="run_first", study_uid="study", agent_label="scripted", status=status)
    )
    second = ledger.create_run(
        BenchRun(run_id="run_second", study_uid="study", agent_label="scripted", status="answered")
    )

    comparison = build_session_comparison(ledger, "study", [first.run_id, second.run_id])

    assert comparison["incomplete"] is True

    with pytest.raises(ValueError, match="select two runs"):
        build_session_comparison(ledger, "study", [first.run_id])

    with pytest.raises(ValueError, match="does not belong"):
        build_session_comparison(ledger, "other-study", [first.run_id, second.run_id])
