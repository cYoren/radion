#!/usr/bin/env python3
"""Smoke test a harness's MCP connection to radion, and record what worked.

``docs/integration/agents.md`` requires a per-harness check, because "it speaks
MCP" is not the same as "its tool loop can use these tools". This script does the
part that does not need an LLM: it connects as a client, lists the tools, renders
a view, measures between marks, opens and answers a benchmark task, and provokes
a deliberate refusal so the error path is exercised. It records the result as
JSON so ``docs/integration/agents.md`` can carry a verified line instead of an
assumption.

The second half — "did the *model* see the image?" — needs the harness itself. Run
the printed prompt in the harness and check that it can read the scale bar length
from the descriptor. That step is listed in the output as the manual remainder.

Usage:
    python scripts/mcp-smoke.py --dir demo-data/cxr/inbox/case-01-pneumothorax
    python scripts/mcp-smoke.py --transport http --url http://127.0.0.1:8812/mcp
    python scripts/mcp-smoke.py --harness "Claude Code" --version 2.1.323

It exits non-zero if any step that must pass does not.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path


class Report:
    """What the smoke test found, step by step."""

    def __init__(self, harness: str, version: str | None, transport: str) -> None:
        self.started = time.time()
        self.harness = harness
        self.version = version
        self.transport = transport
        self.steps: list[dict] = []
        self.image_mode = os.environ.get("RADION_MCP_IMAGE_MODE", "inline")

    def step(
        self, name: str, ok: bool, detail: str = "", *, required: bool = False, **extra: object
    ) -> bool:
        self.steps.append(
            {"step": name, "ok": bool(ok), "detail": detail, "required": required, **extra}
        )
        marker = "PASS" if ok else "FAIL"
        print(f"[{marker}] {name}" + (f": {detail}" if detail else ""))
        return ok

    @property
    def passed(self) -> bool:
        core = {"connect", "list_tools"}
        failed_core = [entry for entry in self.steps if entry["step"] in core and not entry["ok"]]
        failed_required = [
            entry for entry in self.steps if entry.get("required") and not entry["ok"]
        ]
        return not failed_core and not failed_required

    def as_dict(self) -> dict:
        return {
            "harness": self.harness,
            "version": self.version,
            "transport": self.transport,
            "image_mode": self.image_mode,
            "date": time.strftime("%Y-%m-%d", time.gmtime(self.started)),
            "passed": self.passed,
            "duration_s": round(time.time() - self.started, 2),
            "steps": self.steps,
            "manual_remainder": (
                "Confirm the model itself can read the scale bar length and the mark "
                "coordinates from the descriptor: this script proves the connection and "
                "the tools, not the model's use of them."
            ),
        }


async def run_stdio(report: Report, study_dir: str | None, task_id: str | None) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    command = os.environ.get("RADION_BIN", "radion")
    params = StdioServerParameters(
        command=command,
        args=["mcp", "--transport", "stdio"],
        env={**os.environ, "RADION_MCP_TOOLSETS": os.environ.get("RADION_MCP_TOOLSETS", "core,benchmark")},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await exercise(report, session, study_dir, task_id)


async def run_http(report: Report, url: str, study_dir: str | None, task_id: str | None) -> None:
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    api_key = os.environ.get("RADION_API_KEY") or ""
    if not api_key:
        raise SystemExit("set RADION_API_KEY first: the HTTP transport requires it")

    # The API key rides on the shared HTTP client: the transport takes a client,
    # not a header dict, so the credential is configured once here.
    async with (
        httpx2.AsyncClient(headers={"X-API-Key": api_key}, timeout=120.0) as client,
        streamable_http_client(url, http_client=client) as (read, write),
        ClientSession(read, write) as session,
    ):
        await exercise(report, session, study_dir, task_id)


async def exercise(report: Report, session, study_dir: str | None, task_id: str | None) -> None:  # noqa: ANN001
    init = await session.initialize()
    server = init.server_info
    report.step(
        "connect",
        True,
        f"server {server.name} {server.version}",
        required=True,
        protocol=init.protocol_version,
    )

    listed = await session.list_tools()
    names = sorted(tool.name for tool in listed.tools)
    report.step("list_tools", len(names) > 0, f"{len(names)} tools", required=True, tools=names)
    for required in ("render_view", "measure_distance", "get_study", "list_studies"):
        report.step(
            f"tool_present:{required}",
            required in names,
            "" if required in names else "missing from the announced tools",
        )

    prompts = await session.list_prompts()
    report.step(
        "list_prompts",
        True,
        ", ".join(prompt.name for prompt in prompts.prompts) or "none",
    )

    if study_dir:
        uid = await _prepare_study(report, session, Path(study_dir))
        if uid is None:
            return
    else:
        uid = await _pack_study(report, session)
        if uid is None:
            return
    del study_dir

    # -- render with marks, then measure between two marks -----------------
    study = await _call(session, "get_study", {"study_uid": uid})
    report.step("get_study", "study_uid" in (study or {}), str((study or {}).get("description")))

    series = await _call(session, "list_series", {"study_uid": uid})
    rows = series if isinstance(series, list) else ([series] if isinstance(series, dict) else [])
    report.step("list_series", bool(rows), f"{len(rows)} series")

    # First render to learn the field of view, then render again with two marks
    # inside it. Guessing patient coordinates is how a smoke test ends up testing
    # the out-of-volume refusal instead of the measurement.
    base = await session.call_tool("render_view", {"study_uid": uid, "window": "lung"})
    base_texts, _ = _collect(base)
    base_descriptor = next(
        (item for item in base_texts if isinstance(item, dict) and "bbox_mm" in item), None
    )
    if base_descriptor is None:
        report.step("render_view", False, "the first render returned no descriptor", required=True)
        return
    low, high = base_descriptor["bbox_mm"]
    z = (low[2] + high[2]) / 2.0
    mark_a = [low[0] + (high[0] - low[0]) * 0.35, (low[1] + high[1]) / 2.0, z]
    mark_b = [low[0] + (high[0] - low[0]) * 0.65, (low[1] + high[1]) / 2.0, z]
    rendered = await session.call_tool(
        "render_view",
        {
            "study_uid": uid,
            "window": "lung",
            "slice_index": base_descriptor["slice_index"],
            "marks_mm": [mark_a, mark_b],
        },
    )
    texts, images = _collect(rendered)
    has_image = bool(images)
    descriptor = next(
        (item for item in texts if isinstance(item, dict) and "view_id" in item), None
    )
    report.step(
        "render_view",
        descriptor is not None,
        "descriptor returned" if descriptor else "no descriptor in the result",
        required=True,
        image_delivered=has_image,
        view_id=(descriptor or {}).get("view_id"),
        marks=[mark.get("mark_id") for mark in (descriptor or {}).get("marks", [])],
        scale_bar_mm=(descriptor or {}).get("scale_bar_mm"),
    )
    report.step(
        "image_delivery",
        has_image or report.image_mode != "inline",
        f"mode {report.image_mode}: "
        + ("image content received" if has_image else "no image content (expected for this mode)"),
        required=True,
    )

    marks = [mark.get("mark_id") for mark in (descriptor or {}).get("marks", [])]
    if len(marks) >= 2:
        measured = await _call(
            session,
            "measure_distance",
            {"study_uid": uid, "mark_ids": marks[:2], "view_id": descriptor.get("view_id")},
        )
        ok = isinstance(measured, dict) and bool(measured.get("measurement_id"))
        report.step(
            "measure_distance",
            ok,
            f"{measured.get('mm'):.2f} mm" if ok else "no measurement id",
            required=True,
            measurement_id=(measured or {}).get("measurement_id"),
        )
        if ok and descriptor:
            expected = _distance_between_marks(descriptor, marks[:2])
            if expected is not None:
                error = abs(float(measured["mm"]) - expected)
                report.step(
                    "measure_distance_matches_marks",
                    error < 0.5,
                    f"measured {measured['mm']:.2f} mm vs marks {expected:.2f} mm",
                )
    else:
        report.step("measure_distance", False, "the descriptor carried no marks")

    # -- a deliberate refusal ---------------------------------------------
    refusal = await session.call_tool("measure_distance", {"study_uid": "not-a-study"})
    text = " ".join(
        item.text for item in refusal.content if getattr(item, "type", None) == "text"
    )
    report.step(
        "refusal",
        bool(refusal.is_error),
        text[:160] or "(no message)",
        required=True,
        error_body=_try_json(text),
    )

    # -- benchmark end to end ---------------------------------------------
    if task_id and "start_task" in names:
        await _benchmark(report, session, task_id)


async def _benchmark(report: Report, session, task_id: str) -> None:  # noqa: ANN001
    started = await _call(
        session, "start_task", {"task_id": task_id, "agent_label": "smoke-test", "mode": "hints"}
    )
    ok = bool(started and started.get("run_id"))
    report.step(
        "start_task",
        ok,
        f"{task_id} in {(started or {}).get('budget')}",
        required=True,
        run_id=(started or {}).get("run_id"),
        answer_kind=((started or {}).get("answer") or {}).get("kind"),
    )
    if not ok:
        report.step("submit_answer", False, "no run to answer")
        return

    study_uid = started["study_uid"]
    kind = (started.get("answer") or {}).get("kind")
    hint = started.get("target_hint") or {}
    if kind == "point":
        # A locate task gives no hint on purpose, so the smoke test submits the
        # middle of the field of view: the point of this step is that the answer
        # path works and a score comes back, not that the guess is right.
        point = (hint or {}).get("point_mm")
        if point is None:
            view = await session.call_tool(
                "render_view", {"study_uid": study_uid, "window": "auto"}
            )
            texts, _ = _collect(view)
            descriptor = next(
                (item for item in texts if isinstance(item, dict) and "bbox_mm" in item), None
            )
            if descriptor:
                low, high = descriptor["bbox_mm"]
                point = [
                    (low[0] + high[0]) / 2.0,
                    (low[1] + high[1]) / 2.0,
                    (low[2] + high[2]) / 2.0,
                ]
        answer = await _call(
            session,
            "submit_answer",
            {"run_id": started["run_id"], "point": point},
        )
    elif kind == "scalar":
        point = (hint or {}).get("point_mm") or (0.0, 0.0, 0.0)
        segmented = await _call(
            session,
            "segment_region",
            {
                "study_uid": study_uid,
                "hu_min": -250.0,
                "hu_max": 250.0,
                "seed_mm": point,
                "max_radius_mm": 30.0,
            },
        )
        if not segmented:
            report.step("submit_answer", False, "the smoke test could not segment a region")
            return
        answer = await _call(
            session,
            "submit_answer",
            {"run_id": started["run_id"], "measurement_id": segmented["measurement_id"]},
        )
    else:
        report.step("submit_answer", False, f"the smoke test does not answer {kind} tasks")
        return
    report.step(
        "submit_answer",
        bool(answer and answer.get("status")),
        json.dumps((answer or {}).get("score") or (answer or {}).get("status"), default=str)[:200],
        truth_disclosed=(answer or {}).get("truth_disclosed"),
    )

    scorecard = await _call(session, "get_scorecard", {"agent_label": "smoke-test"})
    rows = scorecard if isinstance(scorecard, list) else [scorecard] if scorecard else []
    report.step("get_scorecard", bool(rows), f"{len(rows)} row(s)")


async def _pack_study(report: Report, session) -> str | None:  # noqa: ANN001
    """Use a study from an installed task pack: no analysis, no archive, no setup."""
    payload = await _call(session, "list_tasks", {"limit": 1})
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = [payload]
    else:
        rows = []
    rows = [row for row in rows if isinstance(row, dict) and "task_id" in row]
    if not rows:
        report.step(
            "pack_study",
            False,
            "no pack study available: pass --dir, or install a pack with "
            "'radion bench build-phantom'",
            required=True,
        )
        return None
    started = await _call(
        session,
        "start_task",
        {"task_id": task_id(rows), "agent_label": "smoke-study", "mode": "no_hints"},
    )
    if not started or "run_id" not in started:
        report.step("pack_study", False, "start_task returned nothing", required=True)
        return None
    # The discovery run is closed by answering it for real below; a run left open
    # would be superseded silently by the next start_task, which would make this
    # step untrustworthy.
    hint = (started.get("target_hint") or {}).get("point_mm")
    if hint:
        await _call(session, "submit_answer", {"run_id": started["run_id"], "point": hint})
    report.step(
        "pack_study",
        True,
        f"{started.get('task_id')} on {started.get('study_uid')}",
        required=True,
    )
    return started.get("study_uid")


async def _prepare_study(report: Report, session, directory: Path) -> str | None:  # noqa: ANN001
    """Ingest and analyse the directory so the tools have a study to work on."""
    import subprocess

    if not directory.is_dir():
        report.step("prepare_study", False, f"{directory} is not a directory", required=True)
        return None
    binary = os.environ.get("RADION_BIN", "radion")
    # `ingest` registers the study and prints its uid; `analyse` then produces the
    # evidence the harness tools read. Two steps, so the uid is unambiguous.
    ingest = subprocess.run(  # noqa: S603
        [binary, "ingest", "--dir", str(directory)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    result = subprocess.run(  # noqa: S603
        [binary, "analyse", "--dir", str(directory), "--no-export"],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    del ingest
    if result.returncode != 0:
        report.step(
            "prepare_study", False, (result.stderr or result.stdout)[-300:], required=True
        )
        return None
    uid = None
    for line in result.stdout.splitlines():
        if line.startswith("study "):
            uid = line.split(maxsplit=1)[1].strip()
            break
    report.step(
        "prepare_study", uid is not None, uid or "no study uid in the output", required=True
    )
    return uid


def task_id(rows: list[dict]) -> str:
    """The first usable task id: a point task is cheapest for a smoke test."""
    preferred = [row for row in rows if row.get("skill") == "locate"]
    return (preferred or rows)[0]["task_id"]


def _describe(exc: BaseException) -> str:
    """The innermost message of an exception, including any ExceptionGroup leaves."""
    leaves: list[BaseException] = [exc]
    while True:
        nested = [item for leaf in leaves for item in getattr(leaf, "exceptions", ())]
        if not nested:
            break
        leaves = nested
    return " | ".join(f"{type(leaf).__name__}: {leaf}" for leaf in leaves[:3])


def _distance_between_marks(descriptor: dict, mark_ids: list[str]) -> float | None:
    import math

    points = {mark["mark_id"]: mark["point_mm"] for mark in descriptor.get("marks", [])}
    if not all(mark_id in points for mark_id in mark_ids):
        return None
    a, b = (points[mark_id] for mark_id in mark_ids)
    return math.dist(a, b)


def _try_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _collect(session_result) -> tuple[list, list]:  # noqa: ANN001
    """Split a tool result into decoded text blocks and image blocks.

    The SDK serialises a list result as one text block per element, so a caller
    that reads only the first block sees one row where there were fifty.
    """
    texts: list = []
    images: list = []
    for item in session_result.content:
        kind = getattr(item, "type", None)
        if kind == "image":
            images.append(item)
        elif kind == "text":
            payload = _try_json(item.text)
            texts.append(payload if payload is not None else item.text)
    if not texts and session_result.structured_content:
        texts.append(session_result.structured_content)
    return texts, images


async def _call(session, name: str, arguments: dict):  # noqa: ANN001, ANN202
    """Call a tool and return its payload: a dict, a list, or None.

    A flat list of dicts comes back as one dict per element, so it is re-joined
    into a list; anything else is returned as-is.
    """
    result = await session.call_tool(name, arguments)
    texts, _images = _collect(result)
    if not texts:
        return None
    dicts = [item for item in texts if isinstance(item, dict)]
    if len(dicts) == len(texts) and len(texts) > 1:
        return texts  # a list result, one dict per row
    if not dicts:
        return None
    return dicts[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mcp-smoke", description="Smoke test an MCP connection to radion"
    )
    parser.add_argument("--transport", default="stdio", choices=["stdio", "http"])
    parser.add_argument("--url", default="http://127.0.0.1:8812/mcp")
    parser.add_argument("--dir", default=None, help="a DICOM directory to analyse first")
    parser.add_argument("--task", default=None, help="a benchmark task id to answer end to end")
    parser.add_argument("--harness", default="unknown", help="which harness this is")
    parser.add_argument("--version", default=None, help="the harness version")
    parser.add_argument("--out", default=None, help="write the JSON report here")
    args = parser.parse_args(argv)

    report = Report(args.harness, args.version, args.transport)
    try:
        if args.transport == "stdio":
            asyncio.run(run_stdio(report, args.dir, args.task))
        else:
            asyncio.run(run_http(report, args.url, args.dir, args.task))
    except BaseException as exc:  # noqa: BLE001 - the report is the output, not a traceback
        # anyio raises an ExceptionGroup whose leaves carry the real message; a
        # bare repr hides the cause and the report becomes useless.
        report.step("connect", False, _describe(exc))

    payload = report.as_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nwrote {args.out}")
    print(
        f"\n{report.harness} {report.version or ''}: "
        + ("PASS" if report.passed else "FAIL")
        + f" over {len(report.steps)} checks"
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
