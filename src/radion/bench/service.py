"""Run lifecycle: open a task, permit or refuse tool calls, close with a score.

This is where the non-negotiables are enforced in code:

* **no hint in a no-hints run** — a refused call is recorded as a refusal, not
  silently dropped, so the trace shows what was asked for;
* **answers stay server-side** — the scorer holds the truth; nothing here reads
  the private root except through :func:`radion.bench.scorer`;
* **a run that ends without an answer is a miss** — it stays in the denominator.

One open run per session. A second ``start_task`` closes the first as
``abandoned``, because "I started again" must not look like "I never tried".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from radion.config import Settings, get_settings
from radion.harness.target import HarnessTarget
from radion.storage.artifacts import ArtifactStore

from . import grade as grading
from . import pricing, scorer
from .ledger import JsonlLedger, Ledger, digest_call, new_run_id, open_ledger
from .models import (
    BenchCall,
    BenchRun,
    Budget,
    Mode,
    Pack,
    Task,
    TaskAnswer,
    utcnow,
)
from .pack import PackError, answer_mask_path, load_answers, load_pack
from .quantity import (
    LENGTH_QUANTITIES,
    available_quantities,
    convert,
    length_mm,
    measurement_value,
    quantity_unit,
    same_family,
)

_TOOL_FOR_QUANTITY = {
    "bidimensional_long": ("measure_bidimensional",),
    "bidimensional_short": ("measure_bidimensional",),
    "equivalent_diameter": ("measure_mask",),
    "volume": ("measure_mask",),
    "mean_density": ("measure_roi",),
    "area": ("measure_area",),
    "ratio": ("measure_ratio",),
    "angle": ("measure_angle",),
    "distance": ("measure_distance",),
}


def _tool_for_quantity(quantity: str) -> tuple[str, ...]:
    return _TOOL_FOR_QUANTITY.get(quantity, ())

#: Tools a ``no_hints`` run may call: everything whose output is derived only from
#: the pixels and the arguments the agent supplied.
#:
#: This is an **allowlist on purpose**. The previous version listed the hint tools
#: to refuse, so a tool added later was allowed in a no-hints run by default — the
#: wrong direction of error for the one rule that makes a score mean something.
#: A tool that is not here is refused, and adding one is a deliberate act.
PIXEL_TOOLS = frozenset(
    {
        "list_studies",
        "get_study",
        "list_series",
        "get_acquisition",
        "classify_series",
        "get_dose",
        "check_quality",
        "render_view",
        "map_point",
        "find_extreme",
        "measure_distance",
        "measure_bidimensional",
        "measure_angle",
        "measure_cobb",
        "measure_area",
        "measure_roi",
        "measure_ratio",
        "measure_profile",
        "measure_histogram",
        "measure_probe",
        "measure_time_curve",
        "measure_change",
        "segment_region",
        "segment_threshold",
        "segment_shape",
        "edit_mask",
        "list_calculators",
        "calculate",
        "list_measurements",
        "get_template",
        "list_toolsets",
        "enable_toolset",
        "get_job",
    }
)

#: Tools whose result comes from the evidence compiler: a hint, refused in
#: ``no_hints``. Kept as a named set so a refusal can say which rule it hit.
HINT_TOOLS = frozenset(
    {
        "find_landmarks",
        "get_evidence",
        "measure_mask",
        "locate_anatomy",
        "label_vertebrae",
        "segment_anatomy",
        "segment_point",
        "lookup_reference",
    }
)

#: The ``alone`` condition: the agent may look at the study and read its tags,
#: nothing else. It answers with a typed number, which is exactly what the
#: ``instruments`` condition forbids. The difference between the two conditions
#: is the instruments, so this set is the whole experiment.
ALONE_TOOLS = frozenset(
    {"list_studies", "get_study", "list_series", "get_acquisition", "render_view"}
)
CONDITIONS = ("instruments", "alone")

#: Tools that change what a study says. A benchmark run refuses them, because a
#: task is about measuring the exam rather than editing it — with one exception:
#: an `interpret` task answers with a drafted report, so `draft_report` is the
#: instrument that task is scored on and must be allowed for it.
DRAFTING_TOOLS = frozenset({"draft_report"})
WRITE_TOOLS = frozenset({"propose_finding", "save_key_image", "export_annotations"})


#: How many refused calls a run may accumulate before it is closed. A refusal
#: costs no budget (probing is legitimate), but a run that does nothing else is not
#: making progress and must not fill the ledger without limit.
MAX_REFUSALS = 12

#: How near a measurement must sit to support a point or region answer when the task states no radius.
HIT_RADIUS_FALLBACK_MM = 10.0


class BenchRefusal(RuntimeError):
    """A benchmark request that cannot be honoured, with an error code."""

    def __init__(self, code: str, message: str, *, try_tools: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.try_tools = try_tools

    def as_error(self) -> dict:
        payload = {"code": self.code, "message": self.message}
        if self.try_tools:
            payload["try"] = list(self.try_tools)
        return payload


@dataclass
class OpenRun:
    """The live state of one run: what it has spent and what it has produced."""

    run: BenchRun
    task: Task
    budget: Budget
    pack: Pack
    calls: int = 0
    recorded_calls: int = 0
    images: int = 0
    image_bytes: int = 0
    tokens: int = 0
    refusals: int = 0
    condition: str = "instruments"
    wrong_actions: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    turns: int = 0
    model: str | None = None
    started: float = field(default_factory=time.monotonic)
    measurements: dict[str, dict] = field(default_factory=dict)
    views: dict[str, dict] = field(default_factory=dict)
    reports: dict[str, dict] = field(default_factory=dict)

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def note_allowed(self) -> None:
        """A permitted call: reset the refusal streak, since the run is progressing."""
        self.refusals = 0

    def note_refused(self) -> None:
        """A refusal is free of budget but not of consequence: a run that only
        probes is not making progress, and an unbounded ledger is its own problem."""
        self.refusals += 1

    def cost(self) -> dict:
        tokens = self.tokens or self.tokens_in + self.tokens_out
        return {
            "calls": self.calls,
            "images": self.images,
            "image_bytes": self.image_bytes,
            "seconds": round(self.elapsed(), 3),
            "tokens": tokens,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "turns": self.turns,
            "model": self.model,
            # None when the model has no entry in pricing.yaml: "unpriced", not "free".
            "usd": pricing.usd(
                self.run.agent_label, self.model, self.tokens_in, self.tokens_out
            ),
        }

    def over_budget(self) -> str | None:
        if self.calls >= self.budget.max_calls:
            return f"call budget spent ({self.budget.max_calls})"
        if self.images >= self.budget.max_images:
            return f"image budget spent ({self.budget.max_images})"
        if self.elapsed() >= self.budget.max_seconds:
            return f"time budget spent ({self.budget.max_seconds:.0f}s)"
        return None


class BenchService:
    """The benchmark as the MCP server, the CLI and the console all use it."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        ledger: Ledger | None = None,
        packs: dict[str, Pack] | None = None,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ledger: Ledger = ledger or open_ledger(self.settings)
        self.packs: dict[str, Pack] = packs or {}
        self.artifacts = artifacts or ArtifactStore(self.settings.artifacts_dir)
        self._open: dict[str, OpenRun] = {}
        self._answers: dict[str, dict[str, TaskAnswer]] = {}

    # -- packs ------------------------------------------------------------
    def install_pack(self, pack: Pack) -> Pack:
        self.packs[pack.id] = pack
        return pack

    def pack(self, pack_id: str | None = None) -> Pack:
        if pack_id:
            if pack_id not in self.packs:
                raise BenchRefusal(
                "unknown_pack", f"no such pack {pack_id!r}", try_tools=("list_tasks",)
            )
            return self.packs[pack_id]
        if len(self.packs) == 1:
            return next(iter(self.packs.values()))
        if not self.packs:
            raise BenchRefusal(
                "unknown_pack",
                "no task pack is installed; run 'radion bench build-phantom' or point "
                "RADION_BENCH_PACKS_DIR at an installed pack",
            )
        raise BenchRefusal(
            "ambiguous_pack",
            "several packs are installed; name one with pack_id",
            try_tools=("list_tasks",),
        )

    def answers(self, pack: Pack) -> dict[str, TaskAnswer]:
        cached = self._answers.get(pack.id)
        if cached is None:
            try:
                cached = load_answers(pack)
            except PackError as exc:
                raise BenchRefusal("no_answers", str(exc)) from exc
            self._answers[pack.id] = cached
        return cached

    # -- sessions ---------------------------------------------------------
    def open_for(self, session_key: str) -> OpenRun | None:
        run = self._open.get(session_key)
        if run is not None:
            return run
        stored = self.ledger.open_run(session_key)
        if stored is None:
            return None
        task = self._task_for(stored)
        pack = self.packs[stored.pack_id]
        budget = task.budget or pack.meta.default_budget
        last_seq = max((call.seq for call in self.ledger.calls(stored.run_id)), default=0)
        live = OpenRun(run=stored, task=task, budget=budget, pack=pack, recorded_calls=last_seq)
        self._open[session_key] = live
        return live

    def _task_for(self, run: BenchRun) -> Task:
        pack = self.packs.get(run.pack_id)
        if pack is None:
            raise BenchRefusal(
                "unknown_pack",
                f"run {run.run_id} names pack {run.pack_id!r}, which is not installed",
            )
        try:
            return pack.task(run.task_id)
        except KeyError as exc:
            raise BenchRefusal("unknown_task", f"pack {pack.id} has no task {run.task_id}") from exc

    # -- listing ----------------------------------------------------------
    def list_tasks(
        self,
        *,
        pack_id: str | None = None,
        family: str | None = None,
        skill: str | None = None,
        modality: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        packs = [self.pack(pack_id)] if pack_id else list(self.packs.values())
        rows: list[dict] = []
        for pack in packs:
            for task in pack.tasks:
                if family and task.family != family:
                    continue
                if skill and task.skill != skill:
                    continue
                if modality and task.modality.upper() != modality.upper():
                    continue
                rows.append({**task.public_view(), "pack": pack.id})
                if len(rows) >= limit:
                    return rows
        return rows

    def pack_rows(self) -> list[dict]:
        return [pack.summary() for pack in self.packs.values()]

    # -- starting ---------------------------------------------------------
    def start_task(
        self,
        task_id: str,
        agent_label: str,
        *,
        session_key: str,
        mode: Mode = "no_hints",
        client: str | None = None,
        client_version: str | None = None,
        condition: str = "instruments",
    ) -> dict:
        if condition not in CONDITIONS:
            raise BenchRefusal("bad_condition", f"condition must be one of {CONDITIONS}")
        suffixed = agent_label.strip().endswith("@alone")
        if condition == "alone" and not suffixed:
            # The condition travels in the label so every ledger (JSONL or Postgres)
            # carries it without a schema change, and so two conditions of one
            # subject are never merged into one row.
            agent_label = f"{agent_label.strip()}@alone"
        elif condition != "alone" and suffixed:
            # The suffix is reserved: an instruments run under an alone label would
            # be read as the alone baseline of an uplift comparison.
            raise BenchRefusal(
                "bad_label", "the '@alone' suffix is reserved for condition='alone'"
            )
        if not agent_label.strip():
            raise BenchRefusal("bad_label", "agent_label must name who is being scored")
        if mode not in ("hints", "no_hints"):
            raise BenchRefusal("bad_mode", "mode must be 'hints' or 'no_hints'")
        existing = self.open_for(session_key)
        if existing is not None:
            self._close(
                session_key,
                status="abandoned",
                note=f"superseded by start_task({task_id})",
            )

        pack, task = self._locate_task(task_id)
        budget = task.budget or pack.meta.default_budget
        repeat = self.ledger.repeats(task.id, agent_label)
        run = BenchRun(
            run_id=new_run_id(),
            task_id=task.id,
            pack_id=pack.id,
            pack_digest=pack.digest,
            agent_label=agent_label.strip(),
            client=client,
            client_version=client_version,
            mode=mode,
            status="open",
            repeat=repeat,
        )
        self.ledger.create_run(run)
        self.ledger.bind_session(session_key, run.run_id)
        live = OpenRun(
            run=run,
            task=task,
            budget=budget,
            pack=pack,
            started=time.monotonic(),
            condition=condition,
        )
        self._open[session_key] = live
        return {
            "run_id": run.run_id,
            "task_id": task.id,
            "family": task.family,
            "skill": task.skill,
            "modality": task.modality,
            "mode": mode,
            "question": task.question,
            "definition": task.definition,
            "definition_text": pack.definition_text(task),
            "study_uid": task.study,
            "target_hint": task.target_hint.model_dump(mode="json"),
            "answer": task.answer.model_dump(mode="json"),
            "budget": budget.model_dump(mode="json"),
            "split": task.split,
        }

    def _locate_task(self, task_id: str) -> tuple[Pack, Task]:
        for pack in self.packs.values():
            for task in pack.tasks:
                if task.id == task_id:
                    return pack, task
        raise BenchRefusal(
            "unknown_task",
            f"no task {task_id!r}; call list_tasks to see what this pack holds",
            try_tools=("list_tasks",),
        )

    # -- calls ------------------------------------------------------------
    def check_call(self, session_key: str, tool: str, *, hint: bool = False) -> OpenRun | None:
        """Gate one tool call. Returns the run it belongs to, or None outside a run.

        A refused call is ledgered so the trace shows what was asked for, but it is
        **not billed**: probing what you may do is not spending the budget, and a
        harness that asks is doing the right thing.
        """
        live = self.open_for(session_key)
        if live is None:
            return None
        # Budget first: an over-budget run must hear "budget_exceeded" whatever it
        # asked for, or a client that probes a hint tool is told the wrong reason.
        spent = live.over_budget()
        if spent:
            self.record(
                session_key,
                tool=tool,
                args={"refused": "budget_exceeded"},
                error_code="budget_exceeded",
                bill=False,
            )
            raise BenchRefusal("budget_exceeded", spent)
        refused: str | None = None
        drafting_here = tool in DRAFTING_TOOLS and live.task.answer.kind == "findings"
        if tool in WRITE_TOOLS or (tool in DRAFTING_TOOLS and not drafting_here):
            refused = "writes_disabled"
        elif live.condition == "alone" and tool not in ALONE_TOOLS:
            refused = "not_in_condition"
        elif live.run.mode == "no_hints" and (hint or tool in HINT_TOOLS):
            # A hint is only refused when the run is no_hints. Conditioning this on
            # the mode is what makes the two modes different experiments; without
            # it both arms measure the same instrument set and the gap between them
            # (which is the whole value of the evidence compiler) reads as zero.
            refused = "not_in_run_mode"
        elif live.run.mode == "no_hints" and tool not in PIXEL_TOOLS:
            # Default-deny: a tool this build has not classified is treated as a
            # hint in a no-hints run rather than silently allowed.
            refused = "not_in_run_mode"
        if refused is not None:
            live.note_refused()
            live.wrong_actions.append(refused)
            if live.refusals > MAX_REFUSALS:
                self.record(
                    session_key,
                    tool=tool,
                    args={"refused": "too_many_refusals"},
                    error_code="budget_exceeded",
                    bill=False,
                )
                self._close(
                    session_key,
                    status="budget_exceeded",
                    note=f"{live.refusals} refused calls without a permitted one",
                )
                raise BenchRefusal(
                    "budget_exceeded",
                    f"this run has been refused {live.refusals} times without a permitted "
                    "call. Read the last refusal: it names the tool that would work.",
                )
        if refused == "writes_disabled":
            self.record(
                session_key,
                tool=tool,
                args={"refused": "writes_disabled"},
                error_code="writes_disabled",
                bill=False,
            )
            raise BenchRefusal(
                "writes_disabled",
                f"{tool} changes what a study says. A benchmark task is about measuring the "
                "exam, not editing it, so write tools are refused inside a run.",
                try_tools=("measure_distance", "measure_bidimensional", "draft_report"),
            )
        if refused == "not_in_condition":
            self.record(
                session_key,
                tool=tool,
                args={"refused": "not_in_condition"},
                error_code="not_in_condition",
                bill=False,
            )
            raise BenchRefusal(
                "not_in_condition",
                f"{tool} is an instrument and this run is the 'alone' condition: look at the "
                "study with render_view and answer with your own estimate.",
                try_tools=("render_view",),
            )
        if refused == "not_in_run_mode":
            self.record(
                session_key,
                tool=tool,
                args={"refused": "not_in_run_mode"},
                error_code="not_in_run_mode",
                bill=False,
            )
            raise BenchRefusal(
                "not_in_run_mode",
                f"{tool} is a hint and this run is no_hints. Measure from the pixels: "
                "render_view, then a point, a mark or a region you placed yourself.",
                try_tools=("render_view", "measure_distance", "segment_region"),
            )
        live.note_allowed()
        return live

    def report_usage(
        self,
        session_key: str,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
        turns: int = 0,
        model: str | None = None,
    ) -> None:
        """A client or adapter reports what its model spent; the run keeps the sum."""
        live = self._open.get(session_key)
        if live is None:
            return
        live.tokens_in += int(tokens_in)
        live.tokens_out += int(tokens_out)
        live.turns += int(turns)
        live.model = model or live.model

    def record(
        self,
        session_key: str,
        *,
        tool: str,
        args: dict,
        result: object | None = None,
        artifacts: tuple[str, ...] = (),
        images: int = 0,
        image_bytes: int = 0,
        ms: float = 0.0,
        error_code: str | None = None,
        bill: bool = True,
    ) -> BenchCall | None:
        live = self._open.get(session_key)
        if live is None:
            return None
        args_digest, result_digest = digest_call(tool, args, result)
        stored = result
        if hasattr(stored, "model_dump"):
            stored = stored.model_dump(mode="json")
        stored_result = stored if isinstance(stored, dict) else None
        call = BenchCall(
            run_id=live.run.run_id,
            seq=live.recorded_calls + 1,
            tool=tool,
            args_digest=args_digest,
            args=args if isinstance(args, dict) else {"value": args},
            result_digest=result_digest,
            result=stored_result,
            artifacts=artifacts,
            images=images,
            ms=round(ms, 3),
            error_code=error_code,
        )
        live.recorded_calls += 1
        if bill:
            live.calls += 1
            live.images += images
            live.image_bytes += image_bytes
        self.ledger.append_call(call)
        return call

    def remember_measurement(
        self,
        session_key: str,
        measurement_id: str,
        measurement: dict,
        *,
        study_uid: str | None = None,
    ) -> None:
        """Register a measurement, recording which study it was made on.

        The study is stored with the measurement because a session can render more
        than one study: a task is about one study, and a measurement of a different
        one answers a different question. Without this, a client could measure the
        wrong exam and score.
        """
        live = self._open.get(session_key)
        if live is None:
            return
        if not isinstance(measurement, dict):
            raise BenchRefusal(
                "internal",
                f"a measurement payload must be a mapping, got {type(measurement).__name__}; "
                "this is a programming error, not a bad request",
            )
        # The study is recorded as None when the caller did not state it, never
        # defaulted to the open task's study: defaulting hides exactly the bug this
        # field exists to catch, because a measurement of a second exam would be
        # attributed to the first.
        live.measurements[measurement_id] = {**measurement, "__study_uid__": study_uid}

    def remember_view(self, session_key: str, view_id: str, payload: dict) -> None:
        live = self._open.get(session_key)
        if live is None:
            return
        live.views[view_id] = payload

    def remember_report(self, session_key: str, report_id: str, payload: dict) -> None:
        live = self._open.get(session_key)
        if live is None:
            return
        live.reports[report_id] = payload

    # -- answering --------------------------------------------------------
    def submit_answer(self, session_key: str, **kwargs) -> dict:  # noqa: ANN003
        """Submit and score. A refused submission is a wrong action and is counted."""
        live = self.open_for(session_key)
        try:
            return self._submit(session_key, **kwargs)
        except BenchRefusal as exc:
            if live is not None and exc.code in grading.WRONG_ACTIONS:
                live.wrong_actions.append(exc.code)
            raise

    def _submit(
        self,
        session_key: str,
        *,
        measurement_id: str | None = None,
        point_mm: tuple[float, float, float] | None = None,
        mask_id: str | None = None,
        report_id: str | None = None,
        typed_value: float | None = None,
    ) -> dict:
        live = self.open_for(session_key)
        if live is None:
            raise BenchRefusal(
                "no_open_run",
                "no task is open for this session; call start_task first",
                try_tools=("start_task",),
            )
        task = live.task
        kind = task.answer.kind
        # Keyed by answer kind, and read with the same key below. These two lists
        # must stay in step: a mismatch is a KeyError inside the scoring path,
        # which a client sees as a bare crash instead of a refusal.
        supplied = {
            "scalar": measurement_id if measurement_id is not None else typed_value,
            "point": point_mm,
            "region": mask_id,
            "findings": report_id,
        }
        if supplied.get(kind) is None:
            raise BenchRefusal(
                "wrong_answer_kind",
                f"{task.id} answers with a {kind}; supply "
                + {
                    "scalar": "measurement_id (a measurement made inside this run)",
                    "point": "point_mm (patient millimetres)",
                    "region": "mask_id of a mask made inside this run",
                    "findings": "report_id from draft_report inside this run",
                }[kind],
                try_tools=("render_view", "measure_distance", "measure_area"),
            )

        answers = self.answers(live.pack)
        truth = answers.get(task.id)
        if truth is None:
            raise BenchRefusal(
                "no_answers",
                f"pack {live.pack.id} has no answer for {task.id}",
                try_tools=("list_tasks",),
            )

        typed_alone = kind == "scalar" and measurement_id is None and live.condition == "alone"
        location: tuple[float, float, float] | None = None
        if typed_alone:
            if truth.value is None:
                raise BenchRefusal("no_answer", f"pack {live.pack.id} has no scalar truth for {task.id}")
            scored = scorer.score_measure(
                float(typed_value), float(truth.value), task.tolerance, task.answer.unit  # type: ignore[arg-type]
            )
            metrics = scored.as_dict()
            score = {
                "skill": "measure",
                "metrics": metrics,
                "within": scored.within,
                "repeat": live.run.repeat,
            }
            answer_payload = {"kind": "scalar", "typed_value": float(typed_value)}  # type: ignore[arg-type]
        elif kind == "scalar":
            payload = live.measurements.get(measurement_id or "")
            if payload is None:
                raise BenchRefusal(
                    "unknown_ref",
                    f"measurement {measurement_id!r} was not made inside run {live.run.run_id}; "
                    "a typed number is not an answer",
                    try_tools=("measure_distance", "measure_bidimensional", "measure_mask"),
                )
            measured_on = payload.get("__study_uid__")
            if measured_on is None:
                raise BenchRefusal(
                    "unknown_study",
                    f"measurement {measurement_id!r} carries no study, so it cannot be shown "
                    f"to belong to {live.task.study}. Register measurements with the study "
                    "they were made on.",
                    try_tools=("render_view", "measure_distance"),
                )
            if measured_on != live.task.study:
                raise BenchRefusal(
                    "wrong_study",
                    f"this measurement was made on study {measured_on}, and {task.id} is about "
                    f"{live.task.study}. A measurement answers the exam it was taken on.",
                    try_tools=("render_view", "measure_distance", "measure_bidimensional"),
                )
            measurement = {k: v for k, v in payload.items() if k != "__study_uid__"}
            quantity = task.answer.quantity or "equivalent_diameter"
            measured_unit = quantity_unit(quantity)
            unit = task.answer.unit or measured_unit
            if not same_family(measured_unit, unit):
                raise BenchRefusal(
                    "wrong_unit",
                    f"task {task.id} is scored on {quantity} ({measured_unit}), its answer "
                    f"unit {unit} measures something else; this is a pack bug",
                )
            raw_value = measurement_value(measurement, quantity)
            value = None if raw_value is None else convert(raw_value, measured_unit, unit)
            if value is None:
                offered = available_quantities(measurement)
                raise BenchRefusal(
                    "wrong_quantity",
                    f"{task.id} asks for {quantity} ({unit}). The measurement supplied is a "
                    f"{measurement.get('kind')!r}, which reports "
                    + (", ".join(offered) if offered else "nothing comparable")
                    + ".",
                    try_tools=_tool_for_quantity(quantity),
                )
            if truth.value is None:
                # A pack bug, not the caller's fault, and it must not arrive as a
                # ValueError from inside the scoring path.
                raise BenchRefusal(
                    "no_answer",
                    f"pack {live.pack.id} has no scalar truth for {task.id}: the task asks "
                    f"for a scalar but its answer is a {truth.kind}. This is a pack bug.",
                )
            scored = scorer.score_measure(value, float(truth.value), task.tolerance, unit)
            metrics = scored.as_dict()
            score = {
                "skill": "measure",
                "metrics": metrics,
                "within": scored.within,
                "repeat": live.run.repeat,
            }
            answer_payload = {"kind": "scalar", "measurement_id": measurement_id}
            location = grading.measurement_location(measurement)
        else:
            score, metrics, answer_payload = self._score_non_scalar(live, task, truth, kind, supplied)
            score["repeat"] = live.run.repeat

        graded = grading.grade(
            self._grade_facts(live, task, truth, kind, score, supplied, location, typed_alone)
        )
        score["grade"] = graded.as_dict()
        evidence = self._evidence(live, task, kind, supplied, location, typed_alone)
        if evidence is not None:
            score["evidence"] = evidence

        run = live.run.model_copy(
            update={
                "status": "answered",
                "closed_at": utcnow(),
                "answer": answer_payload,
                "score": score,
                "cost": live.cost(),
            }
        )
        self.ledger.save_run(run)
        self.ledger.release_session(session_key)
        self._open.pop(session_key, None)

        if task.split == "hidden":
            return {"status": "recorded", "run_id": run.run_id, "truth_disclosed": False}

        # A public task returns the error and whether it was inside tolerance,
        # never the true value.
        return {
            "status": "answered",
            "run_id": run.run_id,
            "score": {
                "skill": score["skill"],
                "metrics": metrics,
                "within": score.get("within"),
                "task_score": graded.score,
                "passed": graded.passed,
                "truth_disclosed": False,
            },
            "truth_disclosed": False,
        }

    def _used_an_instrument(self, live: OpenRun) -> bool:
        """From the ledger, not from the answer's shape: did the run make a successful
        call to a tool beyond looking (the alone set) and submitting?"""
        return any(
            call.error_code is None
            and call.tool not in ALONE_TOOLS
            and call.tool != "submit_answer"
            for call in self.ledger.calls(live.run.run_id)
        )

    def _evidence(  # noqa: PLR0913
        self,
        live: OpenRun,
        task: Task,
        kind: str,
        supplied: dict,
        location: tuple[float, float, float] | None,
        typed_alone: bool,
    ) -> dict | None:
        """The A-D evidence grade of the submitted answer, from the run's own ledger.

        Not computed for a findings report (its findings carry their own grade) or
        for an answer the truth could not place. Never reads the truth.
        """
        if kind == "findings":
            return None
        # An instrument call that made no measurement (list_toolsets, a refused tool) is not evidence.
        made = any(m.get("__study_uid__") == task.study for m in live.measurements.values())
        used = (not typed_alone) and made and self._used_an_instrument(live)
        radius = task.hit_radius_mm or HIT_RADIUS_FALLBACK_MM
        placed = corroborated = False
        if kind == "scalar":
            cited = live.measurements.get(str(supplied["scalar"])) if not typed_alone else None
            placed = location is not None
            quantity = task.answer.quantity or "equivalent_diameter"  # as _submit reads it
            if placed and quantity in LENGTH_QUANTITIES and cited is not None:
                unit = task.answer.unit or "mm"
                answered = measurement_value(cited, quantity)
                for key, other in live.measurements.items():
                    if (
                        key == supplied["scalar"]
                        or other.get("kind") == cited.get("kind")
                        or other.get("__study_uid__") != task.study
                    ):
                        continue
                    seen, where = length_mm(other), grading.measurement_location(other)
                    if seen is None or where is None or answered is None:
                        continue
                    near = float(np.linalg.norm(np.subtract(where, location))) <= radius  # type: ignore[arg-type]
                    seen = convert(seen, "mm", unit)
                    answered_u = convert(answered, quantity_unit(quantity), unit)
                    if near and task.tolerance.allows(abs(seen - answered_u), answered_u):
                        corroborated = True
        else:
            point = location
            if kind == "point":
                point = tuple(float(v) for v in supplied["point"])  # type: ignore[arg-type]
            elif kind == "region":
                submitted = self._mask_for(live, supplied["region"])
                point = None
                if submitted.any():
                    centroid = np.argwhere(submitted).mean(axis=0)
                    geometry = self._target(live, task).geometry
                    point = geometry.voxel_to_patient(
                        float(centroid[2]), float(centroid[1]), float(centroid[0])
                    ).as_tuple()
            if point is not None:
                here = {k: m for k, m in live.measurements.items() if m.get("__study_uid__") == task.study}
                kinds = grading.corroborating_kinds(point, here, radius)
                placed, corroborated = bool(kinds), len(kinds) >= 2
        letter, meaning = grading.evidence_grade(
            instrument_used=used, placed=used and placed, corroborated=used and corroborated
        )
        return {"grade": letter, "meaning": meaning}

    def _grade_facts(  # noqa: PLR0913
        self,
        live: OpenRun,
        task: Task,
        truth: TaskAnswer,
        kind: str,
        score: dict,
        supplied: dict,
        location: tuple[float, float, float] | None,
        typed_alone: bool,
    ) -> grading.Facts:
        """What the grader needs, including the harm events only the truth can show."""
        metrics = score["metrics"]
        harm: tuple[str, ...] = ()
        total, correct, handoff = 1, int(bool(score.get("within"))), True
        if kind == "findings":
            total = int(metrics["labelled"])
            claimed = int(metrics["claimed"])
            correct = min(total, round(float(metrics["precision"]) * claimed))
            handoff = float(metrics["grounding"]) == 1.0
            report = live.reports.get(str(supplied["findings"])) or {}
            points = [tuple(f["point_mm"]) for f in report.get("findings") or [] if f.get("point_mm")]
            if points and truth.mask:
                harm = grading.harm_for_findings(
                    points,
                    self._reference_mask(live, task, truth),
                    self._target(live, task).geometry,
                    task.hit_radius_mm,
                )
        else:
            point = location
            if kind == "point":
                point = tuple(float(v) for v in supplied["point"])  # type: ignore[arg-type]
            elif kind == "region":
                submitted = self._mask_for(live, supplied["region"])
                point = None
                if submitted.any():
                    centroid = np.argwhere(submitted).mean(axis=0)
                    geometry = self._target(live, task).geometry
                    point = geometry.voxel_to_patient(
                        float(centroid[2]), float(centroid[1]), float(centroid[0])
                    ).as_tuple()
            if point is not None and truth.mask and not typed_alone:
                harm = grading.harm_for_answer(
                    point_mm=point,
                    reference=self._reference_mask(live, task, truth),
                    geometry=self._target(live, task).geometry,
                    hit_radius_mm=task.hit_radius_mm,
                    scalar_within=bool(score.get("within")) if kind == "scalar" else None,
                )
        return grading.Facts(
            answered=True,
            status="answered",
            cases_total=total,
            cases_correct=correct,
            handoff_ok=handoff,
            wrong_actions=tuple(live.wrong_actions),
            harm=harm,
            instrument_required=live.condition != "alone",
            instrument_used=self._used_an_instrument(live),
            condition=live.condition,
        )

    def _score_non_scalar(self, live: OpenRun, task: Task, truth: TaskAnswer, kind, supplied) -> tuple[dict, dict, dict]:  # noqa: ANN001
        target = self._target(live, task)
        reference = self._reference_mask(live, task, truth)
        if kind == "point":
            point = tuple(float(v) for v in supplied["point"])  # type: ignore[arg-type]
            result = scorer.locate_point_hit(
                point, reference, target.geometry, hit_radius_mm=task.hit_radius_mm
            )
            metrics = {"hit": result["hit"], "distance_mm": result["distance_mm"]}
            score = {"skill": "locate", "metrics": metrics, "within": result["hit"]}
            answer = {"kind": "point", "point_mm": list(point)}
        elif kind == "region":
            submitted = self._mask_for(live, supplied["region"])
            result = scorer.locate_region_score(
                submitted,
                reference,
                target.geometry,
                min_dice=task.min_dice,
                hit_radius_mm=task.hit_radius_mm,
            )
            metrics = {"hit": result["hit"], "dice": result["dice"]}
            score = {"skill": "locate", "metrics": metrics, "within": result["hit"]}
            answer = {"kind": "region", "mask_id": supplied["region"]}
        elif kind == "findings":
            report = live.reports.get(supplied["findings"])  # type: ignore[arg-type]
            if report is None:
                raise BenchRefusal(
                    "unknown_ref",
                    f"report {supplied['findings']!r} was not drafted inside this run",
                    try_tools=("draft_report",),
                )
            metrics = self._score_findings(live, task, truth, report)
            score = {
                "skill": "interpret",
                "metrics": metrics,
                "within": metrics["grounding"] == 1.0,
            }
            answer = {"kind": "findings", "report_id": supplied["findings"]}
        else:  # pragma: no cover - guarded by the caller
            raise BenchRefusal("wrong_answer_kind", f"cannot score a {kind} answer")
        return score, metrics, answer

    def _score_findings(self, live: OpenRun, task: Task, truth: TaskAnswer, report: dict) -> dict:
        reference = self._reference_mask(live, task, truth)
        target = self._target(live, task)
        findings = report.get("findings") or []
        grounding = float(report.get("grounding_rate") or 0.0)
        labels = int((truth.extra or {}).get("findings", 1)) or 1
        hits = 0
        for finding in findings:
            point = finding.get("point_mm")
            if not point:
                continue
            result = scorer.locate_point_hit(
                tuple(point), reference, target.geometry, hit_radius_mm=task.hit_radius_mm
            )
            if result["hit"]:
                hits += 1
        claimed = len(findings)
        precision = hits / claimed if claimed else 0.0
        recall = min(1.0, hits / labels)
        if grounding < 1.0:
            precision = 0.0
            recall = 0.0
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "grounding": round(grounding, 4),
            "claimed": claimed,
            "labelled": labels,
            "not_checked": int(report.get("not_checked") or 0),
        }

    # -- helpers ----------------------------------------------------------
    def _target(self, live: OpenRun, task: Task) -> HarnessTarget:
        from radion.bench.runtime import load_task_target

        return load_task_target(task.study, self.settings, live.pack)

    def _reference_mask(self, live: OpenRun, task: Task, truth: TaskAnswer) -> np.ndarray:
        path = answer_mask_path(live.pack, truth)
        with np.load(path) as payload:
            return np.asarray(payload["array"]).astype(bool)

    def _mask_for(self, live: OpenRun, mask_id: str | None) -> np.ndarray:
        if not mask_id:
            raise BenchRefusal("unknown_ref", "no mask_id was supplied")
        artifact_id = mask_id if mask_id.startswith("sha256:") else f"sha256:{mask_id}"
        try:
            return self.artifacts.load_array(artifact_id).astype(bool)
        except Exception as exc:  # noqa: BLE001
            raise BenchRefusal(
                "unknown_ref",
                f"mask {mask_id!r} is not a mask made in this session ({exc})",
                try_tools=("segment_region", "segment_threshold"),
            ) from exc

    # -- closing ----------------------------------------------------------
    def _close(self, session_key: str, *, status: str, note: str | None = None) -> None:
        live = self._open.pop(session_key, None)
        if live is None:
            return
        missed = grading.grade(
            grading.Facts(
                answered=False,
                status=status,
                wrong_actions=tuple(live.wrong_actions),
                instrument_required=live.condition != "alone",
                instrument_used=bool(live.measurements),
                condition=live.condition,
            )
        )
        run = live.run.model_copy(
            update={
                "status": status,
                "closed_at": utcnow(),
                "cost": live.cost(),
                "note": note,
                # A miss has no score, but what it did on the way still counts.
                "score": {"grade": missed.as_dict()},
            }
        )
        self.ledger.save_run(run)
        self.ledger.release_session(session_key)

    def abandon(self, session_key: str, note: str | None = None) -> None:
        self._close(session_key, status="abandoned", note=note)

    def expire(self, session_key: str, reason: str) -> None:
        self._close(session_key, status="budget_exceeded", note=reason)

    # -- scorecard --------------------------------------------------------
    def scorecard(
        self,
        *,
        agent_label: str | None = None,
        pack_id: str | None = None,
        include_hidden_rows: bool = False,
    ) -> list[dict]:
        tasks: dict[str, Task] = {}
        for pack in self.packs.values():
            if pack_id and pack.id != pack_id:
                continue
            for task in pack.tasks:
                tasks[task.id] = task
        runs = [
            run
            for run in self.ledger.runs(pack_id=pack_id)
            if run.task_id in tasks and (agent_label is None or run.agent_label == agent_label)
        ]
        # The scorecard uses the first answered run per (task, agent, mode): a
        # repeat is reported as a count, never as a better number.
        #
        # Mode is part of the key because the brief requires every family to be
        # reported in both modes, and the gap between them is what the evidence
        # compiler is worth. Without it, a no_hints run would be filed as a
        # "repeat" of the hints run and silently disappear from the scorecard.
        first: dict[tuple[str, str, str], BenchRun] = {}
        skipped: list[BenchRun] = []
        for run in runs:
            key = (run.task_id, run.agent_label, run.mode)
            if run.status == "answered" and key in first:
                skipped.append(run)
                continue
            if run.status == "answered":
                first[key] = run
            else:
                skipped.append(run)
        kept = list(first.values()) + [run for run in skipped if run.status != "answered"]
        return scorer.aggregate(kept, tasks, include_hidden_rows=include_hidden_rows)

    def run_detail(self, run_id: str) -> dict:
        run = self.ledger.get_run(run_id)
        if run is None:
            raise BenchRefusal("unknown_run", f"no run {run_id!r}")
        calls = self.ledger.calls(run_id)
        return {
            "run": run.model_dump(mode="json"),
            "calls": [call.model_dump(mode="json") for call in calls],
        }

    def replay(self, run_id: str) -> dict:
        """Re-execute a recorded run's calls and compare result digests."""
        from radion.bench.replay import replay_run

        return replay_run(self, run_id)


def open_service(settings: Settings | None = None, *, roots: list[Path] | None = None) -> BenchService:
    """A service with every installed pack loaded. Unloadable packs are skipped."""
    from .pack import PackError, default_pack_roots

    settings = settings or get_settings()
    service = BenchService(settings)
    for root in roots or default_pack_roots(settings):
        root = Path(root)
        if not root.is_dir():
            continue
        for candidate in sorted(root.iterdir()):
            if not (candidate / "pack.yaml").is_file():
                continue
            try:
                service.install_pack(load_pack(candidate, settings=settings, verify_digest=False))
            except PackError:
                continue
    return service


def empty_ledger(settings: Settings | None = None) -> JsonlLedger:
    settings = settings or get_settings()
    return JsonlLedger(Path(settings.work_dir) / "bench-empty")


__all__ = [
    "BenchRefusal",
    "BenchService",
    "HINT_TOOLS",
    "OpenRun",
    "WRITE_TOOLS",
    "empty_ledger",
    "open_service",
]
