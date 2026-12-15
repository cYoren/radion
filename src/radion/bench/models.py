"""The task model: one question about one study with one checkable answer.

Read ``docs/BENCH-SPEC.md`` sections 1–3 first. A task is a file, a pack is a
directory, and the answer never lives next to the question: public tasks and
their definitions ship with the pack, the truth lives in a separate private
root that only the scorer opens.

Nothing here knows how to measure. Derivations are in :mod:`radion.bench.derive`
and they call the same geometry the tools use.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Skill = Literal["measure", "locate", "interpret"]
AnswerKind = Literal["scalar", "point", "region", "findings"]
Split = Literal["public", "hidden"]
Mode = Literal["hints", "no_hints"]
RunStatus = Literal[
    "open",
    "answered",
    "abandoned",
    "budget_exceeded",
    "cancelled",
    "interrupted",
    "error",
]


def utcnow() -> datetime:
    return datetime.now(UTC)


def digest_of(payload: bytes | str) -> str:
    data = payload.encode() if isinstance(payload, str) else payload
    return hashlib.sha256(data).hexdigest()


class Tolerance(BaseModel):
    """How close is close enough, and why that number."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    abs: float | None = None
    rel: float | None = None
    reason: str

    @model_validator(mode="after")
    def _one_bound(self) -> Tolerance:
        if self.abs is None and self.rel is None:
            raise ValueError("tolerance needs abs or rel")
        if self.abs is not None and self.abs <= 0:
            raise ValueError("tolerance.abs must be positive")
        if self.rel is not None and self.rel <= 0:
            raise ValueError("tolerance.rel must be positive")
        if not self.reason.strip():
            raise ValueError("a tolerance must state where it comes from")
        return self

    def allows(self, abs_error: float, truth: float) -> bool:
        if self.abs is not None and abs_error <= self.abs:
            return True
        return self.rel is not None and truth != 0 and abs_error / abs(truth) <= self.rel


class Budget(BaseModel):
    """What a run may spend. Exceeding it closes the run, it does not pause it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_calls: int = Field(default=40, ge=1)
    max_images: int = Field(default=16, ge=0)
    max_seconds: float = Field(default=600.0, gt=0)


class TargetHint(BaseModel):
    """What the agent is told about where the target is."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["none", "point", "bbox"] = "none"
    point_mm: tuple[float, float, float] | None = None
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None

    @model_validator(mode="after")
    def _value_matches_kind(self) -> TargetHint:
        if self.kind == "point" and self.point_mm is None:
            raise ValueError("target_hint.kind is 'point' but no point_mm was given")
        if self.kind == "bbox" and self.bbox_mm is None:
            raise ValueError("target_hint.kind is 'bbox' but no bbox_mm was given")
        if self.kind == "none" and (self.point_mm or self.bbox_mm):
            raise ValueError("target_hint.kind is 'none' but a value was given")
        return self


class AnswerSpec(BaseModel):
    """What shape of answer the task expects, and which quantity it is.

    ``quantity`` names the measurement that answers the question, so a scalar
    answer is not merely "a number with the right unit": it must be *that*
    instrument. Answering a longest-diameter question with an equivalent
    diameter is a wrong answer even when the numbers happen to be close, because
    for an ellipsoid they are not.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: AnswerKind
    unit: str | None = None
    quantity: str | None = Field(
        default=None,
        description="the measurement this task is scored on, e.g. 'bidimensional_long'",
    )


class Task(BaseModel):
    """A public task. Every field here can be shown to the agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    family: str
    skill: Skill
    modality: str
    study: str
    question: str
    definition: str
    answer: AnswerSpec
    tolerance: Tolerance
    target_hint: TargetHint = Field(default_factory=TargetHint)
    budget: Budget | None = None
    split: Split = "public"
    patient_key: str
    hit_radius_mm: float | None = Field(default=None, gt=0)
    min_dice: float = Field(default=0.5, gt=0, le=1)
    anatomy_solvable: bool = False
    traps: tuple[str, ...] = Field(
        default=(),
        description="what makes a wrong answer look right here; vocabulary in radion.bench.traps",
    )

    @model_validator(mode="after")
    def _coherent(self) -> Task:
        if self.answer.kind == "scalar" and not self.answer.unit:
            raise ValueError(f"{self.id}: a scalar answer needs a unit")
        if self.skill == "locate" and self.answer.kind not in ("point", "region"):
            raise ValueError(f"{self.id}: locate tasks answer with a point or a region")
        if self.skill == "interpret" and self.answer.kind != "findings":
            raise ValueError(f"{self.id}: interpret tasks answer with findings")
        if self.skill == "measure" and self.answer.kind != "scalar":
            raise ValueError(f"{self.id}: measure tasks answer with a scalar")
        return self

    def public_view(self) -> dict:
        """The part of the task an MCP client may see."""
        return {
            "task_id": self.id,
            "family": self.family,
            "skill": self.skill,
            "modality": self.modality,
            "split": self.split,
        }


class DatasetLicence(BaseModel):
    """One dataset inside a pack. No pack loads without this block."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    source: str
    licence: str
    commercial_use: bool
    redistribution: str = Field(
        description="what may be republished: 'none', 'derived-answers', 'pack'"
    )
    retrieved: str | None = None
    notes: str | None = None


class PackMeta(BaseModel):
    """``pack.yaml``: what the pack is and what it is allowed to be used for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    version: str
    title: str
    modalities: tuple[str, ...]
    families: tuple[str, ...]
    licences: tuple[DatasetLicence, ...]
    default_budget: Budget = Field(default_factory=Budget)
    salt: str = "radion"
    hidden_fraction: float = Field(default=0.3, ge=0, le=1)
    created: str = Field(default_factory=lambda: utcnow().date().isoformat())
    notes: str | None = None

    @model_validator(mode="after")
    def _licences_present(self) -> PackMeta:
        if not self.licences:
            raise ValueError(
                "a pack must list every dataset with its licence, whether commercial "
                "use is allowed and whether derived answers may be published"
            )
        return self


class Pack(BaseModel):
    """A loaded pack: metadata, its public tasks and where its truth lives."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    meta: PackMeta
    tasks: tuple[Task, ...]
    digest: str
    root: str
    private_root: str

    @property
    def id(self) -> str:
        return self.meta.id

    def task(self, task_id: str) -> Task:
        for item in self.tasks:
            if item.id == task_id:
                return item
        raise KeyError(task_id)

    def study_uids(self) -> tuple[str, ...]:
        seen: list[str] = []
        for task in self.tasks:
            if task.study not in seen:
                seen.append(task.study)
        return tuple(seen)

    def definition_text(self, task: Task) -> str:
        from pathlib import Path

        path = Path(self.root) / task.definition
        if not path.is_file():
            raise FileNotFoundError(f"{task.id}: definition {task.definition} is missing")
        return path.read_text(encoding="utf-8")

    def summary(self) -> dict:
        return {
            "pack_id": self.id,
            "version": self.meta.version,
            "digest": self.digest,
            "title": self.meta.title,
            "modalities": list(self.meta.modalities),
            "families": sorted({t.family for t in self.tasks}),
            "tasks": len(self.tasks),
            "public": sum(1 for t in self.tasks if t.split == "public"),
            "hidden": sum(1 for t in self.tasks if t.split == "hidden"),
        }


class TaskAnswer(BaseModel):
    """The private truth for one task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    kind: AnswerKind
    value: float | None = None
    unit: str | None = None
    point_mm: tuple[float, float, float] | None = None
    mask: str | None = Field(default=None, description="file name under the private masks/")
    derived_by: str
    source: str
    extra: dict = Field(default_factory=dict)

    def redacted(self) -> dict:
        """What a score response may say about the truth. Never the value."""
        return {"derived_by": self.derived_by, "kind": self.kind}


class BenchCall(BaseModel):
    """One tool call inside a run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    seq: int
    tool: str
    args_digest: str
    args: dict = Field(default_factory=dict, description="arguments as sent")
    result_digest: str = ""
    result: dict | None = Field(
        default=None, description="result as returned, so a replay can compare it"
    )
    artifacts: tuple[str, ...] = ()
    images: int = 0
    ms: float = 0.0
    error_code: str | None = None
    at: datetime = Field(default_factory=utcnow)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True)


class BenchRun(BaseModel):
    """One attempt at one task or study read by one agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    task_id: str = ""
    pack_id: str = ""
    pack_digest: str = ""
    study_uid: str | None = None
    request: str | None = None
    # The read protocol this run was asked to follow (a file name in
    # <data root>/protocols, see radion.agent.protocols). None means the run had
    # no method file and used the runner's own instructions.
    protocol: str | None = None
    agent_label: str
    client: str | None = None
    client_version: str | None = None
    mode: Mode = "no_hints"
    status: RunStatus = "open"
    started_at: datetime = Field(default_factory=utcnow)
    closed_at: datetime | None = None
    answer: dict | None = None
    score: dict | None = None
    cost: dict = Field(default_factory=dict)
    findings: tuple[dict, ...] = ()
    report: dict | None = None
    fallback: str | None = None
    repeat: int = 0
    note: str | None = None

    def closed(self) -> BenchRun:
        return self.model_copy(update={"status": "answered", "closed_at": utcnow()})

    def with_status(self, status: RunStatus, note: str | None = None) -> BenchRun:
        return self.model_copy(
            update={"status": status, "closed_at": utcnow(), "note": note or self.note}
        )
