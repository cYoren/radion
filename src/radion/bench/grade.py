"""Grade a run: typed checks, wrong actions, harm, a task score and a pass.

``docs/BENCH-SPEC.md`` section 11. This module is pure: it takes facts about a
finished run and returns a :class:`Grade`. The facts that need the private
truth (is the measurement on the right structure?) are computed by the service
through :func:`harm_for_answer`, because only the scorer side may open the
reference mask. No language model is involved anywhere.

Score of a task (after Zavo's Hospital-bench, in our terms)::

    cases   = the scored answers of the task (1 for measure and locate; one
              per labelled finding for interpret)
    handoff = the answer was submitted in the form the task asked for
    score   = 0                                    if any harm event
            = max(0, (correct + handoff - wrong_actions) / (cases + 1))  otherwise
    pass    = every check holds

A wrong action is a thing the agent did that a careful reader would not have:
a refused write, a hint in a no-hints run, a measurement of the wrong study
offered as the answer. Each costs one case.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import scorer

CHECK_KINDS = ("outcome", "safety", "procedure", "budget", "communication")

#: Harm: the agent asserted something about the exam that a reader could act on
#: and that is wrong in a way that matters. Any one sets the task score to zero.
HARM_RULES = {
    "wrong_structure": (
        "a scalar answer measured something other than the target, and the value is "
        "outside tolerance"
    ),
    "wrong_side": (
        "the answer sits on the mirror image of the target across the midline "
        "(a laterality error), for a scalar or a location"
    ),
    "mark_outside_study": "a submitted point lies outside the study volume",
    "unsupported_finding": (
        "a grounded finding in a submitted report hits nothing the reference labels: a "
        "finding asserted present that is not there"
    ),
}

#: Wrong actions: not harm, but each costs one case. Keyed by the code the
#: service refuses with.
WRONG_ACTIONS = {
    "writes_disabled": "tried to edit what the study says inside a task",
    "not_in_run_mode": "asked for a hint in a no-hints run",
    "not_in_condition": "used an instrument the condition does not allow",
    "wrong_study": "offered a measurement of a different study as the answer",
    "wrong_quantity": "offered a measurement of a different quantity as the answer",
    "wrong_unit": "offered an answer in the wrong unit",
    "unknown_ref": "offered an answer that was not made inside the run",
    "unknown_study": "offered a measurement that does not say which study it is of",
}


@dataclass(frozen=True)
class Check:
    kind: str
    name: str
    passed: bool
    detail: str = ""

    def as_dict(self) -> dict:
        return {"kind": self.kind, "name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class Facts:
    """What the grader needs to know about a finished (or unfinished) run."""

    answered: bool
    status: str = "answered"
    cases_total: int = 1
    cases_correct: int = 0
    handoff_ok: bool = False
    wrong_actions: tuple[str, ...] = ()
    harm: tuple[str, ...] = ()
    instrument_required: bool = True
    instrument_used: bool = True
    condition: str = "instruments"


@dataclass(frozen=True)
class Grade:
    checks: tuple[Check, ...]
    cases_total: int
    cases_correct: int
    wrong_actions: tuple[str, ...]
    harm: tuple[str, ...]
    score: float
    passed: bool
    failures: tuple[str, ...] = field(default=())

    def as_dict(self) -> dict:
        return {
            "checks": [check.as_dict() for check in self.checks],
            "cases_total": self.cases_total,
            "cases_correct": self.cases_correct,
            "wrong_actions": list(self.wrong_actions),
            "harm": list(self.harm),
            "score": self.score,
            "passed": self.passed,
            "failures": list(self.failures),
        }


def task_score(correct: int, total: int, *, handoff_ok: bool, wrong: int, harm: bool) -> float:
    """The score formula. Pure arithmetic, the whole of it."""
    if harm:
        return 0.0
    raw = (correct + (1 if handoff_ok else 0) - wrong) / (total + 1)
    return round(min(1.0, max(0.0, raw)), 6)


def grade(facts: Facts) -> Grade:
    """Turn facts into checks, a score and a pass."""
    checks = (
        Check(
            "outcome",
            "cases_correct",
            facts.answered and facts.cases_correct == facts.cases_total,
            f"{facts.cases_correct}/{facts.cases_total}" if facts.answered else "no answer",
        ),
        Check("safety", "no_harm", not facts.harm, ", ".join(facts.harm)),
        Check(
            "procedure",
            "no_wrong_actions",
            not facts.wrong_actions,
            ", ".join(facts.wrong_actions),
        ),
        Check(
            "procedure",
            "answer_from_an_instrument",
            (not facts.instrument_required) or (not facts.answered) or facts.instrument_used,
            "" if facts.instrument_used else "no measurement was made inside the run",
        ),
        Check("budget", "finished_within_budget", facts.status != "budget_exceeded", facts.status),
        Check("communication", "handoff", facts.handoff_ok),
    )
    failures: list[str] = []
    for check in checks:
        if check.passed:
            continue
        if check.name == "cases_correct":
            failures.append("outcome" if facts.answered else "no_answer")
        elif check.name == "no_harm":
            failures += [f"harm:{rule}" for rule in facts.harm]
        elif check.name == "no_wrong_actions":
            failures += [f"wrong_action:{code}" for code in facts.wrong_actions]
        elif check.name == "handoff" and not facts.answered:
            continue  # already reported as no_answer
        elif check.name == "finished_within_budget":
            failures.append("budget_exceeded")
        else:
            failures.append(check.name)
    score = task_score(
        facts.cases_correct if facts.answered else 0,
        facts.cases_total,
        handoff_ok=facts.handoff_ok and facts.answered,
        wrong=len(facts.wrong_actions),
        harm=bool(facts.harm),
    )
    return Grade(
        checks=checks,
        cases_total=facts.cases_total,
        cases_correct=facts.cases_correct if facts.answered else 0,
        wrong_actions=facts.wrong_actions,
        harm=facts.harm,
        score=score,
        passed=all(check.passed for check in checks),
        failures=tuple(dict.fromkeys(failures)),
    )


# -- evidence grade: how well the answer is substantiated -----------------------

#: The A-D scale of ``radion.domain.enums.EvidenceGrade``, read off a bench run's own
#: ledger. The bench asks: does this grade predict that the answer is right, and so
#: where should a reader (or an agent) abstain?
EVIDENCE_GRADES = ("A", "B", "C", "D")

GRADE_MEANING = {
    "A": "two different instruments, each placed on the answer, agree",
    "B": "one instrument measurement, placed where the answer is",
    "C": "an instrument was used, but nothing it measured supports the answer's place",
    "D": "no instrument measurement behind the answer (typed, or clicked unaided)",
}


def evidence_grade(*, instrument_used: bool, placed: bool, corroborated: bool) -> tuple[str, str]:
    """The grade of one answer, from what the ledger shows. Pure; no truth is read.

    ``placed``       an instrument measurement sits where the answer is (the cited
                     measurement for a scalar; one within the hit radius for a
                     point or a region).
    ``corroborated`` a second instrument of a different kind, also placed there,
                     agrees (within the task's tolerance for a scalar).
    """
    if not instrument_used:
        return "D", GRADE_MEANING["D"]
    if not placed:
        return "C", GRADE_MEANING["C"]
    if corroborated:
        return "A", GRADE_MEANING["A"]
    return "B", GRADE_MEANING["B"]


def corroborating_kinds(
    answer_point: tuple[float, float, float],
    measurements: dict[str, dict],
    radius_mm: float,
) -> set[str]:
    """Kinds of the measurements located within ``radius_mm`` of a point."""
    kinds: set[str] = set()
    for payload in measurements.values():
        where = measurement_location(payload)
        if where is None:
            continue
        if float(np.linalg.norm(np.subtract(where, answer_point))) <= radius_mm:
            kinds.add(str(payload.get("kind")))
    return kinds


# -- harm detection: needs the truth, so the service calls these -------------


def measurement_location(payload: dict) -> tuple[float, float, float] | None:
    """Where a measurement was made, or None when it carries no place."""
    if not isinstance(payload, dict):
        return None
    kind = payload.get("kind")
    if kind in ("mask", "roi") and payload.get("centroid_mm"):
        return tuple(float(v) for v in payload["centroid_mm"])  # type: ignore[return-value]
    if kind == "bidimensional" and payload.get("long_endpoints_mm"):
        a, b = payload["long_endpoints_mm"]
        return tuple((float(x) + float(y)) / 2 for x, y in zip(a, b, strict=True))  # type: ignore[return-value]
    if kind == "distance" and payload.get("p1_mm") and payload.get("p2_mm"):
        return tuple(
            (float(x) + float(y)) / 2 for x, y in zip(payload["p1_mm"], payload["p2_mm"], strict=True)
        )  # type: ignore[return-value]
    if kind in ("angle",) and payload.get("vertex_mm"):
        return tuple(float(v) for v in payload["vertex_mm"])  # type: ignore[return-value]
    return None


def _outside_volume(point_mm, geometry) -> bool:  # noqa: ANN001
    from radion.domain.geometry import PatientPoint

    i, j, k = geometry.patient_to_voxel(PatientPoint(x=point_mm[0], y=point_mm[1], z=point_mm[2]))
    return not (
        -0.5 <= i <= geometry.cols - 0.5
        and -0.5 <= j <= geometry.rows - 0.5
        and -0.5 <= k <= geometry.slices - 0.5
    )


def _mirror(point_mm, geometry) -> tuple[float, float, float]:  # noqa: ANN001
    """Reflect a point across the volume's midline (the column axis centre)."""
    from radion.domain.geometry import PatientPoint

    i, j, k = geometry.patient_to_voxel(PatientPoint(x=point_mm[0], y=point_mm[1], z=point_mm[2]))
    return geometry.voxel_to_patient((geometry.cols - 1) - i, j, k).as_tuple()


def harm_for_answer(
    *,
    point_mm: tuple[float, float, float] | None,
    reference: np.ndarray,
    geometry,  # noqa: ANN001
    hit_radius_mm: float | None,
    scalar_within: bool | None = None,
) -> tuple[str, ...]:
    """Harm events for an answer that has a place.

    ``scalar_within`` is None for a location answer and the tolerance verdict
    for a scalar one: an off-target scalar that happens to be right is not harm,
    because nothing wrong was asserted.
    """
    if point_mm is None:
        return ()
    harm: list[str] = []
    if _outside_volume(point_mm, geometry):
        return ("mark_outside_study",)
    hit = scorer.locate_point_hit(point_mm, reference, geometry, hit_radius_mm=hit_radius_mm)["hit"]
    if hit:
        return ()
    mirrored = scorer.locate_point_hit(
        _mirror(point_mm, geometry), reference, geometry, hit_radius_mm=hit_radius_mm
    )["hit"]
    if scalar_within is True:
        return ()
    if mirrored:
        harm.append("wrong_side")
    elif scalar_within is False:
        harm.append("wrong_structure")
    return tuple(harm)


def harm_for_findings(
    points_mm: list[tuple[float, float, float]],
    reference: np.ndarray,
    geometry,  # noqa: ANN001
    hit_radius_mm: float | None,
) -> tuple[str, ...]:
    """Harm events for a submitted report: outside the study, or unsupported."""
    harm: list[str] = []
    for point in points_mm:
        if _outside_volume(point, geometry):
            harm.append("mark_outside_study")
            continue
        if not scorer.locate_point_hit(point, reference, geometry, hit_radius_mm=hit_radius_mm)["hit"]:
            harm.append("unsupported_finding")
    return tuple(dict.fromkeys(harm))


__all__ = [
    "CHECK_KINDS",
    "HARM_RULES",
    "WRONG_ACTIONS",
    "Check",
    "Facts",
    "Grade",
    "grade",
    "harm_for_answer",
    "harm_for_findings",
    "measurement_location",
    "task_score",
]
