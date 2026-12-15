"""Traps: what makes a wrong answer look right.

Each task may carry the traps that apply to it. A report that shows only a mean
score hides *which* kind of mistake an agent makes, and the kinds differ in what
they mean for a reader: an agent that falls for a decoy structure is failing to
localise; one that falls for a look-alike quantity is failing to read the
definition.

Two traps are inferred from the pack itself, so every pack gets them without a
rebuild by hand; the others are declared by whoever writes the task.

=================  =======================================================
``decoy``          the study holds another structure of the same kind
                   (another nodule, the other kidney) that a careless
                   agent can measure instead
``look_alike``     the same target is asked about under a different
                   quantity in the pack (long axis, equivalent diameter,
                   volume), and the numbers are close but not equal
``wrong_side``     a mirror-image structure exists across the midline
``stale_copy``     the study has several series or phases and the truth
                   lives in one of them (a prior, a pre-contrast phase)
``exception``      the definition has an exception clause that changes the
                   answer (cystic or calcified lesion, lesion at the edge)
``rule_edition``   the definition has editions that disagree
=================  =======================================================
"""

from __future__ import annotations

from collections import defaultdict

from .models import Task

TRAPS = {
    "decoy": "another structure of the same kind in the same study",
    "look_alike": "the same target under a different quantity",
    "wrong_side": "a mirror-image structure across the midline",
    "stale_copy": "several series or phases, the truth is in one",
    "exception": "the definition has an exception clause",
    "rule_edition": "editions of the definition disagree",
}

#: Reported when a task carries no trap, so a share of tasks is never silently
#: dropped from the by-trap table.
NONE = "none"


def _target_key(task: Task) -> tuple:
    """Two tasks are about the same target when they share study and hint."""
    return (task.study, task.target_hint.model_dump_json())


def infer(tasks: list[Task]) -> dict[str, set[str]]:
    """``decoy`` and ``look_alike`` from how the tasks of a pack relate."""
    by_family: dict[tuple, set[str]] = defaultdict(set)
    by_target: dict[tuple, set[str]] = defaultdict(set)
    for task in tasks:
        by_family[(task.study, task.family)].add(task.id)
        quantity = task.answer.quantity or task.family
        by_target[_target_key(task)].add(quantity)
    found: dict[str, set[str]] = {}
    for task in tasks:
        marks: set[str] = set()
        if len(by_family[(task.study, task.family)]) > 1:
            marks.add("decoy")
        if task.target_hint.kind != "none" and len(by_target[_target_key(task)]) > 1:
            marks.add("look_alike")
        found[task.id] = marks
    return found


def tag(tasks: list[Task]) -> list[Task]:
    """Return the tasks with inferred traps merged into any declared ones."""
    for task in tasks:
        for trap in task.traps:
            if trap not in TRAPS:
                raise ValueError(f"{task.id}: unknown trap {trap!r}; known: {sorted(TRAPS)}")
    inferred = infer(tasks)
    return [
        task.model_copy(update={"traps": tuple(sorted({*task.traps, *inferred[task.id]}))})
        for task in tasks
    ]


__all__ = ["NONE", "TRAPS", "infer", "tag"]
