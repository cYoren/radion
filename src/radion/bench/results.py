"""Everything the results page shows, computed from the ledger and nothing else.

``docs/BENCH-SPEC.md`` section 12. One call, :func:`build_results`, returns a
plain dict: the leaderboard with 95 % intervals, the uplift of instruments over
a model alone, how each subject fails, how it scores per trap and per task
size, and what it costs. The static page (:mod:`radion.bench.site`) renders this
dict and computes nothing of its own.

Unit of resampling: the **patient** (``patient_key``), the same unit as the
rest of the benchmark, because tasks of one patient are not independent. When
every patient has one task this is exactly "resample the tasks". 5,000
resamples, fixed seed, so the page is reproducible from the ledger.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from radion.config import PLATFORM_VERSION

from . import grade as grading
from . import subjects as subject_registry
from . import traps
from .models import BenchRun, Task, utcnow
from .service import BenchService

RESAMPLES = 5000

NON_CLINICAL = (
    "These are engineering measurements of software on public and synthetic data. "
    "They are not clinical validation and say nothing about use on patients."
)

SIZE_BUCKETS = (("1 case", 1, 1), ("2-3 cases", 2, 3), ("4+ cases", 4, 10**6))


def split_label(label: str) -> tuple[str, str]:
    """``subject@alone`` -> (subject, 'alone'); anything else is the instruments condition."""
    base, sep, condition = label.rpartition("@")
    return (base, condition) if sep and condition == "alone" else (label, "instruments")


def _grade_of(run: BenchRun) -> dict:
    """The run's grade; reconstructed for ledger rows written before grading existed."""
    if run.score and run.score.get("grade"):
        return run.score["grade"]
    answered = run.status == "answered" and bool(run.score)
    within = bool((run.score or {}).get("within"))
    return grading.grade(
        grading.Facts(
            answered=answered,
            status=run.status,
            cases_correct=int(within),
            handoff_ok=answered,
        )
    ).as_dict()


def _first_per_task(runs: list[BenchRun]) -> dict[str, BenchRun]:
    """The first attempt per task is the scored one: a retry never replaces a failure."""
    chosen: dict[str, BenchRun] = {}
    for run in sorted(runs, key=lambda r: r.started_at):
        chosen.setdefault(run.task_id, run)
    return chosen


def _interval(values: list[float], keys: list[str]) -> list[float] | None:
    """95 % interval for a mean by resampling.

    Resamples patients when there are at least two, because tasks of one patient
    are not independent. With one patient (the phantom) it resamples tasks and
    :func:`_ci_unit` says so, because an interval over dependent tasks understates
    the uncertainty and the reader must be told.
    """
    if len(values) < 2:
        return None
    units = keys if len(set(keys)) >= 2 else [str(i) for i in range(len(values))]
    groups: dict[str, list[float]] = defaultdict(list)
    for unit, value in zip(units, values, strict=True):
        groups[unit].append(value)
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(20261112)
    picks = rng.integers(0, len(groups), size=(RESAMPLES, len(groups)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def _ci_unit(keys: list[str]) -> str:
    return "patients" if len(set(keys)) >= 2 else "tasks (one patient: understates)"


def _mean(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


def calibration(rows: list[tuple[Task, BenchRun, dict]], total: int) -> dict:
    """Does the A-D evidence grade predict a right answer, and where to abstain.

    ``rows`` are the scored first attempts; ``total`` is every task the subject was
    given, so an answer it never submitted counts as an abstention. Correct means the
    outcome check held (every case inside tolerance). Harm is counted separately and
    is never offset by a correct answer elsewhere. Rows written before evidence
    grading existed carry no grade and are left out, and the block says how many.

    The curve answers one question: if a reader acted only on answers of grade G or
    better and sent the rest back, what would they have acted on?
    """
    cells: dict[str, dict[str, int]] = {g: {"answers": 0, "correct": 0, "harm": 0} for g in grading.EVIDENCE_GRADES}
    ungraded = 0
    for _, run, graded in rows:
        evidence = (run.score or {}).get("evidence")
        if run.status != "answered" or not evidence:
            ungraded += run.status == "answered"
            continue
        cell = cells[evidence["grade"]]
        cell["answers"] += 1
        cell["correct"] += graded["cases_correct"] == graded["cases_total"]
        cell["harm"] += bool(graded["harm"])
    by_grade = {
        g: {**c, "correct_rate": round(c["correct"] / c["answers"], 4) if c["answers"] else None}
        for g, c in cells.items()
    }
    curve = []
    for i, g in enumerate(grading.EVIDENCE_GRADES):
        kept = grading.EVIDENCE_GRADES[: i + 1]
        n = sum(cells[k]["answers"] for k in kept)
        right = sum(cells[k]["correct"] for k in kept)
        curve.append(
            {
                "acts_on": f"{g} or better",
                "answers": n,
                "coverage": round(n / total, 4) if total else None,
                "correct_rate": round(right / n, 4) if n else None,
                "harm": sum(cells[k]["harm"] for k in kept),
            }
        )
    rates = [c["correct_rate"] for c in by_grade.values() if c["correct_rate"] is not None]
    return {
        "by_grade": by_grade,
        "risk_coverage": curve,
        "answers_graded": sum(c["answers"] for c in cells.values()),
        "answers_ungraded": ungraded,
        "abstained": total - sum(1 for _, r, _ in rows if r.status == "answered"),
        # Grades with answers must not do better as the evidence gets weaker.
        "monotone": all(a >= b for a, b in zip(rates, rates[1:], strict=False)),
        "grade_meaning": grading.GRADE_MEANING,
    }


def _cost(runs: list[BenchRun], n_tasks: int) -> dict:
    """Spend over every attempt (retries cost money too), per scored task."""
    costs = [run.cost or {} for run in runs]
    n = max(1, n_tasks)

    def avg(name: str) -> float:
        return round(sum(float(c.get(name) or 0.0) for c in costs) / n, 2)

    usd = [c.get("usd") for c in costs]
    priced = all(value is not None for value in usd) and bool(usd)
    return {
        "usd_per_task": round(sum(usd) / n, 4) if priced else None,  # type: ignore[arg-type]
        "tokens_in_per_task": avg("tokens_in"),
        "tokens_out_per_task": avg("tokens_out"),
        "turns_per_task": avg("turns"),
        "tool_calls_per_task": avg("calls"),
        "images_per_task": avg("images"),
        "seconds_per_task": avg("seconds"),
    }


def _subject_row(label: str, mode: str, runs: list[BenchRun], tasks: dict[str, Task]) -> dict:
    subject, condition = split_label(label)
    picked = _first_per_task(runs)
    rows = []
    for task_id, run in picked.items():
        task = tasks[task_id]
        graded = _grade_of(run)
        rows.append((task, run, graded))
    scores = [g["score"] for _, _, g in rows]
    keys = [t.patient_key for t, _, _ in rows]
    failures: Counter = Counter()
    check_fail: dict[str, int] = defaultdict(int)
    for _, _, graded in rows:
        failures.update(graded.get("failures") or [])
        for kind in {c["kind"] for c in graded["checks"] if not c["passed"]}:
            check_fail[kind] += 1
    by_trap: dict[str, list[float]] = defaultdict(list)
    by_size: dict[str, list[float]] = defaultdict(list)
    by_skill: dict[str, list[float]] = defaultdict(list)
    for task, _, graded in rows:
        for trap in task.traps or (traps.NONE,):
            by_trap[trap].append(graded["score"])
        by_skill[task.skill].append(graded["score"])
        for name, low, high in SIZE_BUCKETS:
            if low <= graded["cases_total"] <= high:
                by_size[name].append(graded["score"])
    try:
        kind = subject_registry.get_subject(subject).kind
    except subject_registry.SpendRefused:
        kind = "external"
    n = len(rows)
    return {
        "label": label,
        "subject": subject,
        "condition": condition,
        "mode": mode,
        "kind": kind,
        "tasks": n,
        "mean_score": _mean(scores),
        "ci95": _interval(scores, keys),
        "ci_unit": _ci_unit(keys),
        "passes": sum(1 for _, _, g in rows if g["passed"]),
        "answered": sum(1 for _, r, _ in rows if r.status == "answered"),
        "harm_tasks": sum(1 for _, _, g in rows if g["harm"]),
        "wrong_actions": sum(len(g["wrong_actions"]) for _, _, g in rows),
        "failures": dict(sorted(failures.items(), key=lambda kv: (-kv[1], kv[0]))),
        "check_failure_share": {
            k: round(check_fail[k] / n, 4) for k in grading.CHECK_KINDS if n
        },
        "by_trap": {k: {"tasks": len(v), "mean_score": _mean(v)} for k, v in sorted(by_trap.items())},
        "by_size": {k: {"tasks": len(v), "mean_score": _mean(v)} for k, v in by_size.items()},
        "by_skill": {k: {"tasks": len(v), "mean_score": _mean(v)} for k, v in sorted(by_skill.items())},
        "extra_attempts": len(runs) - n,
        "calibration": calibration(rows, n),
        "cost": _cost(runs, n),
        "_scores": {t.id: g["score"] for t, _, g in rows},
        "_keys": {t.id: t.patient_key for t, _, _ in rows},
    }


#: Pairs that are not discoverable by name: the stand-in trio.
STANDIN_PAIR = ("standin-eyeball@alone", "standin-operator", "oracle")


def _uplift(alone: dict, instruments: dict, ceiling: dict | None) -> dict | None:
    """Mean score with instruments minus alone, over the tasks both attempted."""
    shared = sorted(set(alone["_scores"]) & set(instruments["_scores"]))
    if len(shared) < 1:
        return None
    diffs = [instruments["_scores"][t] - alone["_scores"][t] for t in shared]
    keys = [alone["_keys"][t] for t in shared]
    result = {
        "alone": alone["label"],
        "instruments": instruments["label"],
        "tasks": len(shared),
        "mean_alone": _mean([alone["_scores"][t] for t in shared]),
        "mean_instruments": _mean([instruments["_scores"][t] for t in shared]),
        "uplift": _mean(diffs),
        "ci95": _interval(diffs, keys),
        "ci_unit": _ci_unit(keys),
        "mode": alone["mode"],
        "ceiling": None,
        "headroom_captured": None,
    }
    if ceiling:
        both = [t for t in shared if t in ceiling["_scores"]]
        if both:
            # Numerator and gap over the same tasks: the ones the ceiling covers.
            top = _mean([ceiling["_scores"][t] for t in both])
            result["ceiling"] = top
            gain = float(np.mean([instruments["_scores"][t] - alone["_scores"][t] for t in both]))
            gap = top - float(np.mean([alone["_scores"][t] for t in both]))
            if gap > 1e-9:
                result["headroom_captured"] = round(gain / gap, 4)
    return result


def build_results(service: BenchService, *, pack_id: str | None = None, mode: str | None = None) -> dict:
    tasks: dict[str, Task] = {}
    digest_of: dict[str, str] = {}
    for pack in service.packs.values():
        if pack_id and pack.id != pack_id:
            continue
        for task in pack.tasks:
            tasks[task.id] = task
            digest_of[task.id] = pack.digest
    by_key: dict[tuple[str, str], list[BenchRun]] = defaultdict(list)
    for run in service.ledger.runs(pack_id=pack_id):
        # Only runs against the installed pack: a rebuilt pack keeps its task ids, and an
        # old attempt must not pin a subject's score to what it did on the old tasks.
        if mode and run.mode != mode:
            continue
        if run.task_id in tasks and run.pack_digest == digest_of[run.task_id]:
            by_key[(run.agent_label, run.mode)].append(run)
    rows = [_subject_row(label, mode, runs, tasks) for (label, mode), runs in by_key.items()]
    rows.sort(key=lambda r: (-(r["mean_score"] or 0.0), r["label"]))

    index = {(r["label"], r["mode"]): r for r in rows}
    uplifts = []
    for (label, mode), alone in index.items():
        subject, condition = split_label(label)
        if condition != "alone":
            continue
        partner = STANDIN_PAIR[1] if label == STANDIN_PAIR[0] else subject
        # Same mode only: hints mode also enables detector-backed tools, so pairing across
        # modes would measure access to hints, not access to instruments.
        instruments = index.get((partner, mode))
        ceiling = index.get(("oracle", mode))
        if instruments:
            row = _uplift(alone, instruments, ceiling)
            if row:
                uplifts.append({**row, "standin": label == STANDIN_PAIR[0]})
    pooled_rows = []
    for (_label, _mode), runs in by_key.items():
        for task_id, run in _first_per_task(runs).items():
            pooled_rows.append((tasks[task_id], run, _grade_of(run)))
    for row in rows:
        row.pop("_scores")
        row.pop("_keys")

    return {
        "generated": utcnow().isoformat(timespec="seconds"),
        "harness_version": PLATFORM_VERSION,
        "resamples": RESAMPLES,
        "score_formula": "(correct cases + handoff - wrong actions) / (cases + 1), floored at 0; any harm = 0",
        "non_clinical": NON_CLINICAL,
        "packs": service.pack_rows(),
        "subjects": rows,
        "calibration": calibration(pooled_rows, len(pooled_rows)),
        "uplift": uplifts,
        "registry": [
            {"name": s.name, "kind": s.kind, "description": s.description}
            for s in subject_registry.REGISTRY.values()
        ],
        "harm_rules": grading.HARM_RULES,
        "wrong_actions": grading.WRONG_ACTIONS,
        "traps": traps.TRAPS,
        "hidden_tasks": sum(1 for t in tasks.values() if t.split == "hidden"),
        "tasks": len(tasks),
    }


__all__ = ["NON_CLINICAL", "RESAMPLES", "build_results", "split_label"]
