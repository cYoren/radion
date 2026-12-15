"""Score a run against the private truth, and aggregate scorecards.

``docs/BENCH-SPEC.md`` section 4. Three skills, never averaged together:

* **measure** — a scalar answer must be a ``measurement_id`` made inside the run;
* **locate** — a point or a region against the reference mask;
* **interpret** — a grounded report against the study's labelled findings.

The scorer is the only module that opens the private root. It returns the error
and whether it was within tolerance, never the true value (``submit_answer``
must not leak it either, on public tasks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from radion.evaluation.metrics import bootstrap_proportion, patient_bootstrap
from radion.evaluation.metrics import dice as dice_score

from .models import BenchRun, Task, TaskAnswer, Tolerance


@dataclass(frozen=True)
class MeasureScore:
    """One measure attempt."""

    value: float
    truth: float
    unit: str
    error: float
    abs_error: float
    rel_error: float
    within: bool

    def as_dict(self) -> dict:
        return {
            "value": round(self.value, 4),
            "error": round(self.error, 4),
            "abs_error": round(self.abs_error, 4),
            "rel_error": round(self.rel_error, 5),
            "unit": self.unit,
            "within": self.within,
        }


def score_measure(value: float, truth: float, tolerance: Tolerance, unit: str | None) -> MeasureScore:
    error = value - truth
    abs_error = abs(error)
    rel_error = abs_error / abs(truth) if truth else math.inf
    return MeasureScore(
        value=float(value),
        truth=float(truth),
        unit=unit or "",
        error=error,
        abs_error=abs_error,
        rel_error=rel_error,
        within=tolerance.allows(abs_error, truth),
    )


# -- locate -----------------------------------------------------------------


def locate_point_hit(
    point_mm: tuple[float, float, float],
    reference_mask: np.ndarray,
    geometry,
    *,
    hit_radius_mm: float | None,
) -> dict:
    """A point hits when it is inside the reference mask or within the radius."""

    inside = _point_in_mask(point_mm, reference_mask, geometry)
    distance = None
    if not inside:
        distance = _distance_to_mask_mm(point_mm, reference_mask, geometry)
    hit = inside or (hit_radius_mm is not None and distance is not None and distance <= hit_radius_mm)
    return {
        "hit": bool(hit),
        "inside": bool(inside),
        "distance_mm": None if distance is None else round(distance, 3),
        "hit_radius_mm": hit_radius_mm,
    }


def _point_in_mask(point_mm, reference: np.ndarray, geometry) -> bool:  # noqa: ANN001
    from radion.domain.geometry import PatientPoint

    i, j, k = geometry.patient_to_voxel(PatientPoint(x=point_mm[0], y=point_mm[1], z=point_mm[2]))
    ii, jj, kk = int(round(i)), int(round(j)), int(round(k))
    if not (0 <= kk < reference.shape[0] and 0 <= jj < reference.shape[1] and 0 <= ii < reference.shape[2]):
        return False
    return bool(reference[kk, jj, ii])


def _distance_to_mask_mm(point_mm, reference: np.ndarray, geometry) -> float:  # noqa: ANN001
    """Distance to the nearest reference voxel, in millimetres, from patient space."""

    indices = np.argwhere(reference)
    if indices.size == 0:
        return math.inf
    # Convert in chunks: the mask can be large and every point is one distance.
    best = math.inf
    origin = np.array([point_mm[0], point_mm[1], point_mm[2]], dtype=np.float64)
    chunk = 200_000
    for start in range(0, indices.shape[0], chunk):
        block = indices[start : start + chunk]
        kk = block[:, 0].astype(np.float64)
        jj = block[:, 1].astype(np.float64)
        ii = block[:, 2].astype(np.float64)
        points = _vector_voxel_to_patient(geometry, ii, jj, kk)
        distances = np.linalg.norm(points - origin, axis=1)
        candidate = float(distances.min())
        if candidate < best:
            best = candidate
            if best == 0:
                break
    return best


def _vector_voxel_to_patient(geometry, ii, jj, kk):  # noqa: ANN001, ANN202
    rc, cc, nc = geometry.row_cosine, geometry.col_cosine, geometry.normal
    di, dj, dk = geometry.col_spacing_mm, geometry.row_spacing_mm, geometry.slice_spacing_mm
    x = geometry.origin[0] + ii * di * rc[0] + jj * dj * cc[0] + kk * dk * nc[0]
    y = geometry.origin[1] + ii * di * rc[1] + jj * dj * cc[1] + kk * dk * nc[1]
    z = geometry.origin[2] + ii * di * rc[2] + jj * dj * cc[2] + kk * dk * nc[2]
    return np.column_stack([x, y, z])


def locate_region_score(
    submitted: np.ndarray,
    reference: np.ndarray,
    geometry,
    *,
    min_dice: float,
    hit_radius_mm: float | None,
) -> dict:
    """Dice against the reference; a hit when the centroid is inside or Dice clears."""
    dice = dice_score(submitted, reference)
    centroid = np.argwhere(submitted).mean(axis=0) if submitted.any() else None
    inside = False
    if centroid is not None:
        point = geometry.voxel_to_patient(
            float(centroid[2]), float(centroid[1]), float(centroid[0])
        )
        inside = _point_in_mask(point.as_tuple(), reference, geometry)
    hit = inside or dice >= min_dice
    return {
        "hit": bool(hit),
        "dice": round(float(dice), 4),
        "min_dice": min_dice,
        "centroid_inside": bool(inside),
    }


# -- scorecard --------------------------------------------------------------


def _aggregate_measure(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0}
    abs_errors = [row["abs_error"] for row in rows]
    rel_errors = [row["rel_error"] for row in rows]
    hits = [1.0 if row["within"] else 0.0 for row in rows]
    return {
        "tasks": len(rows),
        "within_rate": round(sum(hits) / len(hits), 4),
        "within_ci95": bootstrap_proportion(
            [bool(row["within"]) for row in rows],
            [str(row["patient_key"]) for row in rows],
        ),
        "mean_abs_error": round(float(np.mean(abs_errors)), 4),
        "median_abs_error": round(float(np.median(abs_errors)), 4),
        "mean_abs_error_ci95": patient_bootstrap(
            [{"patient_key": row["patient_key"], "value": row["abs_error"]} for row in rows],
            metric="mean_abs_error",
        ),
        "mean_rel_error": round(float(np.mean(rel_errors)), 5)
        if all(math.isfinite(value) for value in rel_errors)
        else None,
        "unit": rows[0]["unit"],
    }


def _aggregate_locate(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0}
    hits = [bool(row["hit"]) for row in rows]
    result = {
        "tasks": len(rows),
        "hit_rate": round(sum(hits) / len(hits), 4),
        "hit_rate_ci95": bootstrap_proportion(hits, [str(row["patient_key"]) for row in rows]),
        "false_locations_per_study": round(
            len(rows) / max(1, len({row["study"] for row in rows}))
            - sum(hits) / max(1, len({row["study"] for row in rows})),
            3,
        ),
    }
    dices = [row["dice"] for row in rows if row.get("dice") is not None]
    if dices:
        result["mean_dice"] = round(float(np.mean(dices)), 4)
        result["mean_dice_ci95"] = patient_bootstrap(
            [{"patient_key": row["patient_key"], "value": row["dice"]} for row in rows if row.get("dice") is not None],
            metric="mean_dice",
        )
    return result


def _aggregate_interpret(rows: list[dict]) -> dict:
    if not rows:
        return {"tasks": 0}
    precisions = [row["precision"] for row in rows]
    recalls = [row["recall"] for row in rows]
    return {
        "tasks": len(rows),
        "mean_precision": round(float(np.mean(precisions)), 4),
        "mean_recall": round(float(np.mean(recalls)), 4),
        "claim_precision_ci95": patient_bootstrap(
            [{"patient_key": row["patient_key"], "value": row["precision"]} for row in rows],
            metric="precision",
        ),
        "claim_recall_ci95": patient_bootstrap(
            [{"patient_key": row["patient_key"], "value": row["recall"]} for row in rows],
            metric="recall",
        ),
        "grounding_rate": round(float(np.mean([row["grounding"] for row in rows])), 4),
        "not_checked_items": int(sum(row.get("not_checked", 0) for row in rows)),
    }


_AGGREGATORS = {
    "measure": _aggregate_measure,
    "locate": _aggregate_locate,
    "interpret": _aggregate_interpret,
}


def aggregate(
    runs: list[BenchRun],
    tasks: dict[str, Task],
    *,
    include_hidden_rows: bool = False,
) -> list[dict]:
    """Rows of pack × family × skill × mode × agent, with CIs and cost.

    Hidden tasks contribute to the aggregates but their per-task rows are not
    returned unless ``include_hidden_rows`` is set: a published scorecard must
    not be fittable task by task.
    """
    buckets: dict[tuple, list[dict]] = {}
    costs: dict[tuple, list[dict]] = {}
    misses: dict[tuple, dict[str, int]] = {}
    repeats: dict[tuple, int] = {}

    for run in runs:
        task = tasks.get(run.task_id)
        if task is None:
            continue
        if run.status != "answered" or not run.score:
            key = (
                run.pack_id,
                task.family,
                task.skill,
                run.mode,
                run.agent_label,
            )
            status = run.status if run.status in ("abandoned", "budget_exceeded", "error") else "open"
            misses.setdefault(key, {}).setdefault(status, 0)
            misses[key][status] += 1
            costs.setdefault(key, []).append(run.cost or {})
            continue

        score = run.score
        row = {
            "task_id": run.task_id,
            "family": task.family,
            "skill": task.skill,
            "modality": task.modality,
            "split": task.split,
            "patient_key": task.patient_key,
            "study": task.study,
            "mode": run.mode,
            "agent": run.agent_label,
            "run_id": run.run_id,
            **(score.get("metrics") or {}),
        }
        key = (run.pack_id, task.family, task.skill, run.mode, run.agent_label)
        buckets.setdefault(key, []).append(row)
        costs.setdefault(key, []).append(run.cost or {})
        repeats[key] = repeat_total = repeats.get(key, 0) + int(
            score.get("repeat") or 0
        )
        _ = repeat_total

    rows: list[dict] = []
    for key in sorted(buckets, key=lambda k: (k[0], k[2], k[1], k[3], k[4])):
        pack_id, family, skill, mode, agent = key
        entries = buckets[key]
        aggregator = _AGGREGATORS.get(skill)
        summary = aggregator(entries) if aggregator else {"tasks": len(entries)}
        summary.update(
            {
                "pack": pack_id,
                "family": family,
                "skill": skill,
                "mode": mode,
                "agent": agent,
                "cost": _mean_cost(costs.get(key, [])),
                "misses": misses.get(key, {}),
                "repeats": repeats.get(key, 0),
                "splits": sorted({row["split"] for row in entries}),
            }
        )
        if include_hidden_rows:
            summary["tasks_detail"] = entries
        rows.append(summary)

    for key in sorted(misses):
        if key in buckets:
            continue
        pack_id, family, skill, mode, agent = key
        rows.append(
            {
                "pack": pack_id,
                "family": family,
                "skill": skill,
                "mode": mode,
                "agent": agent,
                "tasks": 0,
                "cost": _mean_cost(costs.get(key, [])),
                "misses": misses[key],
                "repeats": 0,
                "splits": [],
            }
        )
    return rows


def _mean_cost(entries: list[dict]) -> dict:
    if not entries:
        return {"calls": 0, "images": 0, "image_bytes": 0, "seconds": 0.0, "tokens": 0}
    keys = ("calls", "images", "image_bytes", "seconds", "tokens")
    result = {}
    for name in keys:
        values = [float(entry.get(name) or 0.0) for entry in entries]
        total = sum(values) / len(values)
        result[name] = round(total, 2)
    return result


def answer_value(answer: TaskAnswer) -> float:
    if answer.value is None:
        raise ValueError(f"{answer.task_id}: the reference answer has no value")
    return float(answer.value)


__all__ = [
    "MeasureScore",
    "aggregate",
    "answer_value",
    "locate_point_hit",
    "locate_region_score",
    "score_measure",
]
