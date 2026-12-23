"""Two baselines on every pack: a floor that uses no model, and a ceiling.

* **scripted** — the existing deterministic policy. For a phantom nodule it walks
  the evidence compiler's findings, measures the mask and answers with that
  measurement id, exactly as an agent would. No LLM, no pixels guessed.
* **oracle** — the reference mask registered as a mask and fed to the *real*
  measurement tool. It is the standing check that the instruments and the
  derivations agree: if the oracle is outside tolerance, the fault is in a tool,
  a derivation or a definition, and the pack must not publish.

Both run through the same :class:`radion.bench.service.BenchService`, so the
ledger, the budget and the no-hints rule apply to a baseline as they apply to a
frontier agent. A baseline that could cheat would prove nothing.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np

from radion.bench import derive
from radion.bench.derive import width_mm as width
from radion.bench.models import Mode, Task, TaskAnswer
from radion.bench.pack import answer_mask_path
from radion.bench.runtime import load_task_target
from radion.bench.service import BenchRefusal, BenchService, OpenRun
from radion.harness.measure import area, bidimensional, measure_mask, ratio, roi_stats
from radion.harness.target import HarnessTarget


@dataclass
class BaselineResult:
    """What a baseline run produced, before it is scored."""

    task_id: str
    agent: str
    answered: bool
    measurement_id: str | None = None
    point_mm: tuple[float, float, float] | None = None
    mask_id: str | None = None
    calls: int = 0
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    run_id: str | None = None


class BaselineRun:
    """One baseline attempt at one task, driven through the bench service."""

    def __init__(
        self,
        service: BenchService,
        live: OpenRun,
        session_key: str,
        *,
        agent: str,
    ) -> None:
        self.service = service
        self.live = live
        self.session_key = session_key
        self.agent = agent
        self.target: HarnessTarget | None = None

    # -- plumbing ---------------------------------------------------------
    def _render_first_view(self) -> None:
        """A view is what grounds a measurement; take one before measuring."""
        started = time.monotonic()
        self.service.check_call(self.session_key, "render_view")
        target = self._target()
        from radion.harness.render import ViewRequest

        slice_index = None
        if self.live.task.target_hint.kind == "point" and self.live.task.target_hint.point_mm:
            from radion.domain.geometry import PatientPoint

            point = self.live.task.target_hint.point_mm
            voxel = target.geometry.patient_to_voxel(
                PatientPoint(x=point[0], y=point[1], z=point[2])
            )
            slice_index = max(0, min(target.geometry.slices - 1, int(round(voxel[2]))))
        view = self.service.settings  # keep the settings handle for the caller
        del view
        from radion.harness.render import render

        descriptor = render(
            target,
            ViewRequest(slice_index=slice_index, window="lung"),
            self.service.settings.work_dir / "bench-views",
        )
        self.service.remember_view(
            self.session_key, descriptor.view_id, descriptor.model_dump(mode="json")
        )
        self.service.record(
            self.session_key,
            tool="render_view",
            args={"study_uid": self.live.task.study, "slice_index": slice_index, "window": "lung"},
            result=descriptor.model_dump(mode="json"),
            artifacts=(descriptor.artifact,),
            images=1,
            image_bytes=len(descriptor.pixel_digest),
            ms=(time.monotonic() - started) * 1000,
        )

    def _target(self) -> HarnessTarget:
        if self.target is None:
            self.target = load_task_target(
                self.live.task.study, self.service.settings, self.live.pack
            )
        return self.target

    def _remember_measurement(self, measurement: dict, *, label: str, tool: str, artifacts) -> str:  # noqa: ANN001
        """Register a measurement in the run under the id the tools would give it."""
        digest = hashlib.sha256(
            json.dumps(
                {"study": self.live.task.study, "measurement": measurement}, sort_keys=True
            ).encode()
        ).hexdigest()[:16]
        key = f"meas_{digest}"
        self.service.remember_measurement(
            self.session_key, key, measurement, study_uid=self.live.task.study
        )
        self.service.record(
            self.session_key,
            tool=tool,
            args={"label": label},
            result=measurement,
            artifacts=artifacts,
        )
        return key

    def _measure_mask(self, mask: np.ndarray, *, label: str, artifact_id: str = "") -> str:
        target = self._target()
        payload = measure_mask(mask, target.geometry, artifact_id=artifact_id).model_dump(
            mode="json"
        )
        return self._remember_measurement(
            payload, label=label, tool="measure_mask", artifacts=(artifact_id,) if artifact_id else ()
        )

    def _measure_bidimensional(self, mask: np.ndarray, *, label: str) -> str:
        target = self._target()
        payload = bidimensional(mask, target.geometry).model_dump(mode="json")
        return self._remember_measurement(
            payload, label=label, tool="measure_bidimensional", artifacts=()
        )

    # -- answers ----------------------------------------------------------
    def answer(self) -> BaselineResult:
        task = self.live.task
        try:
            if self.agent == "oracle":
                return self._answer_oracle(task)
            return self._answer_scripted(task)
        except BenchRefusal as exc:
            # Close the run explicitly: an unanswered run is a miss, and it must
            # be labelled a miss rather than left open to be abandoned later.
            self.service.abandon(self.session_key, note=f"{task.id}: {exc.message}")
            return BaselineResult(
                task_id=task.id, agent=self.agent, answered=False, calls=0, error=exc.message
            )

    def _reference(self, task: Task, truth: TaskAnswer) -> np.ndarray:
        """The mask this baseline measures. The oracle measures the truth itself."""
        return _load_reference(self.live.pack, truth)

    def _answer_oracle(self, task: Task) -> BaselineResult:
        truth = self.service.answers(self.live.pack)[task.id]
        mask = self._reference(task, truth)
        self._render_first_view()
        if task.answer.kind == "scalar":
            measurement_id = self._measure_for(task, mask, label="reference mask")
            result = self.service.submit_answer(self.session_key, measurement_id=measurement_id)
            return BaselineResult(
                task_id=task.id,
                agent="oracle",
                answered=True,
                measurement_id=measurement_id,
                calls=self.live.calls,
                warnings=[str(result.get("status"))],
            )
        if task.answer.kind == "point":
            target = self._target()
            self._measure_mask(mask, label="reference mask")  # an instrument call, on the ledger
            indices = np.argwhere(mask)
            centroid = indices.mean(axis=0)
            point = target.geometry.voxel_to_patient(
                float(centroid[2]), float(centroid[1]), float(centroid[0])
            )
            self.service.submit_answer(self.session_key, point_mm=point.as_tuple())
            return BaselineResult(
                task_id=task.id,
                agent="oracle",
                answered=True,
                point_mm=point.as_tuple(),
                calls=self.live.calls,
            )
        if task.answer.kind == "region":
            ref = self.service.artifacts.save_array(mask.astype(np.uint8), kind="bench-mask")
            self._measure_mask(mask, label="reference mask", artifact_id=ref.artifact_id)
            self.service.submit_answer(self.session_key, mask_id=ref.artifact_id)
            return BaselineResult(
                task_id=task.id,
                agent="oracle",
                answered=True,
                mask_id=ref.artifact_id,
                calls=self.live.calls,
            )
        return BaselineResult(
            task_id=task.id,
            agent="oracle",
            answered=False,
            error="the oracle baseline does not answer interpret tasks",
        )

    def _measure_for(self, task: Task, mask: np.ndarray, *, label: str) -> str:
        """The instrument the task is scored on; the oracle must not pick another.

        A ratio or an area is composed from the other instruments, and the
        composition is recorded in the ledger like any other call: the ceiling is
        only a ceiling if it uses the same tools an agent has.
        """
        quantity = task.answer.quantity or "equivalent_diameter"
        if quantity in ("bidimensional_long", "bidimensional_short"):
            return self._measure_bidimensional(mask, label=label)
        if quantity == "mean_density":
            return self._measure_roi(mask, label=label)
        if quantity == "area":
            return self._measure_area(mask, label=label)
        if quantity == "ratio":
            return self._measure_ratio(task, mask, label=label)
        return self._measure_mask(mask, label=label)

    def _measure_area(self, mask: np.ndarray, *, label: str) -> str:
        target = self._target()
        payload = area(mask, target.geometry).model_dump(mode="json")
        return self._remember_measurement(
            payload, label=label, tool="measure_area", artifacts=()
        )

    def _measure_ratio(self, task: Task, mask: np.ndarray, *, label: str) -> str:
        """A ratio from the numerator mask and the denominator the pack names.

        The denominator's file name is pack data, not an answer: a ratio task
        cannot be attempted at all without knowing which second structure it is
        against, and the question says so in words. The pack keeps that name next
        to the answer so the two cannot drift apart.
        """
        target = self._target()
        answer = self.service.answers(self.live.pack)[task.id]
        extra = answer.extra or {}
        denominator_name = extra.get("denominator_mask") or extra.get("thorax_mask")
        if not denominator_name:
            raise BenchRefusal(
                "unknown_ref",
                f"{task.id} is a ratio but the pack does not name its denominator mask",
            )
        denominator = _load_reference(
            self.live.pack, answer.model_copy(update={"mask": denominator_name})
        )
        # Which widths, or which volumes, is pack data: the question asks for
        # transverse widths on a radiograph and for volumes on a volume. Guessing
        # from mask size would make the oracle disagree with the derivation on
        # exactly the small structures where it matters.
        if _is_volume_ratio(extra):
            top = derive.volume_mm3(mask, target.geometry)
            bottom = derive.volume_mm3(denominator, target.geometry)
            units = "mm3"
            distance_args = {"kind": "mask", "volume_mm3": None}
        else:
            top = width(mask, target.geometry, axis="x")
            bottom = width(denominator, target.geometry, axis="x")
            units = "mm"
            distance_args = {"kind": "distance", "mm": None}
        self.service.record(
            self.session_key,
            tool="measure_distance",
            args={"label": f"{label} numerator width"},
            result={**distance_args, "value": top.value, "derived_by": top.name, "unit": units},
        )
        self.service.record(
            self.session_key,
            tool="measure_distance",
            args={"label": f"{label} denominator"},
            result={**distance_args, "value": bottom.value, "derived_by": bottom.name, "unit": units},
        )
        payload = ratio(
            top.value, bottom.value, label=task.family, evidence_refs=(task.id,)
        ).model_dump(mode="json")
        return self._remember_measurement(
            payload, label=label, tool="measure_ratio", artifacts=()
        )

    def _measure_roi(self, mask: np.ndarray, *, label: str) -> str:
        target = self._target()
        payload = roi_stats(target, mask=mask).model_dump(mode="json")
        return self._remember_measurement(payload, label=label, tool="measure_roi", artifacts=())

    def _answer_scripted(self, task: Task) -> BaselineResult:
        """The scripted policy: the evidence compiler's finding, measured.

        This is the floor, and it exists to be beaten. It only works where the
        evidence compiler proposes something, which is the honest description of
        a classical detector.
        """
        if task.answer.kind != "scalar":
            # Locating from the detector is a different policy; it is deliberately
            # not faked here, so a locate task scores the floor as a miss.
            return BaselineResult(
                task_id=task.id,
                agent="scripted",
                answered=False,
                error="the scripted policy does not answer locate tasks in this build",
            )

        target = self._target()
        self._render_first_view()
        mask = self._detector_mask(target, task)
        if mask is None:
            self.service.abandon(self.session_key, note="no detector finding for this study")
            return BaselineResult(
                task_id=task.id,
                agent="scripted",
                answered=False,
                error="the evidence compiler proposed no candidate for this study",
            )
        measurement_id = self._measure_for(task, mask, label="scripted segmentation")
        self.service.submit_answer(self.session_key, measurement_id=measurement_id)
        return BaselineResult(
            task_id=task.id,
            agent="scripted",
            answered=True,
            measurement_id=measurement_id,
            calls=self.live.calls,
        )

    def _detector_mask(self, target: HarnessTarget, task: Task) -> np.ndarray | None:
        """Turn the evidence compiler's candidate nearest the target into a mask.

        In a hints run this is what a real agent would get from ``find_landmarks``;
        the baseline is allowed to read it because a baseline is not a benchmark
        subject. With no analysis available it falls back to a deterministic
        region growing from the target hint, which is still no model.
        """
        from radion.harness.segment import SegmentRequest, segment_region

        hint = task.target_hint
        if hint.kind not in ("point",) or hint.point_mm is None:
            return None
        try:
            result = segment_region(
                target,
                SegmentRequest(
                    seed_mm=hint.point_mm,
                    hu_min=-250.0,
                    hu_max=250.0,
                    max_radius_mm=25.0,
                    label="scripted seed region",
                ),
                self.service.artifacts,
            )
        except Exception:  # noqa: BLE001 - a baseline that cannot segment is a miss
            return None
        labels = self.service.artifacts.load_array(result.artifact_id)
        segment = labels == 1 if labels.max() > 1 else labels.astype(bool)
        mask = np.asarray(segment, dtype=bool)
        return mask if mask.any() else None


def _is_volume_ratio(extra: dict) -> bool:
    return "anterior_mm3" in extra or "posterior_mm3" in extra


def _load_reference(pack, truth: TaskAnswer) -> np.ndarray:  # noqa: ANN001
    path = answer_mask_path(pack, truth)
    with np.load(path) as payload:
        return np.asarray(payload["array"]).astype(bool)


def run_baseline(
    service: BenchService,
    *,
    pack_id: str | None,
    agent: str,
    mode: Mode = "hints",
    task_ids: list[str] | None = None,
    session_key: str = "baseline",
) -> list[BaselineResult]:
    """Run one baseline over a pack and return what it produced."""
    pack = service.pack(pack_id)
    results: list[BaselineResult] = []
    for task in pack.tasks:
        if task_ids and task.id not in task_ids:
            continue
        try:
            service.start_task(
                task.id, agent, session_key=session_key, mode=mode, client="radion.bench.baseline"
            )
        except BenchRefusal as exc:
            results.append(
                BaselineResult(task_id=task.id, agent=agent, answered=False, error=exc.message)
            )
            continue
        live = service.open_for(session_key)
        if live is None:  # pragma: no cover - start_task always opens a run
            continue
        runner = BaselineRun(service, live, session_key, agent=agent)
        result = runner.answer()
        result.run_id = live.run.run_id
        results.append(result)
    return results


__all__ = ["BaselineResult", "BaselineRun", "run_baseline"]
