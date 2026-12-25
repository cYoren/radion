"""The tools exposed over MCP, as plain methods so they are testable.

The MCP layer is a thin adapter: it names a tool, checks the write flag and the
benchmark run, and serialises what these methods return. Anything an agent can do
is here, and it obeys the same grounding contract as the Python API.

Naming: a method whose name is not the MCP tool name says so. ``landmarks()`` is
``find_landmarks`` over MCP, because "landmarks" is what the harness produced and
``find_landmarks`` is what an agent looks for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from radion.domain.codes import CodedConcept
from radion.domain.enums import Presence
from radion.domain.geometry import GeometryRef
from radion.harness import calculators as calc
from radion.harness import context as ctx
from radion.harness import quantify, segment_tools
from radion.harness.evidence import GroundingError, Proposal, propose
from radion.harness.measure import (
    AngleMeasurement,
    AreaMeasurement,
    BidimensionalMeasurement,
    CobbMeasurement,
    DistanceMeasurement,
    MaskMeasurement,
    RatioMeasurement,
    RoiStats,
    angle,
    area,
    bidimensional,
    bidimensional_from_points,
    cobb,
    distance,
    ratio,
    roi_stats,
)
from radion.harness.navigate import Landmark, landmarks
from radion.harness.navigate import find_extreme as nav_find_extreme
from radion.harness.navigate import map_point as nav_map_point
from radion.harness.render import ViewDescriptor, ViewRequest
from radion.harness.report import DraftReport, ReportLine
from radion.harness.report import draft_report as build_draft
from radion.harness.segment import SegmentationResult, SegmentRequest
from radion.harness.target import HarnessError, HarnessTarget
from radion.mcp.session import HarnessSession, StudyRefused


class WritesDisabled(RuntimeError):
    """A write tool was called while RADION_MCP_ALLOW_WRITES is false."""


class ToolRefusal(HarnessError):
    """A refusal with an error code and a way out, as the tool contract requires."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        missing: tuple[str, ...] = (),
        try_tools: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.missing = missing
        self.try_tools = try_tools

    def as_error(self) -> dict:
        payload: dict = {"code": self.code, "message": str(self)}
        if self.missing:
            payload["missing"] = list(self.missing)
        if self.try_tools:
            payload["try"] = list(self.try_tools)
        return payload


@dataclass(frozen=True)
class Measured:
    """A measurement plus the id an agent can cite later."""

    measurement_id: str
    measurement: object


@dataclass(frozen=True)
class StoredMask:
    """A mask and the measurement the harness made of it."""

    mask_id: str
    measurement_id: str
    measurement: MaskMeasurement
    label: str


def _spacing_check(target: HarnessTarget) -> None:
    """No pixel spacing, no millimetres. ADR 0014's rule for the data class."""
    geometry = target.geometry
    if target.projection and abs(geometry.row_spacing_mm - 1.0) < 1e-9 and abs(
        geometry.col_spacing_mm - 1.0
    ) < 1e-9:
        raise ToolRefusal(
            "no_spacing",
            "This series has no pixel spacing, so no length can be reported. Sizes from "
            "the pixels are in pixel units, not millimetres.",
            missing=("PixelSpacing", "ImagerPixelSpacing"),
            try_tools=("render_view", "measure_ratio"),
        )


class HarnessTools:
    def __init__(self, session: HarnessSession) -> None:
        self.session = session

    # -- studies ----------------------------------------------------------
    def list_studies(self, limit: int = 30) -> list[dict]:
        rows = self.session.store.list_worklist(limit)
        studies = []
        for row in rows:
            study_uid = row["study_uid"]
            try:
                self.session.guard(study_uid, check_pixels=False)
            except StudyRefused:
                continue
            studies.append({
                "study_uid": study_uid,
                "description": row.get("description"),
                "modality": row.get("modality"),
                "body_region": row.get("body_region"),
                "bundle_id": row.get("bundle_id"),
                "data_class": self.session.data_class(study_uid),
            })
        return studies

    def get_study(self, study_uid: str) -> dict:
        self.session.guard(study_uid, check_pixels=False)
        if self.session.is_pack_study(study_uid):
            # A pack study is a published dataset, not a registered exam: it has
            # metadata and pixels but no archive row and no analysis run. Saying
            # so is more useful than "unknown study".
            target = self.session.target(study_uid)
            return {
                "study_uid": study_uid,
                "description": target.study.meta.study_description,
                "study_date": (
                    target.study.meta.study_date.isoformat() if target.study.meta.study_date else None
                ),
                "modality": target.study.classification.modality.value,
                "body_region": target.study.classification.body_region.value,
                "bundle_id": None,
                "data_class": "public",
                "analysis_present": False,
                "source": "task pack",
            }
        row = self.session.store.get_study(study_uid)
        if row is None:
            raise HarnessError(f"unknown study {study_uid}")
        run = self.session.store.latest_run(study_uid)
        return {
            "study_uid": study_uid,
            "description": row.get("description"),
            "study_date": row.get("study_date"),
            "modality": row.get("modality"),
            "body_region": row.get("body_region"),
            "bundle_id": (run or {}).get("bundle_id"),
            "data_class": self.session.data_class(study_uid),
            "analysis_present": bool(run),
            "source": "archive",
        }

    def list_series(self, study_uid: str, series_uid: str | None = None) -> list[dict]:
        self.session.guard(study_uid)
        target = self.session.target(study_uid, series_uid=series_uid)
        rows = [series.model_dump(mode="json") for series in target.study.meta.series]
        for row in rows:
            if row.get("series_uid") == target.series.series_uid:
                row["n_phases"] = target.n_phases
                if target.phases is not None:
                    row["phases"] = {
                        "count": target.phases.count,
                        "ordered_by": target.phases.ordered_by,
                        "time_unit": target.phases.time_unit,
                        "times": list(target.phases.times),
                        "slices_per_phase": int(target.array.shape[0]),
                    }
        return rows

    def get_acquisition(self, study_uid: str, series_uid: str | None = None) -> list[dict]:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        return [ctx.acquisition(target, series_uid=series_uid).model_dump(mode="json")]

    def classify_series(self, study_uid: str) -> list[dict]:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        rows = []
        for series in target.study.meta.series:
            rows.append(
                {
                    "series_uid": series.series_uid,
                    "role": str(series.role.value if hasattr(series.role, "value") else series.role),
                    "plane": str(series.plane.value if hasattr(series.plane, "value") else series.plane),
                    "reasons": [
                        f"modality {series.modality.value}",
                        f"{series.num_instances} instances",
                        (
                            f"slice thickness {series.slice_thickness_mm} mm"
                            if series.slice_thickness_mm
                            else "no slice thickness recorded"
                        ),
                        (
                            f"contrast agent recorded: {series.contrast_agent}"
                            if series.contrast_agent
                            else "no contrast agent recorded, so the phase is unknown"
                        ),
                    ],
                }
            )
        return rows

    def get_dose(self, study_uid: str) -> dict:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        return ctx.dose(target).model_dump(mode="json")

    def check_quality(
        self, study_uid: str, series_uid: str | None = None, expected_region: str | None = None
    ) -> list[dict]:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        del series_uid
        return [
            check.model_dump(mode="json")
            for check in ctx.quality(target, expected_region=expected_region)
        ]

    # -- navigation and rendering ----------------------------------------
    def landmarks(
        self,
        study_uid: str,
        concept_code: str | None = None,
        presence: str | None = "present",
    ) -> list[Landmark]:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        return list(
            landmarks(
                self.session.evidence(study_uid),
                geometry=target.geometry,
                concept_code=concept_code,
                presence=presence,
            )
        )

    def map_point(
        self,
        study_uid: str,
        point: tuple[float, float, float] | None = None,
        from_series: str | None = None,
        to_series: str | None = None,
        frame: str = "patient",
        mark_id: str | None = None,
    ) -> dict:
        self.session.guard(study_uid)
        if mark_id:
            point = self.session.mark_points(study_uid, (mark_id,))[0]
            frame = "patient"
        if point is None or not to_series:
            raise ToolRefusal(
                "wrong_arguments",
                "give point (or mark_id) and to_series",
                try_tools=("list_series", "render_view"),
            )
        src_target = self.session.target(study_uid, series_uid=from_series)
        dst_target = self.session.target(study_uid, series_uid=to_series)
        mapped = nav_map_point(src_target.geometry, dst_target.geometry, point, frame=frame)
        return {
            **mapped,
            "study_uid": study_uid,
            "from_series": src_target.series.series_uid,
            "to_series": dst_target.series.series_uid,
        }

    def find_extreme(
        self,
        study_uid: str,
        mask_id: str | None = None,
        observation_id: str | None = None,
        what: str = "largest_section",
        plane: str = "axial",
        series_uid: str | None = None,
    ) -> dict:
        self.session.guard(study_uid)
        target = self.session.target(study_uid, series_uid=series_uid)
        mask, artifact_id = self.session.any_mask(study_uid, mask_id, observation_id)
        result = nav_find_extreme(
            target.array, target.geometry, mask, what=what, plane=plane
        )
        return {**result, "study_uid": study_uid, "artifact_id": artifact_id}

    def render_view(
        self,
        study_uid: str,
        slice_index: int | None = None,
        window: str = "auto",
        center_mm: tuple[float, float, float] | None = None,
        size_mm: tuple[float, float] | None = None,
        out_size: int = 512,
        overlay_observation: str | None = None,
        overlay_mask_id: str | None = None,
        plane: str = "axial",
        position_mm: float | None = None,
        oblique_origin_mm: tuple[float, float, float] | None = None,
        oblique_normal: tuple[float, float, float] | None = None,
        oblique_points_mm: tuple[tuple[float, float, float], ...] | None = None,
        slab_mode: str | None = None,
        slab_thickness_mm: float | None = None,
        montage_start: int | None = None,
        montage_stop: int | None = None,
        montage_count: int | None = None,
        grid_mm: float | None = None,
        marks_mm: tuple[tuple[float, float, float], ...] = (),
        marks: str | None = None,
        zoom_on: str | None = None,
        series_uid: str | None = None,
        phase: int | None = None,
        point_mm: tuple[float, float, float] | None = None,
    ) -> tuple[ViewDescriptor, Path]:
        self.session.guard(study_uid, series_uid=series_uid)
        if slice_index is None and overlay_observation:
            # Go to the slice the mask lives on, not the middle of the series.
            measured = self.session.mask_for_observation(study_uid, overlay_observation)
            slice_index = int(round(measured.centroid_voxel[0]))

        hints = False
        if marks == "candidates":
            hints = True
            self.session.note_hint(study_uid)
            candidate_marks = self._candidate_marks(study_uid)
            marks_mm = tuple(item["point_mm"] for item in candidate_marks)
            del candidate_marks

        if zoom_on:
            marks_mm, center_mm, size_mm = self._zoom(
                self.session.target(study_uid, series_uid=series_uid),
                zoom_on,
                marks_mm,
                center_mm,
                size_mm,
            )

        request = ViewRequest(
            slice_index=slice_index,
            window=window,
            center_mm=center_mm,
            size_mm=size_mm,
            out_size=out_size,
            plane=plane,
            position_mm=position_mm,
            oblique_origin_mm=oblique_origin_mm,
            oblique_normal=oblique_normal,
            oblique_points_mm=oblique_points_mm,
            slab_mode=slab_mode,
            slab_thickness_mm=slab_thickness_mm,
            montage_start=montage_start,
            montage_stop=montage_stop,
            montage_count=montage_count,
            grid_mm=grid_mm,
            marks_mm=marks_mm,
            phase=phase,
            point_mm=point_mm,
        )
        if overlay_mask_id:
            mask, _ = self.session.mask_array(study_uid, overlay_mask_id)
            view = self.session.render_with_mask(
                study_uid, request, mask, overlay_mask_id, series_uid=series_uid
            )
        else:
            view = self.session.render(
                study_uid,
                request,
                overlay_observation=overlay_observation,
                series_uid=series_uid,
            )
        del hints
        return view, self.session.views_dir() / view.artifact

    def _candidate_marks(self, study_uid: str) -> list[dict]:
        found = self.landmarks(study_uid)
        marks = []
        for index, landmark in enumerate(found, start=1):
            point = landmark.centroid_mm
            marks.append({"mark_id": f"mark_{index}", "point_mm": list(point)})
        return marks

    def _zoom(
        self,
        target: HarnessTarget,
        zoom_on: str,
        marks_mm: tuple[tuple[float, float, float], ...],
        center_mm: tuple[float, float, float] | None,
        size_mm: tuple[float, float] | None,
    ) -> tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float] | None, tuple[float, float] | None]:
        """Re-render around a mark or a grid cell, keeping patient coordinates."""
        if zoom_on.startswith("mark_"):
            try:
                index = int(zoom_on.split("_", 1)[1]) - 1
            except (IndexError, ValueError) as exc:
                raise ToolRefusal(
                    "unknown_ref", f"{zoom_on!r} is not a mark id like 'mark_2'"
                ) from exc
            if not 0 <= index < len(marks_mm):
                raise ToolRefusal(
                    "unknown_ref",
                    f"{zoom_on!r} is not one of the {len(marks_mm)} marks on this request",
                )
            center = marks_mm[index]
            side = 40.0
            return marks_mm, center, (side, side)
        if len(zoom_on) >= 2 and zoom_on[0].isalpha() and zoom_on[1:].isdigit():
            # A grid cell label, e.g. "B3". Without a rendered grid the origin is
            # the top-left of the field of view.
            column = ord(zoom_on[0].upper()) - ord("A")
            row = int(zoom_on[1:]) - 1
            step = 20.0
            offset_u = (column + 0.5) * step
            offset_v = (row + 0.5) * step
            half = 40.0
            base = center_mm or (
                target.geometry.voxel_to_patient(
                    (target.geometry.cols - 1) / 2,
                    (target.geometry.rows - 1) / 2,
                    (target.geometry.slices - 1) / 2,
                ).as_tuple()
            )
            u = target.geometry.row_cosine
            v = target.geometry.col_cosine
            point = tuple(
                base[axis] + offset_u * u[axis] + offset_v * v[axis] for axis in range(3)
            )
            return marks_mm, point, (half, half)
        raise ToolRefusal(
            "unknown_ref",
            f"{zoom_on!r} is not a mark id ('mark_2') or a grid cell ('B3')",
        )

    # -- measurements -----------------------------------------------------
    def _remember(self, study_uid: str, measurement) -> Measured:
        return Measured(self.session.remember_measurement(study_uid, measurement), measurement)

    def _target_for(
        self,
        study_uid: str,
        *,
        series_uid: str | None = None,
        view_id: str | None = None,
    ) -> HarnessTarget:
        resolved_series = series_uid
        phase = None
        if view_id:
            view = self.session.view(study_uid, view_id)
            if resolved_series is None:
                resolved_series = view.series_uid
            # A measurement made on a view reads the time point that view shows.
            phase = view.phase or None
        return self.session.target(study_uid, series_uid=resolved_series).at_phase(phase)

    def measure_distance(
        self,
        study_uid: str,
        p1: tuple[float, float, float] | None = None,
        p2: tuple[float, float, float] | None = None,
        frame: str = "voxel",
        view_id: str | None = None,
        mark_ids: tuple[str, ...] = (),
        series_uid: str | None = None,
    ) -> Measured:
        self.session.guard(study_uid)
        target = self._target_for(study_uid, series_uid=series_uid, view_id=view_id)
        _spacing_check(target)
        if mark_ids:
            points = self.session.mark_points(study_uid, mark_ids)
            if len(points) != 2:
                raise ToolRefusal(
                    "unknown_ref", "measure_distance takes exactly two mark ids"
                )
            p1, p2 = points
            frame = "patient"
        if p1 is None or p2 is None:
            raise ToolRefusal(
                "wrong_arguments", "give two points, or two mark ids from a rendered view"
            )
        return self._remember(
            study_uid, distance(target.geometry, p1, p2, frame=frame, view_id=view_id)
        )

    def measure_mask(self, study_uid: str, observation_id: str) -> Measured:
        self.session.guard(study_uid)
        return self._remember(
            study_uid, self.session.mask_for_observation(study_uid, observation_id)
        )

    def measure_bidimensional(
        self,
        study_uid: str,
        mask_id: str | None = None,
        observation_id: str | None = None,
        slice_index: int | None = None,
        view_id: str | None = None,
        points: tuple[tuple[float, float, float], ...] | None = None,
        frame: str = "voxel",
        mark_ids: tuple[str, ...] = (),
        series_uid: str | None = None,
    ) -> Measured:
        """Longest in-plane diameter and the longest perpendicular to it."""
        self.session.guard(study_uid)
        target = self._target_for(study_uid, series_uid=series_uid, view_id=view_id)
        _spacing_check(target)
        if mark_ids:
            resolved = self.session.mark_points(study_uid, mark_ids)
            if len(resolved) != 4:
                raise ToolRefusal(
                    "unknown_ref", "measure_bidimensional takes four mark ids (2 long, 2 short)"
                )
            points = resolved
            frame = "patient"
        if points is not None:
            if len(points) != 4:
                raise ToolRefusal(
                    "wrong_arguments",
                    "measure_bidimensional points requires four 3-D points (2 long, 2 short)",
                )
            measured = bidimensional_from_points(
                target.geometry,
                (points[0], points[1], points[2], points[3]),
                frame=frame,
                view_id=view_id,
            )
            return self._remember(study_uid, measured)
        mask, artifact_id = self.session.any_mask(study_uid, mask_id, observation_id)
        measured = bidimensional(
            mask, target.geometry, slice_index=slice_index, artifact_id=artifact_id, view_id=view_id
        )
        return self._remember(study_uid, measured)

    def measure_roi(
        self,
        study_uid: str,
        observation_id: str | None = None,
        center_mm: tuple[float, float, float] | None = None,
        radius_mm: float | None = None,
        mask_id: str | None = None,
        series_uid: str | None = None,
        phase: int | None = None,
    ) -> Measured:
        self.session.guard(study_uid)
        target = self.session.target(study_uid, series_uid=series_uid).at_phase(phase)
        if mask_id:
            mask, _ = self.session.mask_array(study_uid, mask_id)
            stats = roi_stats(target, mask=mask)
        elif observation_id:
            mask, _ = self.session.observation_mask_array(study_uid, observation_id)
            stats = roi_stats(target, mask=mask)
        else:
            if center_mm is None or radius_mm is None:
                raise ToolRefusal(
                    "wrong_arguments",
                    "give mask_id, observation_id, or center_mm and radius_mm",
                )
            stats = roi_stats(target, center_mm=center_mm, radius_mm=radius_mm)
        return self._remember(study_uid, stats.model_copy(update={"phase": target.phase}))

    def measure_ratio(
        self,
        study_uid: str,
        numerator: float | None = None,
        denominator: float | None = None,
        label: str | None = None,
        evidence_refs: tuple[str, ...] = (),
        view_refs: tuple[str, ...] = (),
        view_id: str | None = None,
        numerator_measurement_id: str | None = None,
        denominator_measurement_id: str | None = None,
    ) -> Measured:
        """A dimensionless ratio. Either raw numbers, or two measurement ids.

        Prefer the ids: a ratio built from typed numbers cannot be traced back to
        the instruments, and the tool catalogue's rule is ids in, ids out.
        """
        self.session.guard(study_uid)
        if numerator_measurement_id and denominator_measurement_id:
            numerator = _measurement_scalar(
                self.session.measurement(study_uid, numerator_measurement_id)
            )
            denominator = _measurement_scalar(
                self.session.measurement(study_uid, denominator_measurement_id)
            )
        if numerator is None or denominator is None:
            raise ToolRefusal(
                "wrong_arguments",
                "give numerator and denominator, or two measurement ids",
            )
        if view_id:
            self.session.view(study_uid, view_id)
        return self._remember(
            study_uid,
            ratio(
                numerator, denominator, label=label, evidence_refs=evidence_refs,
                view_refs=view_refs, view_id=view_id,
            ),
        )

    def measure_area(
        self,
        study_uid: str,
        observation_id: str | None = None,
        mask_id: str | None = None,
        slice_index: int | None = None,
        series_uid: str | None = None,
    ) -> Measured:
        self.session.guard(study_uid)
        target = self.session.target(study_uid, series_uid=series_uid)
        _spacing_check(target)
        mask, _ = self.session.any_mask(study_uid, mask_id, observation_id)
        return self._remember(
            study_uid, area(mask, target.geometry, slice_index=slice_index)
        )

    def measure_angle(
        self,
        study_uid: str,
        p1: tuple[float, float, float] | None = None,
        vertex: tuple[float, float, float] | None = None,
        p2: tuple[float, float, float] | None = None,
        frame: str = "voxel",
        view_id: str | None = None,
        mark_ids: tuple[str, ...] = (),
        series_uid: str | None = None,
    ) -> Measured:
        self.session.guard(study_uid)
        target = self._target_for(study_uid, series_uid=series_uid, view_id=view_id)
        if mark_ids:
            points = self.session.mark_points(study_uid, mark_ids)
            if len(points) != 3:
                raise ToolRefusal("unknown_ref", "measure_angle takes exactly three mark ids")
            p1, vertex, p2 = points
            frame = "patient"
        if p1 is None or vertex is None or p2 is None:
            raise ToolRefusal(
                "wrong_arguments", "give three points, or three mark ids from a rendered view"
            )
        return self._remember(
            study_uid,
            angle(target.geometry, p1, vertex, p2, frame=frame, view_id=view_id),
        )

    def measure_cobb(
        self,
        study_uid: str,
        line1: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        line2: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        frame: str = "voxel",
        view_id: str | None = None,
        mark_ids: tuple[str, ...] = (),
        series_uid: str | None = None,
    ) -> Measured:
        self.session.guard(study_uid)
        target = self._target_for(study_uid, series_uid=series_uid, view_id=view_id)
        plane_normal = None
        if view_id:
            view = self.session.view(study_uid, view_id)
            plane_normal = view.normal
        if mark_ids:
            pts = self.session.mark_points(study_uid, mark_ids)
            if len(pts) != 4:
                raise ToolRefusal("unknown_ref", "measure_cobb takes exactly four mark ids")
            line1 = (pts[0], pts[1])
            line2 = (pts[2], pts[3])
            frame = "patient"
        if line1 is None or line2 is None:
            raise ToolRefusal(
                "wrong_arguments",
                "give line1 and line2 (two endpoints each), or four mark ids",
            )
        return self._remember(
            study_uid,
            cobb(
                target.geometry,
                line1,
                line2,
                frame=frame,
                plane_normal=plane_normal,
                view_id=view_id,
            ),
        )

    def measure_profile(
        self,
        study_uid: str,
        p1: tuple[float, float, float] | None = None,
        p2: tuple[float, float, float] | None = None,
        frame: str = "patient",
        width_mm: float = 0.0,
        view_id: str | None = None,
        mark_ids: tuple[str, ...] = (),
        series_uid: str | None = None,
    ) -> Measured:
        self.session.guard(study_uid)
        target = self._target_for(study_uid, series_uid=series_uid, view_id=view_id)
        _spacing_check(target)
        if mark_ids:
            points = self.session.mark_points(study_uid, mark_ids)
            if len(points) != 2:
                raise ToolRefusal("unknown_ref", "measure_profile takes exactly two mark ids")
            p1, p2 = points
            frame = "patient"
        if p1 is None or p2 is None:
            raise ToolRefusal("wrong_arguments", "give two points or two mark ids")
        return self._remember(
            study_uid,
            quantify.profile(
                target, p1, p2, frame=frame, width_mm=width_mm, view_id=view_id
            ),
        )

    def measure_histogram(
        self,
        study_uid: str,
        mask_id: str | None = None,
        observation_id: str | None = None,
        below: float | None = None,
        above: float | None = None,
    ) -> Measured:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        mask, artifact_id = self.session.any_mask(study_uid, mask_id, observation_id)
        return self._remember(
            study_uid,
            quantify.histogram(
                target, mask, below=below, above=above, artifact_id=artifact_id
            ),
        )

    def measure_probe(
        self,
        study_uid: str,
        point_mm: tuple[float, float, float],
        series_uid: str | None = None,
        phase: int | None = None,
        view_id: str | None = None,
    ) -> Measured:
        """The stored value of the one voxel containing a patient point (LPS mm)."""
        self.session.guard(study_uid)
        target = self._target_for(study_uid, series_uid=series_uid, view_id=view_id)
        return self._remember(
            study_uid, quantify.probe(target.at_phase(phase), point_mm, view_id=view_id)
        )

    def measure_time_curve(
        self,
        study_uid: str,
        mask_id: str | None = None,
        center_mm: tuple[float, float, float] | None = None,
        radius_mm: float | None = None,
        direction: str = "up",
        series_uid: str | None = None,
    ) -> Measured:
        """Region mean at every phase of a 4D series, with peak, slope, washout and area."""
        self.session.guard(study_uid)
        target = self.session.target(study_uid, series_uid=series_uid)
        mask = None
        if mask_id:
            mask, _ = self.session.mask_array(study_uid, mask_id)
        elif center_mm is None or radius_mm is None:
            raise ToolRefusal("wrong_arguments", "give mask_id, or center_mm and radius_mm")
        return self._remember(
            study_uid,
            quantify.time_curve(
                target, mask=mask, center_mm=None if mask_id else center_mm,
                radius_mm=None if mask_id else radius_mm, direction=direction,
            ),
        )

    def measure_change(
        self,
        before_measurement_id: str,
        after_measurement_id: str,
        *,
        study_uid: str | None = None,
        interval_days: float | None = None,
    ) -> Measured:
        """Change between two measurements of the same thing at two times."""
        first = self.session.lookup_measurement(before_measurement_id, study_uid)
        second = self.session.lookup_measurement(after_measurement_id, study_uid)
        if type(first) is not type(second):
            raise ToolRefusal(
                "wrong_arguments",
                "measure_change needs two measurements of the same kind "
                f"({type(first).__name__} vs {type(second).__name__})",
            )
        value_a, unit, kind = _comparable(first)
        value_b, _, _ = _comparable(second)
        result = quantify.change(
            value_a, value_b, unit=unit, interval_days=interval_days, kind=kind
        )
        study = study_uid or "comparison"
        sources = self.session.measurement_sources((before_measurement_id, after_measurement_id))
        return Measured(self.session.remember_measurement(study, result, sources=sources), result)

    # -- segmentation -----------------------------------------------------
    def segment_region(
        self,
        study_uid: str,
        hu_min: float,
        hu_max: float,
        seed_mm: tuple[float, float, float] | None = None,
        seed_voxel: tuple[int, int, int] | None = None,
        max_radius_mm: float = 30.0,
        label: str = "threshold region",
        series_uid: str | None = None,
        phase: int | None = None,
    ) -> StoredMask:
        self.session.guard(study_uid)
        target = self.session.target(study_uid, series_uid=series_uid).at_phase(phase)
        if target.projection:
            raise ToolRefusal(
                "wrong_modality",
                "region growing needs a volumetric CT series. A radiograph has no HU range "
                "and no 3-D connectivity.",
                try_tools=("segment_threshold", "segment_shape"),
            )
        result = self.session.segment(
            target,
            SegmentRequest(
                seed_mm=seed_mm,
                seed_voxel=seed_voxel,
                hu_min=hu_min,
                hu_max=hu_max,
                max_radius_mm=max_radius_mm,
                label=label,
            ),
        )
        phased = result.measurement.model_copy(update={"phase": target.phase})
        return self._store_mask(study_uid, result.model_copy(update={"measurement": phased}), label=label)

    def _store_mask(self, study_uid: str, result: SegmentationResult, *, label: str) -> StoredMask:
        self.session.own_mask(study_uid, result.artifact_id)
        measured = self._remember(study_uid, result.measurement)
        return StoredMask(
            mask_id=result.artifact_id,
            measurement_id=measured.measurement_id,
            measurement=result.measurement,
            label=label,
        )

    def segment_threshold(
        self,
        study_uid: str,
        min: float,
        max: float,
        bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        within_mask_id: str | None = None,
        connected_to: tuple[int, int, int] | None = None,
        label: str = "threshold mask",
        series_uid: str | None = None,
    ) -> StoredMask:
        self.session.guard(study_uid)
        target = self.session.target(study_uid, series_uid=series_uid)
        _spacing_check(target)
        parent = None
        if within_mask_id:
            parent, _ = self.session.mask_array(study_uid, within_mask_id)
        result = segment_tools.segment_threshold(
            target,
            segment_tools.ThresholdRequest(
                min=min,
                max=max,
                bbox_mm=bbox_mm,
                within_mask=parent,
                connected_to=connected_to,
            ),
            self.session.artifacts,
            label=label,
        )
        return self._mask_result(study_uid, result)

    def segment_shape(
        self,
        study_uid: str,
        shape: str,
        slices: tuple[tuple[int, tuple[tuple[float, float, float], ...]], ...],
        interpolate: bool = True,
        label: str = "shape mask",
    ) -> StoredMask:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        _spacing_check(target)
        result = segment_tools.segment_shape(
            target,
            segment_tools.ShapeRequest(shape=shape, slices=slices, interpolate=interpolate),
            self.session.artifacts,
            label=label,
        )
        return self._mask_result(study_uid, result)

    def edit_mask(
        self,
        study_uid: str,
        op: str,
        mask_ids: tuple[str, ...],
        radius_mm: float | None = None,
        label: str = "edited mask",
    ) -> StoredMask:
        self.session.guard(study_uid)
        target = self.session.target(study_uid)
        masks = [self.session.mask_array(study_uid, mask_id)[0] for mask_id in mask_ids]
        result = segment_tools.edit_mask(
            target,
            masks,
            segment_tools.EditRequest(op=op, radius_mm=radius_mm),
            self.session.artifacts,
            label=label,
        )
        return self._mask_result(study_uid, result)

    def _mask_result(self, study_uid: str, result: segment_tools.MaskResult) -> StoredMask:
        self.session.own_mask(study_uid, result.artifact_id)
        measured = self._remember(study_uid, result.measurement)
        return StoredMask(
            mask_id=result.artifact_id,
            measurement_id=measured.measurement_id,
            measurement=result.measurement,
            label=result.label,
        )

    # -- calculators ------------------------------------------------------
    def list_calculators(self) -> list[dict]:
        return calc.list_calculators()

    def calculate(
        self, name: str, inputs: dict[str, tuple[str, ...]], version: int | None = None
    ) -> Measured:
        """A formula over measurement ids. A typed number is not accepted."""
        del version
        resolved: dict[str, list[dict]] = {}
        for role, ids in inputs.items():
            resolved[role] = [
                self.session.lookup_measurement(mid).model_dump(mode="json") for mid in ids
            ]
        result = calc.calculate(name, resolved)
        sources = self.session.measurement_sources(tuple(mid for ids in inputs.values() for mid in ids))
        return Measured(self.session.remember_measurement("calculation", result, sources=sources), result)

    # -- evidence and writes ---------------------------------------------
    def get_evidence(self, study_uid: str) -> dict:
        self.session.guard(study_uid, check_pixels=False)
        evidence = self.session.evidence(study_uid)
        findings = [
            {
                "id": finding.get("id"),
                "concept": finding.get("concept"),
                "presence": finding.get("presence"),
                "grade": finding.get("grade"),
                "status": finding.get("status"),
                "summary": finding.get("summary"),
                "observation_ids": finding.get("observation_ids", []),
            }
            for finding in evidence.get("findings", ())
        ]
        observations = []
        for observation in evidence.get("observations", ()):
            ref = observation.get("geometry") or {}
            voxel = ref.get("voxel") or {}
            observations.append(
                {
                    "id": observation.get("id"),
                    "concept": observation.get("concept"),
                    "presence": observation.get("presence"),
                    "derivation": observation.get("derivation"),
                    "slice_index": voxel.get("k"),
                    "has_mask": bool(ref.get("mask")),
                    "measurements": [
                        {
                            "concept": (m.get("concept") or {}).get("display"),
                            "value": (m.get("quantity") or {}).get("value"),
                            "unit": (m.get("quantity") or {}).get("unit"),
                        }
                        for m in observation.get("measurements", ())
                    ],
                }
            )
        return {
            "study_uid": study_uid,
            "findings": findings,
            "observations": observations,
        }

    def _require_writes(self) -> None:
        if not self.session.settings.mcp_allow_writes:
            raise WritesDisabled(
                "write tools are disabled; start the server with "
                "RADION_MCP_ALLOW_WRITES=true to propose findings and reports"
            )

    def propose_finding(
        self,
        study_uid: str,
        concept: dict,
        presence: str = "present",
        evidence_refs: tuple[str, ...] = (),
        view_refs: tuple[str, ...] = (),
        measurement_ids: tuple[str, ...] = (),
        geometry: dict | None = None,
        text: str | None = None,
    ) -> dict:
        self.session.guard(study_uid)
        self._require_writes()
        measurements = tuple(self.session.measurement(study_uid, mid) for mid in measurement_ids)
        proposal = Proposal(
            concept=CodedConcept.model_validate(concept),
            presence=Presence(presence),
            geometry=GeometryRef.model_validate(geometry) if geometry else None,
            evidence_refs=tuple(evidence_refs),
            view_refs=tuple(view_refs),
            measurements=measurements,
            text=text,
        )
        draft = propose(
            self.session.evidence(study_uid),
            proposal,
            known_views=self.session.known_view_ids(study_uid),
        )
        return draft.model_dump(mode="json")

    def draft_report(self, study_uid: str, lines: list[dict]) -> DraftReport:
        self.session.guard(study_uid)
        self._require_writes()
        entries = []
        for line in lines:
            measurement_ids = line.get("measurement_ids", ())
            entries.append(
                ReportLine(
                    text=str(line["text"]),
                    section=str(line.get("section", "impression")),
                    evidence_refs=tuple(line.get("evidence_refs", ())),
                    view_refs=tuple(line.get("view_refs", ())),
                    measurements=tuple(
                        self.session.measurement(study_uid, mid) for mid in measurement_ids
                    ),
                )
            )
        return build_draft(
            self.session.evidence(study_uid),
            entries,
            known_views=self.session.known_view_ids(study_uid),
        )

    def list_measurements(self, study_uid: str | None = None) -> list[dict]:
        return self.session.measurement_table(study_uid)

    def get_template(self, exam_type: str, language: str = "en") -> dict:
        from radion.harness.templates import get_template

        return get_template(exam_type, language=language)

    def save_key_image(
        self,
        study_uid: str,
        view_id: str,
        measurement_ids: tuple[str, ...] = (),
        note: str | None = None,
    ) -> dict:
        self.session.guard(study_uid)
        self._require_writes()
        view = self.session.view(study_uid, view_id)
        for measurement_id in measurement_ids:
            self.session.measurement(study_uid, measurement_id)
        return self.session.save_key_image(
            study_uid, view, measurement_ids=measurement_ids, note=note
        )

    def export_annotations(
        self,
        study_uid: str,
        measurement_ids: tuple[str, ...] = (),
        mask_ids: tuple[str, ...] = (),
    ) -> dict:
        self.session.guard(study_uid)
        self._require_writes()
        return self.session.export_annotations(
            study_uid, measurement_ids=measurement_ids, mask_ids=mask_ids
        )


def target_for_zoom(session: HarnessSession, study_uid: str) -> HarnessTarget:
    return session.target(study_uid)


def _measurement_scalar(measurement) -> float:  # noqa: ANN001
    value, _unit, _kind = _comparable(measurement)
    return value


def _comparable(measurement) -> tuple[float, str, str]:  # noqa: ANN001
    """The scalar a measurement carries, its unit, and the kind of quantity."""
    payload = measurement.model_dump(mode="json") if hasattr(measurement, "model_dump") else measurement
    kind = payload.get("kind")
    if kind == "mask":
        return float(payload["volume_mm3"]), "mm3", "volume"
    if kind == "bidimensional":
        return float(payload["long_mm"]), "mm", "diameter"
    if kind == "distance":
        return float(payload["mm"]), "mm", "distance"
    if kind == "area":
        return float(payload["area_mm2"]), "mm2", "area"
    if kind == "roi":
        return float(payload["mean"]), str(payload.get("unit") or "HU"), "density"
    if kind == "ratio":
        return float(payload["value"]), "ratio", "ratio"
    if kind == "angle":
        return float(payload["degrees"]), "deg", "angle"
    if kind == "cobb":
        return float(payload["degrees"]), "deg", "angle"
    if kind == "calculation":
        return float(payload["value"]), str(payload.get("unit") or ""), "calculation"
    raise HarnessError(f"a {kind!r} measurement has no comparable value")


__all__ = [
    "AngleMeasurement",
    "AreaMeasurement",
    "BidimensionalMeasurement",
    "CobbMeasurement",
    "DistanceMeasurement",
    "GroundingError",
    "HarnessTools",
    "MaskMeasurement",
    "Measured",
    "RatioMeasurement",
    "RoiStats",
    "SegmentationResult",
    "StoredMask",
    "ToolRefusal",
    "WritesDisabled",
]
