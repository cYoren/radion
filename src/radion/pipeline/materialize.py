"""Materialising adapter drafts into evidence.

This is the seam where a tool's output stops being a tool's private business and
becomes part of the evidence graph: masks are persisted and addressed by
digest, geometry is resolved into patient space, SOP instances are attached, and
a deterministic observation id is minted.

Doing this centrally (instead of in each adapter) is what makes provenance and
traceability uniform: there is exactly one code path that can create an
Observation.
"""

from __future__ import annotations

import numpy as np

from radion.domain.evidence import Observation, make_observation
from radion.domain.geometry import (
    BoundingBoxMM,
    GeometryRef,
    InstanceRef,
    MaskRef,
    PatientPoint,
    VoxelPoint,
)
from radion.storage.artifacts import ArtifactStore
from radion.tools.base import LabelVolumeDraft, ObservationDraft, ToolContext, ToolResult

VoxelBox = tuple[tuple[int, int, int], tuple[int, int, int]]


class MaterialisationError(RuntimeError):
    pass


def persist_masks(
    result: ToolResult,
    ctx: ToolContext,
    artifacts: ArtifactStore,
) -> tuple[dict[int, MaskRef], dict[int, VoxelBox], dict[int, dict]]:
    """Persist label volumes.

    Returns ``segment_number -> MaskRef``, ``segment_number -> voxel bbox`` and
    ``segment_number -> export metadata`` (labels and SEG codes). Bounding boxes
    are computed here, while each label is already being scanned for its voxel
    count, so no second pass over the volume is needed.

    Segment numbers must be unique across a run's label volumes: the observation
    drafts cite them by number alone, and an ambiguous citation would make an
    exported SEG point at the wrong structure.
    """
    refs: dict[int, MaskRef] = {}
    boxes: dict[int, VoxelBox] = {}
    specs: dict[int, dict] = {}
    for draft in result.label_volumes:
        if not isinstance(draft, LabelVolumeDraft):
            raise MaterialisationError(f"expected LabelVolumeDraft, got {type(draft).__name__}")
        if draft.array.shape != ctx.volume.shape:
            raise MaterialisationError(
                f"mask shape {draft.array.shape} does not match volume {ctx.volume.shape}; "
                "a mask that is not voxel-aligned cannot be cited as evidence"
            )
        stored = artifacts.save_array(draft.array, kind=f"labelvolume:{draft.name}")
        for label in draft.labels:
            if label.segment_number in specs:
                raise MaterialisationError(
                    f"segment number {label.segment_number} declared twice in one run "
                    f"({specs[label.segment_number]['label']!r} and {label.label!r}); "
                    "observation drafts reference segments by number, so this is ambiguous"
                )
            specs[label.segment_number] = {
                "label": label.label,
                "description": label.description,
                "category": label.category.model_dump(mode="json"),
                "type": label.type_concept.model_dump(mode="json"),
                "algorithm_name": label.algorithm_name,
                "tracking_id": label.description[:64],
            }
            mask = draft.array == label.segment_number
            count = int(mask.sum())
            refs[label.segment_number] = MaskRef(
                artifact_id=stored.artifact_id,
                segment_number=label.segment_number,
                label=label.label,
                num_voxels=count,
                voxel_volume_mm3=ctx.voxel_volume_mm3,
            )
            if count:
                voxels = np.argwhere(mask)
                lo = voxels.min(axis=0)
                hi = voxels.max(axis=0)
                boxes[label.segment_number] = (
                    (int(lo[0]), int(lo[1]), int(lo[2])),
                    (int(hi[0]), int(hi[1]), int(hi[2])),
                )
    return refs, boxes, specs


def materialise_observations(
    *,
    run_id: str,
    tool_id: str,
    drafts: list[ObservationDraft],
    ctx: ToolContext,
    masks: dict[int, MaskRef],
    segment_boxes: dict[int, VoxelBox],
    segment_specs: dict[int, dict],
) -> list[Observation]:
    observations: list[Observation] = []
    for draft in drafts:
        geometry = _build_geometry(draft, ctx, masks, segment_boxes)
        attributes = dict(draft.attributes)
        if draft.segment_number is not None and draft.segment_number in segment_specs:
            attributes["segment_label"] = segment_specs[draft.segment_number]
        observations.append(
            make_observation(
                study_uid=ctx.study.study_uid,
                tool_run_id=run_id,
                tool_id=tool_id,
                kind=draft.kind,
                derivation=draft.derivation,
                concept=draft.concept,
                presence=draft.presence,
                anatomy=draft.anatomy,
                laterality=draft.laterality,
                location_text=draft.location_text or _describe_location(draft),
                geometry=geometry,
                measurements=draft.measurements,
                confidence=draft.confidence,
                severity=draft.severity,
                text=draft.text,
                attributes=attributes,
                local_key=draft.local_key,
            )
        )
    return observations


def _build_geometry(
    draft: ObservationDraft,
    ctx: ToolContext,
    masks: dict[int, MaskRef],
    segment_boxes: dict[int, VoxelBox],
) -> GeometryRef | None:
    has_spatial = any(
        value is not None
        for value in (draft.voxel, draft.point_mm, draft.bbox_mm, draft.segment_number, draft.slice_range)
    )
    if not has_spatial:
        return None

    mask_ref: MaskRef | None = None
    bbox: BoundingBoxMM | None = None
    slice_range = draft.slice_range

    if draft.segment_number is not None:
        mask_ref = masks.get(draft.segment_number)
        if mask_ref is None:
            raise MaterialisationError(
                f"observation cites segment {draft.segment_number} but the tool produced no such mask"
            )
        voxel_box = segment_boxes.get(draft.segment_number)
        if voxel_box is not None:
            bbox = ctx.geometry.voxel_bbox_to_patient(voxel_box[0], voxel_box[1])
            if slice_range is None:
                slice_range = (voxel_box[0][0], voxel_box[1][0])

    if draft.bbox_mm is not None:
        bbox = BoundingBoxMM(min=draft.bbox_mm[0], max=draft.bbox_mm[1])

    point: PatientPoint | None = None
    voxel_point: VoxelPoint | None = None
    if draft.voxel is not None:
        k, j, i = draft.voxel
        voxel_point = VoxelPoint(i=i, j=j, k=k)
        point = ctx.geometry.voxel_to_patient(i, j, k)
    elif draft.point_mm is not None:
        point = PatientPoint(x=draft.point_mm[0], y=draft.point_mm[1], z=draft.point_mm[2])
    elif bbox is not None:
        point = bbox.center

    instances = tuple(
        InstanceRef(sop_instance_uid=uid, series_uid=ctx.series.series_uid)
        for uid in ctx.instance_uids(slice_range)
    )

    return GeometryRef(
        frame_of_reference_uid=ctx.geometry.frame_of_reference_uid,
        point=point,
        voxel=voxel_point,
        bbox=bbox,
        instances=instances,
        mask=mask_ref,
    )


def _describe_location(draft: ObservationDraft) -> str | None:
    parts = []
    if draft.anatomy:
        parts.append(draft.anatomy.display)
    if draft.laterality and draft.laterality.value not in ("n/a", "unspecified"):
        parts.append(draft.laterality.value)
    return ", ".join(parts) if parts else None
