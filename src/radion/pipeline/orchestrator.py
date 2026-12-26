"""The pipeline: ingest -> classify -> route -> run -> fuse -> report.

This module is the only place that knows the order of operations. Tools know
nothing about routing; the router knows nothing about pixels; fusion knows
nothing about DICOM. That is the whole point of the decomposition.

Failure policy: a tool that crashes does not fail the study. The run is recorded
as failed with its error, the remaining tools continue, and the report states
which analyses were not performed. A study where every tool failed still
produces a bundle - an empty result that says *why* is more useful than a 500.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field

from radion.config import PIPELINE_VERSION, PLATFORM_VERSION, Settings
from radion.dicom.classify import classify
from radion.dicom.ingest import StudyBundle, StudySource, load_study
from radion.domain.evidence import (
    EvidenceBundle,
    PipelineMetrics,
    RunStatus,
    ToolRun,
    canonical_json,
    content_id,
    utcnow,
)
from radion.domain.geometry import VolumeGeometry
from radion.domain.study import ClinicalContext, StudyContext, StudyMeta
from radion.pipeline.hardware import detect_hardware
from radion.pipeline.materialize import materialise_observations, persist_masks
from radion.pipeline.provenance import ResourceTracker, build_provenance
from radion.reasoning.fusion import fuse
from radion.reasoning.narrative import NarrativeConfig
from radion.reasoning.report import build_report
from radion.storage.artifacts import ArtifactStore
from radion.tools.base import AdapterError, ToolContext
from radion.tools.registry import ToolRegistry, get_registry
from radion.tools.router import RoutingPlan, route

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    pass


@dataclass
class AnalysisResult:
    bundle: EvidenceBundle
    plan: RoutingPlan
    study: StudyContext
    warnings: dict[str, list[str]] = field(default_factory=dict)
    reused: bool = False
    #: Study data ingest could not read (only non-empty when partial ingest
    #: was explicitly allowed).
    dropped: list[str] = field(default_factory=list)
    #: ``Volume.images_digest`` of the primary series that was analysed.
    images_digest: str | None = None

    @property
    def bundle_id(self) -> str:
        return self.bundle.bundle_id


def build_study_context(study: StudyBundle, clinical: ClinicalContext | None = None) -> StudyContext:
    classification = classify(study)
    meta = StudyMeta(
        study_uid=study.study_uid,
        study_date=study.study_date,
        study_description=study.study_description,
        series=study.series,
    )
    return StudyContext(meta=meta, classification=classification, clinical=clinical)


def content_key(
    study: StudyContext,
    tool_versions: dict[str, str],
    *,
    pixel_digest: str | None = None,
    clinical_task: str | None = None,
    tool_inputs: dict[str, dict] | None = None,
) -> str:
    """Identity of a computation: same pixels, same request, same tools.

    Deliberately excludes wall-clock time so that re-running an unchanged study
    reuses the previous result rather than burning GPU time again. Everything
    that can change the result is in it: the primary series' pixel digest (a
    re-sent series with the same instance count and spacing is still new
    data), the clinical task that shaped routing, and each tool's parameters
    and weights digest. Leaving any of these out would let a new result be
    stored and released under an old bundle id.
    """
    primary = study.primary_series()
    payload = {
        "study": study.study_uid,
        "series": primary.series_uid if primary else None,
        "instances": primary.num_instances if primary else 0,
        "spacing": (primary.effective_slice_spacing_mm if primary else None),
        "pixels": pixel_digest,
        "clinical_task": clinical_task,
        "pipeline": PIPELINE_VERSION,
        "tools": dict(sorted(tool_versions.items())),
        "tool_inputs": {k: tool_inputs[k] for k in sorted(tool_inputs or {})},
    }
    return hashlib.blake2b(canonical_json(payload).encode(), digest_size=12).hexdigest()


def analyse(
    source: StudySource,
    settings: Settings,
    *,
    artifacts: ArtifactStore | None = None,
    registry: ToolRegistry | None = None,
    clinical: ClinicalContext | None = None,
    clinical_task: str | None = None,
    narrative: NarrativeConfig | None = None,
) -> AnalysisResult:
    started = time.monotonic()
    # `or` would be wrong here: an explicitly empty registry is falsy, and the
    # caller means "no tools", not "use the builtins".
    if registry is None:
        registry = get_registry()
    artifacts = artifacts or ArtifactStore(settings.artifacts_dir)

    ingest_started = time.monotonic()
    study = load_study(source)
    if study.is_partial and not settings.ingest_allow_partial:
        raise PipelineError(
            "incomplete study: not every file of this study could be read, so an analysis "
            "would silently see less than the archive holds. Dropped: "
            + "; ".join(study.dropped)
            + ". Fix or re-send the study, or set RADION_INGEST_ALLOW_PARTIAL=true to "
            "analyse what was read."
        )
    if not study.volumes:
        modalities = sorted({s.modality.value for s in study.series}) or ["unknown"]
        planar = any(m in {"MG", "US", "XA"} for m in modalities)
        reason = (
            "these modalities are two-dimensional or cine and this build has no 2-D "
            "pipeline (see ROADMAP Phase 4)"
            if planar
            else "no series contained a geometrically valid volume"
        )
        raise PipelineError(
            f"unsupported study: modality {'/'.join(modalities)}. {reason}. "
            "This build analyses chest CT volumes and planar radiographs (CR/DX) only. "
            f"Per-series notes: {study.warnings}"
        )
    context = build_study_context(study, clinical)
    ingest_time = time.monotonic() - ingest_started

    hardware = detect_hardware(settings.device)
    routing_started = time.monotonic()
    plan = route(context, registry, hardware, settings.routing_policy(clinical_task))
    routing_time = time.monotonic() - routing_started

    if not plan.selected:
        logger.warning("no tools selected for study %s", context.study_uid)

    primary = context.primary_series()
    if primary is None or primary.series_uid not in study.volumes:
        raise PipelineError("no primary volumetric series available for inference")
    volume = study.volumes[primary.series_uid]
    pixel_digest = volume.pixel_digest()

    selected_versions = {decision.tool_id: decision.tool_version for decision in plan.selected}
    tool_inputs = {}
    for decision in plan.selected:
        manifest = registry.get(decision.tool_id).manifest
        tool_inputs[decision.tool_id] = {
            "parameters": manifest.parameters,
            "weights_digest": manifest.weights_digest,
        }
    key = content_key(
        context,
        selected_versions,
        pixel_digest=pixel_digest,
        clinical_task=clinical_task,
        tool_inputs=tool_inputs,
    )
    bundle_id = content_id("bnd", key)

    runs: list[ToolRun] = []
    observations = []
    warnings: dict[str, list[str]] = {}
    inference_started = time.monotonic()

    for decision in plan.selected:
        entry = registry.get(decision.tool_id)
        adapter = entry.instantiate()
        run_id = f"{bundle_id}_{decision.tool_id}"
        tracker = ResourceTracker(device=hardware.device if entry.manifest.resources.needs_gpu else "cpu")
        tracker.start()
        wall_started = utcnow()

        ctx = ToolContext(
            study=context,
            series=primary,
            volume=volume.array,
            geometry=volume.geometry,
            instances=volume.instances,
            run_id=run_id,
            device=hardware.device,
            logger=logger,
        )

        try:
            result = adapter.run(ctx)
        except Exception as exc:  # noqa: BLE001 - one tool's crash must not sink the study
            # AdapterError is the declared failure; anything else is a bug in
            # the tool, which is still that tool's failure, recorded with its
            # type, and not a reason to lose every other tool's evidence.
            tracker.stop()
            if not isinstance(exc, AdapterError):
                logger.exception("tool %s crashed", decision.tool_id)
                exc = AdapterError(f"unexpected {type(exc).__name__}: {exc}")
            runs.append(
                ToolRun(
                    id=run_id,
                    study_uid=context.study_uid,
                    tool_id=decision.tool_id,
                    tool_version=decision.tool_version,
                    status=RunStatus.FAILED,
                    selection_reason=plan.reason_for(decision.tool_id),
                    support_score=decision.score,
                    error=str(exc),
                )
            )
            warnings.setdefault(decision.tool_id, []).append(str(exc))
            logger.warning("tool %s failed: %s", decision.tool_id, exc)
            continue

        resource = tracker.stop()
        wall_finished = utcnow()

        if result.skipped_reason and not result.observations:
            runs.append(
                ToolRun(
                    id=run_id,
                    study_uid=context.study_uid,
                    tool_id=decision.tool_id,
                    tool_version=decision.tool_version,
                    status=RunStatus.ABSTAINED,
                    selection_reason=plan.reason_for(decision.tool_id),
                    support_score=decision.score,
                    skipped_reason=result.skipped_reason,
                )
            )
            warnings.setdefault(decision.tool_id, []).extend(result.warnings)
            continue

        masks, boxes, specs = persist_masks(result, ctx, artifacts)
        produced = materialise_observations(
            run_id=run_id,
            tool_id=decision.tool_id,
            drafts=result.observations,
            ctx=ctx,
            masks=masks,
            segment_boxes=boxes,
            segment_specs=specs,
        )

        extras = {
            **adapter.provenance_extras(ctx),
            "parameters": {**entry.manifest.parameters, **result.attributes.get("parameters", {})},
            # The digest of the exact voxels the tool was given, so the
            # provenance names the input rather than claiming none.
            "pixel_digest": pixel_digest,
        }
        provenance = build_provenance(
            manifest=entry.manifest,
            adapter=adapter,
            ctx=ctx,
            series=primary,
            geometry=volume.geometry,
            resource=resource,
            started_at=wall_started,
            finished_at=wall_finished,
            extras=extras,
        )
        runs.append(
            ToolRun(
                id=run_id,
                study_uid=context.study_uid,
                tool_id=decision.tool_id,
                tool_version=decision.tool_version,
                status=RunStatus.SUCCEEDED,
                selection_reason=plan.reason_for(decision.tool_id),
                support_score=decision.score,
                provenance=provenance,
                observation_ids=tuple(o.id for o in produced),
            )
        )
        observations.extend(produced)
        if result.warnings:
            warnings.setdefault(decision.tool_id, []).extend(result.warnings)

    # Record tools that were considered and not run, so "not asked" is visible.
    for decision in plan.skipped:
        runs.append(
            ToolRun(
                id=f"{bundle_id}_{decision.tool_id}_skipped",
                study_uid=context.study_uid,
                tool_id=decision.tool_id,
                tool_version=decision.tool_version,
                status=RunStatus.SKIPPED,
                selection_reason=plan.reason_for(decision.tool_id),
                skipped_reason=plan.reason_for(decision.tool_id),
            )
        )

    inference_time = time.monotonic() - inference_started

    fusion_started = time.monotonic()
    findings, conflicts = fuse(
        study_uid=context.study_uid,
        observations=observations,
        runs=[r for r in runs if r.status is RunStatus.SUCCEEDED],
    )
    fusion_time = time.monotonic() - fusion_started

    metrics = _metrics(
        runs=runs,
        ingest_time=ingest_time,
        routing_time=routing_time,
        inference_time=inference_time,
        fusion_time=fusion_time,
        total=time.monotonic() - started,
        plan=plan,
        settings=settings,
        artifacts_bytes=artifacts.usage_bytes(),
    )

    bundle = EvidenceBundle(
        study=context,
        bundle_id=bundle_id,
        pipeline_version=PIPELINE_VERSION,
        created_at=utcnow(),
        runs=tuple(runs),
        observations=tuple(observations),
        conflicts=tuple(conflicts),
        findings=tuple(findings),
        metrics=metrics,
    )

    report_started = time.monotonic()
    # What ingest could not read belongs in the report, not only in a log.
    ingest_notes = [*study.dropped, *study.warnings]
    if ingest_notes:
        warnings.setdefault("ingest", []).extend(ingest_notes)
    report = build_report(bundle, narrative_config=narrative, tool_warnings=warnings)
    bundle = bundle.model_copy(
        update={
            "report": report,
            "metrics": metrics.model_copy(
                update={
                    "report_time_s": round(time.monotonic() - report_started, 3),
                    "total_wall_time_s": round(time.monotonic() - started, 3),
                }
            ),
        }
    )

    return AnalysisResult(
        bundle=bundle,
        plan=plan,
        study=context,
        warnings=warnings,
        dropped=list(study.dropped),
        images_digest=volume.images_digest(),
    )


def _metrics(
    *,
    runs: list[ToolRun],
    ingest_time: float,
    routing_time: float,
    inference_time: float,
    fusion_time: float,
    total: float,
    plan: RoutingPlan,
    settings: Settings,
    artifacts_bytes: int,
) -> PipelineMetrics:
    gpu_seconds = 0.0
    peak_vram = 0.0
    models_loaded: list[str] = []
    for run in runs:
        if run.provenance is None:
            continue
        gpu_seconds += run.provenance.resource.gpu_time_s or 0.0
        peak_vram = max(peak_vram, run.provenance.resource.peak_vram_mb or 0.0)
        if run.status is RunStatus.SUCCEEDED:
            models_loaded.append(f"{run.tool_id}@{run.tool_version}")

    return PipelineMetrics(
        total_wall_time_s=round(total, 3),
        ingest_time_s=round(ingest_time, 3),
        routing_time_s=round(routing_time, 3),
        inference_time_s=round(inference_time, 3),
        fusion_time_s=round(fusion_time, 3),
        gpu_seconds=round(gpu_seconds, 3),
        peak_vram_mb=round(peak_vram, 1),
        estimated_cost_usd=round(
            gpu_seconds / 3600.0 * settings.gpu_hour_usd + inference_time / 3600.0 * settings.cpu_hour_usd,
            6,
        ),
        models_loaded=tuple(models_loaded),
        tools_selected=tuple(d.tool_id for d in plan.selected),
        tools_skipped=tuple(d.tool_id for d in plan.skipped),
        evidence_artifacts_bytes=artifacts_bytes,
    )


def geometry_summary(geometry: VolumeGeometry) -> dict:
    return {
        "rows": geometry.rows,
        "cols": geometry.cols,
        "slices": geometry.slices,
        "spacing_mm": [
            geometry.slice_spacing_mm,
            geometry.row_spacing_mm,
            geometry.col_spacing_mm,
        ],
        "frame_of_reference_uid": geometry.frame_of_reference_uid,
        "platform_version": PLATFORM_VERSION,
    }
