"""Application service layer.

Both the HTTP API and the background worker call these functions, so a study
analysed from the CLI is byte-identical to one analysed from the queue. Anything
that touches storage, PACS export or job state lives here rather than in a route
handler.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from radion.config import Settings, get_settings
from radion.dicom.client import DicomwebClient
from radion.dicom.ingest import DicomwebSource, DirectorySource, StudySource
from radion.export.dicom_objects import ExportResult, export_evidence
from radion.pipeline.orchestrator import AnalysisResult, analyse
from radion.reasoning.narrative import NarrativeConfig
from radion.storage.artifacts import ArtifactStore
from radion.storage.db import JobQueue, Store

logger = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    pass


def narrative_from_settings(settings: Settings) -> NarrativeConfig:
    return NarrativeConfig(
        enabled=settings.llm_enabled,
        provider=settings.llm_provider,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_credentials,
        allow_external_transmission=settings.llm_allow_external_transmission,
        timeout_s=settings.llm_timeout_s,
    )


def open_source(kind: str, value: str, settings: Settings) -> StudySource:
    """Resolve a source spec into a reader. Directory access is sandboxed."""
    if kind == "directory":
        root = Path(value).resolve()
        allowed = settings.ingest_dir.resolve()
        if not root.is_relative_to(allowed):
            raise ServiceError(
                f"directory {root} is outside the configured ingest directory {allowed}; "
                "set RADION_INGEST_DIR to widen access deliberately"
            )
        return DirectorySource(root)
    if kind == "dicomweb":
        client = DicomwebClient(settings.dicomweb_url, headers=_dicom_headers(settings))
        return DicomwebSource(client, value)
    if kind == "study":
        # Resolve by study uid: the stow directory an upload lands in, then the
        # ingest directory, and only then the archive. A standalone install has
        # no archive, so anything that queued "dicomweb" for a study this host
        # already owns stranded the job.
        return _resolve_study_source(value, settings)
    raise ServiceError(f"unknown source kind {kind!r}")


def _dicom_headers(settings: Settings) -> dict[str, str]:
    """Bearer token or HTTP Basic, whichever the archive is configured for."""
    import base64

    if settings.dicomweb_token:
        return {"Authorization": f"Bearer {settings.dicomweb_token}"}
    if settings.dicomweb_username:
        raw = f"{settings.dicomweb_username}:{settings.dicomweb_password}".encode()
        return {"Authorization": "Basic " + base64.b64encode(raw).decode()}
    return {}


@dataclass
class PersistedAnalysis:
    result: AnalysisResult
    export: ExportResult | None
    exported_series: list[str]


def analyse_and_persist(
    source: StudySource,
    *,
    settings: Settings | None = None,
    store: Store | None = None,
    artifacts: ArtifactStore | None = None,
    clinical_task: str | None = None,
    export: bool = True,
    stow: bool = False,
) -> PersistedAnalysis:
    settings = settings or get_settings()
    artifacts = artifacts or ArtifactStore(settings.artifacts_dir)
    store = store or Store(settings.database_url)

    result = analyse(
        source,
        settings,
        artifacts=artifacts,
        clinical_task=clinical_task,
        narrative=narrative_from_settings(settings),
    )
    bundle = result.bundle

    store.upsert_study(_study_row(result))
    store.save_run(
        bundle_id=bundle.bundle_id,
        study_uid=bundle.study.study_uid,
        pipeline_version=bundle.pipeline_version,
        evidence=bundle.model_dump(mode="json"),
        report=bundle.report.model_dump(mode="json") if bundle.report else None,
        metrics=bundle.metrics.model_dump(mode="json"),
        tool_ids=[d.tool_id for d in result.plan.selected],
        content_key=bundle.bundle_id,
    )
    store.touch_study_analyzed(bundle.study.study_uid)
    store.audit(
        action="analyse",
        study_uid=bundle.study.study_uid,
        detail={
            "bundle_id": bundle.bundle_id,
            "tools": [d.tool_id for d in result.plan.selected],
            "findings": len(bundle.findings),
        },
    )

    export_result: ExportResult | None = None
    exported_series: list[str] = []

    if stow:
        # The archive must hold the pixels before it holds overlays: a SEG whose
        # source series is absent is unviewable and unverifiable.
        _stow_source(source, bundle.study.study_uid, settings, store)

    if export:
        out_dir = settings.work_dir / "exports" / bundle.bundle_id
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        primary = bundle.study.primary_series()
        volume = None
        if primary is not None:
            volume = _primary_instance_uids(source, primary.series_uid)
        if bundle.study.classification.is_projection:
            store.audit(action="export_skipped", study_uid=bundle.study.study_uid, detail={"reason": "planar radiograph: DICOM SEG/SR export not supported yet"})
        elif volume:
            try:
                export_result = export_evidence(
                    bundle,
                    read_instance=source.read_instance,
                    instance_uids=volume,
                    artifacts=artifacts,
                    out_dir=out_dir,
                )
            except Exception as exc:  # noqa: BLE001 - export must not lose the analysis
                logger.warning("DICOM export failed for %s: %s", bundle.bundle_id, exc)
                store.audit(action="export_failed", study_uid=bundle.study.study_uid, detail={"error": str(exc)}, success=False)
        (out_dir / "evidence.json").write_text(_json(bundle.model_dump(mode="json")), encoding="utf-8")
        store.audit(action="export", study_uid=bundle.study.study_uid, detail={"dir": str(out_dir)})

        if stow and export_result is not None and export_result.seg_paths:
            exported_series = _stow(export_result, bundle.study.study_uid, settings, store)

    return PersistedAnalysis(result=result, export=export_result, exported_series=exported_series)


def _primary_instance_uids(source: StudySource, series_uid: str) -> list[str]:
    from radion.dicom.ingest import DicomwebSource, DirectorySource

    if isinstance(source, DirectorySource):
        return list(source._index[series_uid].keys())
    if isinstance(source, DicomwebSource):
        return source._instances(series_uid)
    return []


def _stow_source(source: StudySource, study_uid: str, settings: Settings, store: Store, batch_size: int = 40) -> None:
    """Push source instances to the archive (idempotent: Orthanc deduplicates)."""
    from radion.dicom.ingest import DicomwebSource, DirectorySource

    if isinstance(source, DirectorySource):
        series_uids = list(source._index)
    elif isinstance(source, DicomwebSource):
        series_uids = [qido.series_uid for qido in source._series]
    else:
        return

    client = DicomwebClient(settings.dicomweb_url, headers=_dicom_headers(settings))
    stored = 0
    try:
        for series_uid in series_uids:
            uids = _primary_instance_uids(source, series_uid)
            batch = []
            for sop_uid in uids:
                dataset = source.read_instance(series_uid, sop_uid)
                if str(getattr(dataset, "Modality", "")) in ("SEG", "SR"):
                    continue
                batch.append(dataset)
                if len(batch) >= batch_size:
                    client.store(study_uid, batch)
                    stored += len(batch)
                    batch = []
            if batch:
                client.store(study_uid, batch)
                stored += len(batch)
    except Exception as exc:  # noqa: BLE001 - never lose an analysis over an upload
        logger.warning("source upload failed: %s", exc)
        store.audit(
            action="stow_source_failed",
            study_uid=study_uid,
            detail={"error": f"{type(exc).__name__}: {exc}"},
            success=False,
        )
        return
    finally:
        client.close()
    if stored:
        store.audit(action="stow_source", study_uid=study_uid, detail={"instances": stored})


def _stow(export_result: ExportResult, study_uid: str, settings: Settings, store: Store) -> list[str]:
    """Send SEG/SR back to the archive so the viewer and PACS can see them."""
    from pydicom import dcmread

    datasets = [dcmread(path) for path in [*export_result.seg_paths, *([export_result.sr_path] if export_result.sr_path else [])]]
    if not datasets:
        return []
    client = DicomwebClient(settings.dicomweb_url, headers=_dicom_headers(settings))
    try:
        client.store(study_uid, datasets)
    except Exception as exc:  # noqa: BLE001 - an unreachable archive must not lose the analysis
        logger.warning("STOW-RS failed: %s", exc)
        store.audit(
            action="stow_failed",
            study_uid=study_uid,
            detail={"error": f"{type(exc).__name__}: {exc}"},
            success=False,
        )
        return []
    finally:
        client.close()
    series = [str(ds.SeriesInstanceUID) for ds in datasets]
    store.audit(action="stow", study_uid=study_uid, detail={"series": series, "count": len(datasets)})
    return series


def _study_row(result: AnalysisResult) -> dict:
    import json

    classification = result.study.classification
    meta = result.study.meta
    primary = result.study.primary_series()
    return {
        "study_uid": meta.study_uid,
        "study_date": meta.study_date,
        "description": meta.study_description,
        "modality": classification.modality.value,
        "body_region": classification.body_region.value,
        "primary_series_uid": primary.series_uid if primary else None,
        "classification": json.dumps(classification.model_dump(mode="json")),
        "series": json.dumps([s.model_dump(mode="json") for s in meta.series]),
    }


def _json(payload: dict) -> str:
    import json

    return json.dumps(payload, indent=2, default=str)


# ---------------------------------------------------------------------------
# Job handling
# ---------------------------------------------------------------------------


def analysis_idempotency_key(study_uid: str, clinical_task: str | None = None) -> str:
    """The key that makes one study's analysis a single queued job.

    One definition, used by the enqueue path and by the worklist's bulk verbs:
    two ways of spelling the key would let a batch queue a second analysis of a
    study that already has one pending.
    """
    return f"analyse:{study_uid}:{clinical_task or 'default'}"


def analysis_job(study_uid: str, *, clinical_task: str | None = None) -> dict:
    """The job a study's analysis is queued as: one shape, one key, everywhere."""
    return {
        "kind": "analyse",
        "study_uid": study_uid,
        "payload": {
            "source_kind": "study",
            "source_value": study_uid,
            "clinical_task": clinical_task,
        },
        "idempotency_key": analysis_idempotency_key(study_uid, clinical_task),
    }


def enqueue_analysis(
    *,
    store: Store,
    study_uid: str,
    kind: str = "study",
    value: str | None = None,
    clinical_task: str | None = None,
) -> str | None:
    job = analysis_job(study_uid, clinical_task=clinical_task)
    job["payload"]["source_kind"] = kind
    job["payload"]["source_value"] = value or study_uid
    return JobQueue(store).enqueue(**job)


def process_job(job: dict, *, settings: Settings | None = None, store: Store | None = None) -> str:
    settings = settings or get_settings()
    store = store or Store(settings.database_url)
    payload = job.get("payload") or {}
    source = open_source(
        payload.get("source_kind", "dicomweb"),
        payload.get("source_value") or job["study_uid"],
        settings,
    )
    persisted = analyse_and_persist(
        source,
        settings=settings,
        store=store,
        clinical_task=payload.get("clinical_task"),
        export=settings.export_dicom,
        stow=bool(settings.dicomweb_url),
    )
    return persisted.result.bundle.bundle_id


def _contained_study_dir(base: Path, study_uid: str) -> Path | None:
    """The directory ``base/study_uid``, or ``None``.

    A study uid arrives from a URL path, so it must not be able to walk out of
    ``base`` and point the analyser at some other directory on the host.
    """
    root = base.resolve()
    candidate = (root / study_uid).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        return None
    return candidate if candidate.is_dir() else None


def _resolve_study_source(study_uid: str, settings: Settings) -> StudySource:
    stowed = _contained_study_dir(settings.work_dir / "local_studies", study_uid)
    if stowed is not None:
        return DirectorySource(stowed)
    if settings.ingest_dir.is_dir():
        candidate = _contained_study_dir(settings.ingest_dir, study_uid)
        if candidate is not None:
            return DirectorySource(candidate)
        if any(settings.ingest_dir.glob("*.dcm")):
            src = DirectorySource(settings.ingest_dir)
            if src.study_uid == study_uid:
                return src
    return open_source("dicomweb", study_uid, settings)


def refuse_off_phase(measurements: list[tuple[str, dict]]) -> None:
    """A SR/SEG cites the series' instances, which are the first time point's only."""
    late = [mid for mid, m in measurements if (m.get("phase") or 0) > 0]
    if late:
        raise ServiceError(
            f"{', '.join(late)} was measured at a later time point of a 4D series. DICOM SR/SEG "
            "export cites the first time point's instances, so it would point at the wrong "
            "images. Re-measure at the first time point, or keep the result in the reading room."
        )


SIZE_KINDS = ("distance", "bidimensional", "mask", "area")


def refuse_sizes_without_spacing(measurements: list[tuple[str, dict]], geometry) -> None:
    """No pixel spacing, no millimetres: a size measured in pixels must not leave as mm."""
    if getattr(geometry, "spacing_known", True):
        return
    length_units = {"mm", "mm2", "mm3", "cm", "cm2", "cm3", "mL"}
    sized = [
        mid
        for mid, m in measurements
        if str(m.get("kind") or "") in SIZE_KINDS
        or (m.get("kind") == "calculation" and str(m.get("unit") or "") in length_units)
    ]
    if sized:
        raise ServiceError(
            f"{', '.join(sized)} measured a size on a series without pixel spacing. Its value is "
            "in pixels, and DICOM SR would record it as millimetres. Keep it in the reading room, "
            "or export only angles, ratios and density readings."
        )


def _session_annotation_bundle(
    *,
    study_context,
    loaded_volume,
    measurements: list[tuple[str, dict]],
    mask_ids: list[str],
    artifacts: ArtifactStore,
):
    from radion.config import PLATFORM_VERSION
    from radion.domain.codes import C, CodedConcept, CodingSystem
    from radion.domain.enums import (
        Derivation,
        EvidenceGrade,
        FindingStatus,
        ObservationKind,
        Presence,
        RunStatus,
    )
    from radion.domain.evidence import (
        EvidenceBundle,
        Finding,
        Measurement,
        Observation,
        Quantity,
        ToolRun,
        content_id,
        make_observation,
        utcnow,
    )
    from radion.domain.geometry import GeometryRef, InstanceRef, MaskRef, PatientPoint

    study_uid = study_context.study_uid
    series_uid = loaded_volume.series.series_uid
    geom = loaded_volume.geometry
    inst_uids = list(loaded_volume.instances)

    def _inst_for_slice(sl_idx: int | None) -> tuple[InstanceRef, ...]:
        if not inst_uids:
            return ()
        idx = 0 if sl_idx is None else max(0, min(len(inst_uids) - 1, int(sl_idx)))
        return (InstanceRef(sop_instance_uid=inst_uids[idx], series_uid=series_uid),)

    angle_concept = CodedConcept(
        system=CodingSystem.LOCAL, code="radion.angle", display="Plane angle", verified=True
    )
    ratio_concept = CodedConcept(
        system=CodingSystem.LOCAL, code="radion.ratio", display="Dimensionless ratio", verified=True
    )

    run_id = content_id("run", study_uid, "radion.session_annotations", [m[0] for m in measurements], mask_ids)
    observations: list[Observation] = []
    findings: list[Finding] = []
    exported_masks: set[str] = set()

    all_mask_ids: list[str] = []
    for mid in mask_ids:
        art_id = mid if mid.startswith("sha256:") else f"sha256:{mid}"
        if art_id not in all_mask_ids:
            all_mask_ids.append(art_id)
    for _, m in measurements:
        if m.get("kind") == "mask" and m.get("artifact_id"):
            art_id = str(m["artifact_id"])
            art_id = art_id if art_id.startswith("sha256:") else f"sha256:{art_id}"
            if art_id not in all_mask_ids:
                all_mask_ids.append(art_id)

    mask_obs_by_artifact: dict[str, Observation] = {}
    for idx, art_id in enumerate(all_mask_ids, start=1):
        arr = artifacts.load_array(art_id)
        seg_num = 1
        matched_seg = next(
            (
                int(m["segment_number"])
                for _, m in measurements
                if m.get("artifact_id") in (art_id, art_id.removeprefix("sha256:"))
                and m.get("segment_number") is not None
            ),
            None,
        )
        if matched_seg is not None and matched_seg >= 1:
            seg_num = matched_seg
        binary = arr == seg_num
        voxels = int(binary.sum())
        if voxels <= 0:
            continue
        k_indices = [int(k) for k in binary.reshape(binary.shape[0], -1).any(axis=1).nonzero()[0]]
        mid_k = k_indices[len(k_indices) // 2] if k_indices else 0
        label = f"Session mask {idx}"
        seg_obs = make_observation(
            study_uid=study_uid,
            tool_run_id=run_id,
            tool_id="radion.session_annotations",
            kind=ObservationKind.SEGMENTATION,
            derivation=Derivation.MEASURED,
            concept=C.finding,
            geometry=GeometryRef(
                frame_of_reference_uid=geom.frame_of_reference_uid,
                instances=_inst_for_slice(mid_k),
                mask=MaskRef(
                    artifact_id=art_id,
                    segment_number=seg_num,
                    label=label,
                    num_voxels=voxels,
                    voxel_volume_mm3=geom.voxel_volume_mm3,
                ),
            ),
            attributes={
                "segment_label": {
                    "label": label,
                    "category": C.seg_cat_morphologically_abnormal.model_dump(mode="json"),
                    "type": C.pulmonary_nodule.model_dump(mode="json"),
                    "algorithm_name": "radion.harness",
                }
            },
            local_key=f"mask:{art_id}:{seg_num}",
        )
        observations.append(seg_obs)
        mask_obs_by_artifact[art_id] = seg_obs
        exported_masks.add(art_id)

    for meas_id, m in measurements:
        kind = str(m.get("kind") or "")
        sr_meas: list[Measurement] = []
        slice_idx: int | None = m.get("slice_index") if isinstance(m.get("slice_index"), int) else None
        pt_obj: PatientPoint | None = None
        summary = f"Session {kind or 'measurement'} ({meas_id})"

        if kind == "distance" and m.get("mm") is not None:
            sr_meas.append(Measurement(concept=C.length, quantity=Quantity(value=float(m["mm"]), unit="mm")))
            if isinstance(m.get("p1_voxel"), list) and len(m["p1_voxel"]) == 3:
                slice_idx = int(round(float(m["p1_voxel"][2])))
            if isinstance(m.get("p1_mm"), list) and len(m["p1_mm"]) == 3:
                pt_obj = PatientPoint(x=float(m["p1_mm"][0]), y=float(m["p1_mm"][1]), z=float(m["p1_mm"][2]))
            summary = f"Hand caliper {float(m['mm']):.1f} mm ({meas_id})"
        elif kind == "bidimensional" and m.get("long_mm") is not None and m.get("short_mm") is not None:
            sr_meas.append(
                Measurement(concept=C.length, quantity=Quantity(value=float(m["long_mm"]), unit="mm"), region="long_axis")
            )
            sr_meas.append(
                Measurement(concept=C.diameter, quantity=Quantity(value=float(m["short_mm"]), unit="mm"), region="short_axis")
            )
            ends = m.get("long_endpoints_mm")
            if isinstance(ends, list) and len(ends) == 2 and len(ends[0]) == 3:
                pt_obj = PatientPoint(
                    x=(float(ends[0][0]) + float(ends[1][0])) / 2.0,
                    y=(float(ends[0][1]) + float(ends[1][1])) / 2.0,
                    z=(float(ends[0][2]) + float(ends[1][2])) / 2.0,
                )
            summary = f"Hand bidimensional {float(m['long_mm']):.1f} x {float(m['short_mm']):.1f} mm ({meas_id})"
        elif kind == "mask" and m.get("volume_mm3") is not None:
            sr_meas.append(
                Measurement(
                    concept=C.volume,
                    quantity=Quantity(
                        value=float(m["volume_mm3"]),
                        unit="mm3",
                        method="voxel_count",
                        method_concept=C.voxel_volume_method,
                    ),
                )
            )
            if m.get("equivalent_diameter_mm") is not None:
                sr_meas.append(
                    Measurement(
                        concept=C.diameter,
                        quantity=Quantity(
                            value=float(m["equivalent_diameter_mm"]),
                            unit="mm",
                            method="equivalent_sphere_diameter",
                        ),
                    )
                )
            if isinstance(m.get("centroid_voxel"), list) and len(m["centroid_voxel"]) == 3:
                slice_idx = int(round(float(m["centroid_voxel"][0])))
            if isinstance(m.get("centroid_mm"), list) and len(m["centroid_mm"]) == 3:
                pt_obj = PatientPoint(
                    x=float(m["centroid_mm"][0]),
                    y=float(m["centroid_mm"][1]),
                    z=float(m["centroid_mm"][2]),
                )
            summary = f"Segmented region {float(m.get('equivalent_diameter_mm') or 0.0):.1f} mm ({meas_id})"
        elif kind == "roi" and m.get("mean") is not None:
            unit = "[hnsf'U]" if m.get("unit") == "HU" else "1"
            sr_meas.append(Measurement(concept=C.mean_attenuation, quantity=Quantity(value=float(m["mean"]), unit=unit)))
            if m.get("std") is not None:
                sr_meas.append(Measurement(concept=C.sd_attenuation, quantity=Quantity(value=float(m["std"]), unit=unit)))
            if isinstance(m.get("centroid_mm"), list) and len(m["centroid_mm"]) == 3:
                pt_obj = PatientPoint(
                    x=float(m["centroid_mm"][0]),
                    y=float(m["centroid_mm"][1]),
                    z=float(m["centroid_mm"][2]),
                )
                vx = geom.patient_to_voxel(pt_obj)
                slice_idx = int(round(vx[2]))
            summary = f"ROI mean {float(m['mean']):.1f} {m.get('unit', 'HU')} ({meas_id})"
        elif kind == "area" and m.get("area_mm2") is not None:
            sr_meas.append(Measurement(concept=C.area, quantity=Quantity(value=float(m["area_mm2"]), unit="mm2")))
            summary = f"Planar area {float(m['area_mm2']):.1f} mm2 ({meas_id})"
        elif kind in ("angle", "cobb") and m.get("degrees") is not None:
            sr_meas.append(Measurement(concept=angle_concept, quantity=Quantity(value=float(m["degrees"]), unit="deg")))
            if isinstance(m.get("vertex_mm"), list) and len(m["vertex_mm"]) == 3:
                pt_obj = PatientPoint(
                    x=float(m["vertex_mm"][0]),
                    y=float(m["vertex_mm"][1]),
                    z=float(m["vertex_mm"][2]),
                )
                slice_idx = int(round(geom.patient_to_voxel(pt_obj)[2]))
            summary = f"Hand {kind} {float(m['degrees']):.1f} deg ({meas_id})"
        elif kind == "ratio" and m.get("value") is not None:
            sr_meas.append(Measurement(concept=ratio_concept, quantity=Quantity(value=float(m["value"]), unit="1")))
            summary = f"Measured ratio {float(m['value']):.3f} ({meas_id})"
        elif m.get("value") is not None:
            sr_meas.append(
                Measurement(
                    concept=C.finding,
                    quantity=Quantity(value=float(m["value"]), unit=str(m.get("unit") or "1")),
                )
            )
            if isinstance(m.get("point_mm"), list) and len(m["point_mm"]) == 3:
                # a probe: cite the slice that was read, not the first instance
                pt_obj = PatientPoint(x=float(m["point_mm"][0]), y=float(m["point_mm"][1]), z=float(m["point_mm"][2]))
                slice_idx = int(round(geom.patient_to_voxel(pt_obj)[2]))

        if not sr_meas:
            continue

        linked_seg_obs = None
        if m.get("artifact_id"):
            art_key = str(m["artifact_id"])
            art_key = art_key if art_key.startswith("sha256:") else f"sha256:{art_key}"
            linked_seg_obs = mask_obs_by_artifact.get(art_key)

        obs = make_observation(
            study_uid=study_uid,
            tool_run_id=run_id,
            tool_id="radion.session_annotations",
            kind=ObservationKind.MEASUREMENT,
            derivation=Derivation.MEASURED,
            concept=C.finding,
            geometry=GeometryRef(
                frame_of_reference_uid=geom.frame_of_reference_uid,
                point=pt_obj,
                instances=_inst_for_slice(slice_idx),
            ),
            measurements=tuple(sr_meas),
            local_key=meas_id,
        )
        observations.append(obs)
        obs_ids = (linked_seg_obs.id, obs.id) if linked_seg_obs is not None else (obs.id,)
        finding_concept = CodedConcept(
            system=CodingSystem.LOCAL,
            code="session.meas",
            display=summary[:64],
            verified=True,
        )
        findings.append(
            Finding(
                id=content_id("fnd", study_uid, meas_id),
                study_uid=study_uid,
                concept=finding_concept,
                presence=Presence.PRESENT,
                status=FindingStatus.SINGLE_SOURCE,
                observation_ids=obs_ids,
                primary_observation_id=obs.id,
                measurements=tuple(sr_meas),
                grade=EvidenceGrade.B,
                summary=summary,
            )
        )

    # If only mask_ids were supplied without explicit measurements, emit a volume finding per mask so TID 1500 SR succeeds too.
    if not findings and mask_obs_by_artifact:
        for art_id, seg_obs in mask_obs_by_artifact.items():
            mask_ref = seg_obs.geometry.mask  # type: ignore[union-attr]
            vol_mm3 = float(mask_ref.num_voxels) * float(mask_ref.voxel_volume_mm3 or geom.voxel_volume_mm3)
            vol_meas = (
                Measurement(
                    concept=C.volume,
                    quantity=Quantity(
                        value=vol_mm3,
                        unit="mm3",
                        method="voxel_count",
                        method_concept=C.voxel_volume_method,
                    ),
                ),
            )
            findings.append(
                Finding(
                    id=content_id("fnd", study_uid, art_id),
                    study_uid=study_uid,
                    concept=C.finding,
                    presence=Presence.PRESENT,
                    status=FindingStatus.SINGLE_SOURCE,
                    observation_ids=(seg_obs.id,),
                    primary_observation_id=seg_obs.id,
                    measurements=vol_meas,
                    grade=EvidenceGrade.B,
                    summary=f"{mask_ref.label} ({vol_mm3:.0f} mm3)",
                )
            )

    tool_run = ToolRun(
        id=run_id,
        study_uid=study_uid,
        tool_id="radion.session_annotations",
        tool_version=PLATFORM_VERSION,
        status=RunStatus.SUCCEEDED,
        observation_ids=tuple(o.id for o in observations),
    )
    return EvidenceBundle(
        study=study_context,
        bundle_id=content_id("bnd", study_uid, run_id),
        pipeline_version=PLATFORM_VERSION,
        created_at=utcnow(),
        runs=(tool_run,),
        observations=tuple(observations),
        findings=tuple(findings),
    )


def annotations_for(
    study_uid: str,
    settings: Settings,
    *,
    measurement_ids: list[str] | None = None,
    mask_ids: list[str] | None = None,
    measurements: list[tuple[str, dict]] | None = None,
    stow: bool = False,
    output_dir: Path | None = None,
) -> dict:
    """Write an agent's or reviewer's measurements and masks back as DICOM SR and SEG.

    When session ``measurements`` or ``mask_ids`` are supplied, exports those
    exact session annotations (building a focused bundle over the study's
    validated DICOM geometry even if no prior automated pipeline run exists).
    Otherwise exports the study's latest automated analysis bundle.

    It refuses for a study that did not come from DICOM: a NIfTI volume has no
    SOP instances to reference, and inventing them would produce an object that
    no PACS can display.
    """
    from radion.dicom.ingest import load_study
    from radion.domain.evidence import EvidenceBundle
    from radion.export.dicom_objects import export_evidence
    from radion.pipeline.orchestrator import build_study_context
    from radion.storage.db import Store

    store = Store(settings.database_url)
    study_row = store.get_study(study_uid)
    if study_row is not None and study_row.get("from_dicom") is False:
        raise ServiceError(
            f"study {study_uid} did not come from DICOM (for example an imported NIfTI), "
            "so export_annotations refuses to invent archive SOP references"
        )

    req_meas = list(measurements or ())
    req_mask_ids = list(mask_ids or ())
    use_session_annotations = bool(req_meas or req_mask_ids or measurement_ids)

    artifacts = ArtifactStore(settings.artifacts_dir)
    source = _resolve_study_source(study_uid, settings)

    if use_session_annotations:
        if measurement_ids and not req_meas:
            raise ServiceError(
                "session measurement payloads are required to export specific measurement_ids"
            )
        loaded_study = load_study(source)
        study_context = build_study_context(loaded_study)
        if study_context.classification.is_projection:
            raise ServiceError(
                "a radiograph carries a synthetic frame of reference, so a SEG would cite a "
                "patient-space frame that does not exist. Annotations are not exported for "
                "projections."
            )
        primary = study_context.primary_series()
        if primary is None or primary.series_uid not in loaded_study.volumes:
            raise ServiceError("the study has no volumetric primary series to reference")
        loaded_vol = loaded_study.volumes[primary.series_uid]
        refuse_off_phase(req_meas)
        refuse_sizes_without_spacing(req_meas, loaded_vol.geometry)
        bundle = _session_annotation_bundle(
            study_context=study_context,
            loaded_volume=loaded_vol,
            measurements=req_meas,
            mask_ids=req_mask_ids,
            artifacts=artifacts,
        )
        volume = list(loaded_vol.instances)
    else:
        run = store.latest_run(study_uid)
        if not run or not run.get("evidence"):
            raise ServiceError(
                f"study {study_uid} has no analysis, so there is nothing to attach annotations to"
            )
        bundle = EvidenceBundle.model_validate(run["evidence"])
        if bundle.study.classification.is_projection:
            raise ServiceError(
                "a radiograph carries a synthetic frame of reference, so a SEG would cite a "
                "patient-space frame that does not exist. Annotations are not exported for "
                "projections."
            )
        if bundle.study.study_uid != study_uid:
            raise ServiceError(
                f"the stored bundle belongs to {bundle.study.study_uid}, not {study_uid}"
            )
        primary = bundle.study.primary_series()
        if primary is None:
            raise ServiceError("the bundle has no primary series to reference")
        loaded_study = load_study(source)
        if primary.series_uid in loaded_study.volumes:
            volume = list(loaded_study.volumes[primary.series_uid].instances)
        else:
            volume = _primary_instance_uids(source, primary.series_uid)

    out_dir = output_dir if output_dir is not None else settings.work_dir / "annotations" / study_uid
    if output_dir is None and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = export_evidence(
        bundle,
        read_instance=source.read_instance,
        instance_uids=volume,
        artifacts=artifacts,
        out_dir=out_dir,
    )
    if use_session_annotations and not result.any:
        detail = "; ".join(result.notes) if result.notes else "no exportable SR or SEG objects produced"
        raise ServiceError(f"failed to export session annotations: {detail}")
    stored_series: list[str] = []
    if stow:
        stored_series = _stow(result, study_uid, settings, store)
    store.audit(
        action="export_annotations",
        study_uid=study_uid,
        detail={
            "measurement_ids": measurement_ids or [],
            "mask_ids": mask_ids or [],
            "seg": len(result.seg_paths),
            "sr": result.sr_instance_uid,
            "stored": bool(stored_series),
        },
    )
    return {
        "study_uid": study_uid,
        "sr_instance_uid": result.sr_instance_uid,
        "seg_instance_uids": [path.stem.removeprefix("seg_") for path in result.seg_paths],
        "stored": bool(stored_series),
        "stored_series": stored_series,
        "directory": str(out_dir),
        "note": (
            "Pushed DICOM SEG/SR to the archive for OHIF."
            if stored_series
            else "Written to the export directory. Nothing was pushed to a PACS: that is a "
            "separate, deliberate act against a named archive."
        ),
    }
