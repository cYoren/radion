"""Export evidence as standard DICOM objects (SEG + TID 1500 SR).

Why this matters more than it looks: DICOM SEG is what makes the AI result
visible in *any* viewer, not just ours, and a TID 1500 measurement report is
what a PACS and downstream analytics can consume. JSON is our internal format;
these are the formats that outlive the project.

Codes for the DICOM machinery (observer type, laterality, algorithm family) are
taken from pydicom's copy of PS3.16 rather than typed from memory.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from highdicom.content import AlgorithmIdentificationSequence
from highdicom.seg import Segmentation, SegmentDescription
from highdicom.seg.enum import SegmentAlgorithmTypeValues, SegmentationTypeValues
from highdicom.sr import (
    AlgorithmIdentification,
    Comprehensive3DSR,
    DeviceObserverIdentifyingAttributes,
    FindingSite,
    Measurement,
    MeasurementReport,
    MeasurementsAndQualitativeEvaluations,
    ObservationContext,
    ObserverContext,
    SourceImageForMeasurementGroup,
    TrackingIdentifier,
)
from highdicom.sr import (
    CodedConcept as SrCode,
)
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.sr.codedict import codes as dcm_codes
from pydicom.uid import CTImageStorage, SegmentationStorage, generate_uid

from radion.config import PLATFORM_VERSION
from radion.domain.codes import CodedConcept, CodingSystem
from radion.domain.enums import Laterality, ObservationKind, Presence
from radion.domain.evidence import EvidenceBundle, Finding, Observation
from radion.storage.artifacts import ArtifactStore

logger = logging.getLogger(__name__)


class ExportError(RuntimeError):
    pass


def _cc(code) -> CodedConcept:
    """Convert a pydicom PS3.16 code into our verified concept type."""
    return CodedConcept(
        system=CodingSystem(code.scheme_designator),
        code=code.value,
        display=code.meaning,
        verified=True,
    )


# Verified at import from the pinned DICOM dictionary (pydicom 3.0.2 / PS3.16).
OBSERVER_TYPE_DEVICE = _cc(dcm_codes.DCM.Device)
AI_ALGORITHM_FAMILY = _cc(dcm_codes.DCM.ArtificialIntelligence)
IMAGING_PROCEDURE = _cc(dcm_codes.SCT.ImagingProcedure)
LATERALITY_CODES = {
    Laterality.LEFT: _cc(dcm_codes.SCT.Left),
    Laterality.RIGHT: _cc(dcm_codes.SCT.Right),
    Laterality.BILATERAL: _cc(dcm_codes.SCT.Bilateral),
}
UCUM_MEANINGS = {
    "mm": "millimetre",
    "cm": "centimetre",
    "mm2": "square millimetre",
    "cm2": "square centimetre",
    "mm3": "cubic millimetre",
    "cm3": "cubic centimetre",
    "mL": "millilitre",
    "%": "percent",
    "1": "dimensionless",
    "[hnsf'U]": "Hounsfield unit",
    "deg": "degree",
    "s": "second",
}


def _code_string(text: str, default: str = "RADION") -> str:
    """DICOM Code String: 1-16 chars, uppercase A-Z, 0-9, space and underscore."""
    import re

    cleaned = re.sub(r"[^A-Z0-9 _]", "_", text.upper()).strip("_ ")
    # Truncation can expose a trailing separator, which DICOM forbids.
    truncated = cleaned[:16].strip("_ ")
    return truncated or default


def _sr_code(concept: CodedConcept) -> SrCode:
    return SrCode(value=concept.code, scheme_designator=concept.system.value, meaning=concept.display)


def _ucum(unit: str) -> SrCode:
    return SrCode(value=unit, scheme_designator="UCUM", meaning=UCUM_MEANINGS.get(unit, unit))


@dataclass(frozen=True)
class ReleaseSignoff:
    """A named human's sign-off on one exact result version.

    ``bundle_id`` and ``evidence_digest`` identify the result that was read;
    ``version`` is the report version that was signed. Without one of these an
    SR is written as PRELIMINARY / UNVERIFIED, never FINAL.
    """

    reviewer: str
    bundle_id: str
    evidence_digest: str
    version: int
    organization: str = "Radion reading room"
    #: Findings the reviewer rejected: a signed SR must not release them.
    withheld_findings: frozenset[str] = frozenset()
    #: Findings the reviewer corrected. Their machine measurements are what
    #: the reviewer said were wrong, so a VERIFIED SR must not carry them
    #: either; the corrected values live in the signed report text, and the
    #: SR is marked PARTIAL because it no longer holds every confirmed finding.
    corrected_findings: frozenset[str] = frozenset()

    @property
    def left_out(self) -> frozenset[str]:
        """Every finding whose machine result a signed SR must not release."""
        return self.withheld_findings | self.corrected_findings


def deterministic_uid(*parts: object) -> str:
    """A DICOM UID that is a pure function of ``parts``.

    A retried job (the first attempt lost its lease after STOW-RS succeeded)
    must write the same SOP and series instance UIDs, so the archive
    deduplicates the second push instead of holding two copies of one result.
    """
    return generate_uid(entropy_srcs=[str(part) for part in parts])


@dataclass
class ExportResult:
    seg_paths: list[Path] = field(default_factory=list)
    sr_path: Path | None = None
    notes: list[str] = field(default_factory=list)

    #: True only when the SR was written FINAL/VERIFIED under a sign-off.
    final: bool = False

    @property
    def any(self) -> bool:
        return bool(self.seg_paths or self.sr_path)

    @property
    def sr_instance_uid(self) -> str | None:
        if self.sr_path is None:
            return None
        return self.sr_path.stem.removeprefix("sr_")


# ---------------------------------------------------------------------------
# SEG
# ---------------------------------------------------------------------------


def build_segmentation(
    *,
    source_images: list[Dataset],
    mask: np.ndarray,
    segment: dict,
    series_number: int,
    content_description: str,
    series_instance_uid: str | None = None,
    sop_instance_uid: str | None = None,
) -> Dataset:
    """Build a binary DICOM SEG for one segment.

    One SEG object per segment keeps the frame geometry unambiguous: the pixel
    array is exactly (rows, cols, frames) and matches the source images one to
    one, so no inferred spatial metadata can drift. The cost is one series per
    segment in the viewer, which is a fair trade for correctness.
    """
    if mask.ndim != 3:
        raise ExportError("segment mask must be 3-D (k, j, i)")
    frames, rows, cols = mask.shape
    if len(source_images) != frames:
        raise ExportError(
            f"got {len(source_images)} source images for {frames} frames; "
            "the SEG would be misaligned with the pixels it describes"
        )

    description = SegmentDescription(
        segment_number=1,
        segment_label=str(segment["label"])[:64],
        segmented_property_category=_sr_code(CodedConcept(**segment["category"])),
        segmented_property_type=_sr_code(CodedConcept(**segment["type"])),
        algorithm_type=SegmentAlgorithmTypeValues.AUTOMATIC,
        algorithm_identification=AlgorithmIdentificationSequence(
            name=str(segment.get("algorithm_name", "radion"))[:64],
            version=PLATFORM_VERSION,
            family=_sr_code(AI_ALGORITHM_FAMILY),
            source="radion",
        ),
        # DICOM requires tracking_id and tracking_uid together. We do not mint
        # longitudinal tracking UIDs yet (that needs a prior-study linkage
        # policy), so we emit neither rather than a fake pair.
        tracking_id=None,
        tracking_uid=None,
    )

    # highdicom expects (frames, rows, cols); our masks are already (k, j, i).
    pixel_array = mask.astype(np.uint8)
    segmentation = Segmentation(
        source_images=source_images,
        pixel_array=pixel_array,
        segmentation_type=SegmentationTypeValues.BINARY,
        segment_descriptions=[description],
        series_instance_uid=series_instance_uid or generate_uid(),
        series_number=series_number,
        sop_instance_uid=sop_instance_uid or generate_uid(),
        instance_number=1,
        manufacturer="radion",
        manufacturer_model_name="radion evidence engine",
        software_versions=PLATFORM_VERSION,
        device_serial_number="NONE",
        content_description=content_description[:64],
        content_label=_code_string(content_description, "RADION_SEG"),
        # Keeping every source frame makes the 1:1 frame mapping explicit.
        # Omitting empty frames would require hand-built plane positions, which
        # is exactly where geometry bugs hide.
        omit_empty_frames=False,
    )
    segmentation.CompletionFlag = "COMPLETE"
    segmentation.VerificationFlag = "UNVERIFIED"
    segmentation.SeriesDescription = content_description[:64]
    return segmentation


# ---------------------------------------------------------------------------
# SR (TID 1500)
# ---------------------------------------------------------------------------


def build_measurement_report(
    *,
    bundle: EvidenceBundle,
    evidence_images: list[Dataset],
    seg_datasets: Iterable[Dataset] = (),
    release: ReleaseSignoff | None = None,
    series_instance_uid: str | None = None,
    sop_instance_uid: str | None = None,
) -> Dataset:
    """Build a Comprehensive 3D SR containing a TID 1500 measurement report.

    The SR is FINAL and VERIFIED (with the reviewer as verifying observer) only
    when ``release`` signs off this exact bundle. Anything else is written
    PRELIMINARY / UNVERIFIED and says so in its series description, because an
    archive treats a FINAL SR as a released clinical result.

    Every SOP instance referenced from the content must also appear in
    ``evidence``; highdicom validates this and refuses to build an SR whose
    references cannot be resolved.
    """
    groups: list[MeasurementsAndQualitativeEvaluations] = []
    segs = list(seg_datasets)

    withheld = release.left_out if release is not None else frozenset()
    for finding in bundle.findings:
        if finding.presence is not Presence.PRESENT:
            continue
        if finding.id in withheld:
            continue
        measurements = [_sr_measurement(finding, m) for m in finding.measurements]
        if not measurements:
            continue

        observation = _primary_observation(bundle, finding)
        sites = []
        anatomy = finding.anatomy or (observation.anatomy if observation else None)
        if anatomy is not None:
            sites.append(
                FindingSite(
                    anatomic_location=_sr_code(anatomy),
                    laterality=_sr_optional_laterality(finding),
                )
            )

        algorithm = None
        if observation is not None:
            run = next((r for r in bundle.runs if r.id == observation.tool_run_id), None)
            if run is not None:
                algorithm = AlgorithmIdentification(
                    name=run.tool_id,
                    version=run.tool_version,
                    family=_sr_code(AI_ALGORITHM_FAMILY),
                    manufacturer="radion",
                )

        source_images = []
        if observation is not None and observation.geometry is not None:
            for instance in list(observation.geometry.instances)[:1]:
                source_images.append(
                    SourceImageForMeasurementGroup(
                        referenced_sop_class_uid=str(
                            getattr(evidence_images[0], "SOPClassUID", CTImageStorage)
                        ),
                        referenced_sop_instance_uid=instance.sop_instance_uid,
                        referenced_frame_numbers=None,
                    )
                )

        group = MeasurementsAndQualitativeEvaluations(
            tracking_identifier=TrackingIdentifier(identifier=finding.summary[:64]),
            finding_type=_sr_code(finding.concept),
            finding_sites=sites or None,
            algorithm_id=algorithm,
            measurements=measurements,
            source_images=source_images or None,
        )
        groups.append(group)

    if not groups:
        raise ExportError("no positive findings with measurements to report")

    report = MeasurementReport(
        observation_context=ObservationContext(
            observer_device_context=ObserverContext(
                observer_type=_sr_code(OBSERVER_TYPE_DEVICE),
                observer_identifying_attributes=DeviceObserverIdentifyingAttributes(
                    uid=_device_uid(),
                    name="radion automated analysis",
                    manufacturer_name="radion",
                    model_name="evidence engine",
                ),
            )
        ),
        procedure_reported=_sr_code(IMAGING_PROCEDURE),
        imaging_measurements=groups,
    )

    signed = release is not None and release.bundle_id == bundle.bundle_id
    # COMPLETE unless a finding the reviewer confirmed (with a correction) had
    # to be left out: then the SR alone does not hold the whole result.
    left_out_confirmed = bool(
        signed
        and any(
            f.id in release.corrected_findings
            for f in bundle.findings
            if f.presence is Presence.PRESENT
        )
    )
    sr = Comprehensive3DSR(
        evidence=[*evidence_images, *segs],
        content=report,
        series_instance_uid=series_instance_uid or generate_uid(),
        series_number=9001,
        sop_instance_uid=sop_instance_uid or generate_uid(),
        instance_number=1,
        manufacturer="radion",
        is_complete=not left_out_confirmed,
        is_final=signed,
        is_verified=signed,
        verifying_observer_name=_person_name(release.reviewer) if signed else None,
        verifying_organization=release.organization if signed else None,
        # The reviewer's and the patient's names must read back as written
        # ("João", "Łukasz"): without a declared character set only ASCII does.
        specific_character_set="ISO_IR 192",
    )
    sr.SeriesDescription = (
        "Radion AI evidence (TID 1500)"
        if signed
        else "PRELIMINARY unreviewed - Radion AI evidence"
    )
    return sr


def _person_name(name: str) -> str:
    """DICOM PN from a free-text reviewer name ("Ana Lima" -> "Lima^Ana")."""
    # "\\" separates values and "=" name representations: neither can be in a name.
    name = " ".join(name.replace("\\", " ").replace("=", " ").split())
    if "^" in name or " " not in name:
        return name[:64]
    first, _, last = name.rpartition(" ")
    return f"{last}^{first}"[:64]


def _device_uid() -> str:
    # Stable device identity for the analysis engine (not per-study).
    return "1.2.826.0.1.3680043.10.3397.9.1"


def _sr_optional_laterality(finding: Finding) -> SrCode | None:
    code = LATERALITY_CODES.get(finding.laterality)
    return _sr_code(code) if code else None


def _primary_observation(bundle: EvidenceBundle, finding: Finding) -> Observation | None:
    if finding.primary_observation_id is None:
        return None
    try:
        return bundle.observation(finding.primary_observation_id)
    except KeyError:
        return None


def _sr_measurement(finding: Finding, measurement) -> Measurement:
    quantity = measurement.quantity
    coordinates = None
    return Measurement(
        name=_sr_code(measurement.concept),
        value=float(quantity.value),
        unit=_ucum(quantity.unit),
        derivation=_sr_code(quantity.method_concept) if quantity.method_concept else None,
        referenced_coordinates=coordinates,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def export_evidence(
    bundle: EvidenceBundle,
    *,
    read_instance: Callable[[str, str], Dataset],
    instance_uids: list[str],
    artifacts: ArtifactStore,
    out_dir: Path,
    max_segments: int = 24,
    release: ReleaseSignoff | None = None,
) -> ExportResult:
    """Write SEG and SR for a bundle.

    UIDs are derived from the bundle (and, for the SR, from the sign-off), so a
    retry writes byte-for-byte the same identities and the archive does not
    collect duplicates. ``release`` decides whether the SR is FINAL.

    ``read_instance(series_uid, sop_uid)`` is supplied by the caller so this
    module never needs to know whether pixels come from DICOMweb or a folder.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = ExportResult()

    if bundle.study.classification.is_projection:
        # Radiographs carry a synthetic frame of reference; SEG/SR would cite a
        # patient-space frame that does not exist. Fail loudly, never fabricate.
        raise ExportError("DICOM SEG/SR export is not supported for planar radiographs yet")
    primary = bundle.study.primary_series()
    if primary is None:
        raise ExportError("bundle has no primary series")

    # Group segmentation observations by the mask artifact they cite, because
    # one label volume becomes one SEG object with several segments.
    signed = release is not None and release.bundle_id == bundle.bundle_id
    # A signed release leaves out what the reviewer rejected, SEG included: an
    # observation goes only if some finding that is still released cites it.
    withheld_obs: set[str] = set()
    if signed and release.left_out:
        kept_obs = {
            obs_id
            for finding in bundle.findings
            if finding.id not in release.left_out
            for obs_id in finding.observation_ids
        }
        withheld_obs = {
            obs_id
            for finding in bundle.findings
            if finding.id in release.left_out
            for obs_id in finding.observation_ids
            if obs_id not in kept_obs
        }
    # A SEG's series number is fixed by its place among all the bundle's
    # segmentations, not by what this export happens to leave out, so one
    # deterministic SOP instance UID never names two different objects.
    series_numbers: dict[str, int] = {}
    by_artifact: dict[str, list[Observation]] = {}
    for observation in bundle.observations:
        if observation.kind is not ObservationKind.SEGMENTATION:
            continue
        series_numbers[observation.id] = 9001 + len(series_numbers)
        if observation.id in withheld_obs:
            continue
        if observation.geometry is None or observation.geometry.mask is None:
            continue
        by_artifact.setdefault(observation.geometry.mask.artifact_id, []).append(observation)

    loaded_masks: dict[str, np.ndarray] = {}
    source_images: list[Dataset] | None = None
    seg_datasets: list[Dataset] = []
    written = 0

    for artifact_id, observations in by_artifact.items():
        if artifact_id not in loaded_masks:
            try:
                loaded_masks[artifact_id] = artifacts.load_array(artifact_id)
            except Exception as exc:  # noqa: BLE001
                result.notes.append(f"cannot load mask {artifact_id[:18]}: {exc}")
                continue
        label_volume = loaded_masks[artifact_id]

        if source_images is None:
            source_images = [read_instance(primary.series_uid, uid) for uid in instance_uids]

        for observation in observations:
            if written >= max_segments:
                result.notes.append(f"segment cap ({max_segments}) reached; remaining segments not exported")
                break
            mask_ref = observation.geometry.mask
            spec = observation.attributes.get("segment_label")
            if spec is None:
                result.notes.append(f"segment {mask_ref.segment_number} has no exportable label metadata")
                continue
            mask = label_volume == mask_ref.segment_number
            if not mask.any():
                continue
            series_number = series_numbers[observation.id]
            segmentation = build_segmentation(
                source_images=source_images,
                mask=mask,
                segment={
                    "label": spec["label"],
                    "category": spec["category"],
                    "type": spec["type"],
                    "algorithm_name": spec.get("algorithm_name", observation.tool_id),
                },
                series_number=series_number,
                content_description=f"Radion AI {spec['label']}",
                series_instance_uid=deterministic_uid(
                    "seg-series",
                    bundle.bundle_id,
                    bundle.evidence_digest,
                    artifact_id,
                    mask_ref.segment_number,
                    observation.id,
                ),
                sop_instance_uid=deterministic_uid(
                    "seg-sop",
                    bundle.bundle_id,
                    bundle.evidence_digest,
                    artifact_id,
                    mask_ref.segment_number,
                    observation.id,
                ),
            )
            path = out_dir / f"seg_{segmentation.SOPInstanceUID}.dcm"
            segmentation.save_as(path, enforce_file_format=True)
            result.seg_paths.append(path)
            seg_datasets.append(segmentation)
            written += 1

    # SR references the source images cited by its measurement groups and any SEGs we produced.
    try:
        if source_images is not None:
            evidence_images = source_images
        else:
            needed_uids: list[str] = []
            for obs in bundle.observations:
                if obs.geometry:
                    for inst in list(obs.geometry.instances)[:1]:
                        if inst.sop_instance_uid not in needed_uids:
                            needed_uids.append(inst.sop_instance_uid)
            if not needed_uids and instance_uids:
                needed_uids.append(instance_uids[0])
            evidence_images = [read_instance(primary.series_uid, uid) for uid in needed_uids]
        sr_state = (
            (
                "final",
                release.reviewer,
                release.evidence_digest,
                release.version,
                *sorted(release.withheld_findings),
                "corrected",
                *sorted(release.corrected_findings),
            )
            if signed
            else ("preliminary", bundle.evidence_digest)
        )
        sr = build_measurement_report(
            bundle=bundle,
            evidence_images=evidence_images,
            seg_datasets=seg_datasets,
            release=release if signed else None,
            series_instance_uid=deterministic_uid("sr-series", bundle.bundle_id, *sr_state),
            sop_instance_uid=deterministic_uid("sr-sop", bundle.bundle_id, *sr_state),
        )
        result.final = signed
        sr_path = out_dir / f"sr_{sr.SOPInstanceUID}.dcm"
        sr.save_as(sr_path, enforce_file_format=True)
        result.sr_path = sr_path
    except ExportError as exc:
        result.notes.append(f"SR not produced: {exc}")
    except Exception as exc:  # noqa: BLE001 - export must never break a successful analysis
        logger.warning("SR export failed", exc_info=True)
        result.notes.append(f"SR export failed: {type(exc).__name__}: {exc}")

    return result


__all__ = [
    "ExportResult",
    "ReleaseSignoff",
    "deterministic_uid",
    "ExportError",
    "build_segmentation",
    "build_measurement_report",
    "export_evidence",
    "SegmentationStorage",
    "dcmread",
]
