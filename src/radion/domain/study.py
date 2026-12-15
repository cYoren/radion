"""Study metadata as the reasoning layer sees it.

PHI policy (enforced by type, not by convention): this module has no fields for
patient name, patient ID, accession number, address or free-text clinical notes.
Direct identifiers stay in the PACS. The evidence store keeps a pseudonymous
``study_uid`` plus technical metadata that is required to choose and run tools.

If a deployment genuinely needs clinical context (e.g. smoking history for a
nodule risk model), it arrives through ``ClinicalContext`` which is *explicitly*
supplied by the caller and can be disabled per deployment.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field

from radion.domain.codes import CodedConcept
from radion.domain.enums import BodyRegion, Modality, StrEnum


class Plane(StrEnum):
    AXIAL = "axial"
    CORONAL = "coronal"
    SAGITTAL = "sagittal"
    OBLIQUE = "oblique"
    UNKNOWN = "unknown"


class SeriesRole(StrEnum):
    """Why a series exists, as far as we can tell from metadata."""

    PRIMARY_VOLUME = "primary_volume"
    PRIMARY_PROJECTION = "primary_projection"
    REFORMAT = "reformat"
    LOCALIZER = "localizer"
    MIP = "mip"
    MINIP = "minip"
    PERFUSION = "perfusion"
    DERIVED = "derived"
    SEGMENTATION = "segmentation"
    OTHER = "other"


class SeriesMeta(BaseModel):
    """Technical description of one series. No identifiers beyond UIDs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    series_uid: str
    series_number: int | None = None
    description: str | None = None
    modality: Modality
    body_part: str | None = None
    # DICOM ViewPosition ("PA", "AP", "LL", ...), when recorded by the source.
    view_position: str | None = None
    protocol_name: str | None = None

    rows: int | None = Field(default=None, ge=0)
    cols: int | None = Field(default=None, ge=0)
    num_instances: int = Field(default=0, ge=0)
    pixel_spacing_mm: tuple[float, float] | None = None
    slice_thickness_mm: float | None = Field(default=None, gt=0)
    spacing_between_slices_mm: float | None = Field(default=None, gt=0)
    frame_of_reference_uid: str | None = None
    # The affine inputs, stored so a persisted bundle is geometrically
    # self-describing: patient<->voxel mapping can be rebuilt without re-reading
    # DICOM. This is what makes stored evidence independently verifiable.
    image_orientation_patient: tuple[float, ...] | None = None
    image_position_patient: tuple[float, float, float] | None = None
    plane: Plane = Plane.UNKNOWN
    role: SeriesRole = SeriesRole.OTHER

    manufacturer: str | None = None
    manufacturer_model: str | None = None
    convolution_kernel: str | None = None
    kvp: float | None = None
    contrast_agent: str | None = None
    acquisition_datetime: datetime | None = None

    @property
    def is_projection(self) -> bool:
        """A planar radiograph (CR/DX): one image, no patient-space geometry."""
        return self.modality in (Modality.CR, Modality.DX) and self.num_instances >= 1

    @property
    def is_volumetric(self) -> bool:
        if self.modality not in (Modality.CT, Modality.MR, Modality.PT):
            return False
        if self.num_instances < 8:
            return False
        return self.slice_thickness_mm is not None or self.spacing_between_slices_mm is not None

    @property
    def effective_slice_spacing_mm(self) -> float | None:
        return self.spacing_between_slices_mm or self.slice_thickness_mm

    @property
    def is_thin_section(self) -> bool:
        spacing = self.effective_slice_spacing_mm
        return spacing is not None and spacing <= 2.0


class StudyMeta(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    study_uid: str
    study_date: date | None = None
    study_description: str | None = None
    referring_context: str | None = None
    series: tuple[SeriesMeta, ...] = ()

    @property
    def modalities(self) -> tuple[Modality, ...]:
        seen: list[Modality] = []
        for s in self.series:
            if s.modality not in seen:
                seen.append(s.modality)
        return tuple(seen)


class ClinicalContext(BaseModel):
    """Optional, explicitly supplied context. Never scraped from PHI fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clinical_task: str | None = None
    age_years: int | None = Field(default=None, ge=0, le=130)
    sex: str | None = None
    smoking_history: str | None = None
    indication_text: str | None = None


class StudyClassification(BaseModel):
    """What the router concluded about a study, with the evidence for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    modality: Modality
    body_region: BodyRegion
    region_confidence: float = Field(ge=0, le=1)
    is_contrast_enhanced: bool | None = None
    is_volumetric: bool = False
    is_projection: bool = False
    primary_series_uid: str | None = None
    reasons: tuple[str, ...] = ()
    matched_region_concepts: tuple[CodedConcept, ...] = ()


class StudyContext(BaseModel):
    """Everything a tool or the router is allowed to know before inference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    meta: StudyMeta
    classification: StudyClassification
    clinical: ClinicalContext | None = None

    @property
    def study_uid(self) -> str:
        return self.meta.study_uid

    def series_by_uid(self, uid: str) -> SeriesMeta | None:
        for s in self.meta.series:
            if s.series_uid == uid:
                return s
        return None

    def primary_series(self) -> SeriesMeta | None:
        uid = self.classification.primary_series_uid
        return self.series_by_uid(uid) if uid else None
