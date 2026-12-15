"""Study context tools: what was scanned, how, and whether it is usable.

These answer the questions a radiologist asks before measuring anything, and they
refuse rather than guess. A protocol field that is not recorded comes back
``not recorded`` with the tag that would have carried it, because "we did not
find kVp" and "kVp is 0" must not look the same.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from radion.domain.enums import Modality
from radion.harness.target import HarnessError, HarnessTarget

#: Where each acquisition field comes from. The tag is part of the answer.
FIELD_TAGS: dict[str, str] = {
    "slice_thickness": "SliceThickness",
    "spacing_between_slices": "SpacingBetweenSlices",
    "pixel_spacing": "PixelSpacing",
    "rows_columns": "Rows, Columns",
    "kernel": "ConvolutionKernel",
    "kvp": "KVP",
    "exposure_time": "ExposureTime",
    "reconstruction_diameter": "ReconstructionDiameter",
    "manufacturer": "Manufacturer",
    "manufacturer_model": "ManufacturerModelName",
    "protocol_name": "ProtocolName",
    "series_description": "SeriesDescription",
    "contrast_agent": "ContrastBolusAgent",
    "contrast_route": "ContrastBolusRoute",
    "tr": "RepetitionTime",
    "te": "EchoTime",
    "ti": "InversionTime",
    "flip_angle": "FlipAngle",
    "field_strength": "MagneticFieldStrength",
    "sequence_name": "SequenceName",
    "scanning_sequence": "ScanningSequence",
    "acquisition_datetime": "AcquisitionDateTime",
}


class AcquisitionField(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str | float | int | None
    tag: str
    recorded: bool


class SeriesAcquisition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    series_uid: str
    description: str | None
    modality: str
    fields: dict[str, AcquisitionField]

    def get(self, name: str) -> AcquisitionField | None:
        return self.fields.get(name)


def acquisition(target: HarnessTarget, *, series_uid: str | None = None) -> SeriesAcquisition:
    """Protocol fields for one series, each with the tag it came from."""
    from radion.dicom.ingest import DirectorySource  # noqa: F401 - documents the source

    series = target.series
    collected: dict[str, AcquisitionField] = {}

    def note(name: str, value: object) -> None:
        tag = FIELD_TAGS.get(name, "")
        text = None if value is None else str(value)
        collected[name] = AcquisitionField(
            value=value if isinstance(value, int | float) else text,
            tag=tag,
            recorded=value is not None and text != "",
        )

    note("pixel_spacing", " x ".join(f"{v:g}" for v in series.pixel_spacing_mm) if series.pixel_spacing_mm else None)
    note(
        "rows_columns",
        f"{series.rows} x {series.cols}" if series.rows and series.cols else None,
    )
    note("slice_thickness", series.slice_thickness_mm)
    note("spacing_between_slices", series.spacing_between_slices_mm)
    note("kernel", series.convolution_kernel)
    note("kvp", series.kvp)
    note("manufacturer", series.manufacturer)
    note("manufacturer_model", series.manufacturer_model)
    note("protocol_name", series.protocol_name)
    note("series_description", series.description)
    note("contrast_agent", series.contrast_agent)
    note(
        "acquisition_datetime",
        series.acquisition_datetime.isoformat() if series.acquisition_datetime else None,
    )
    # Every field the catalogue names is present, whether or not this modality
    # records it. A missing key looks like "not asked"; `recorded: false` with the
    # tag says "asked, and the source does not carry it".
    for name in ("tr", "te", "ti", "flip_angle", "field_strength", "sequence_name",
                 "scanning_sequence", "contrast_route", "exposure_time",
                 "reconstruction_diameter"):
        collected.setdefault(
            name,
            AcquisitionField(value=None, tag=FIELD_TAGS[name], recorded=False),
        )
    return SeriesAcquisition(
        series_uid=series_uid or series.series_uid,
        description=series.description,
        modality=str(series.modality.value if hasattr(series.modality, "value") else series.modality),
        fields=collected,
    )


# -- dose -------------------------------------------------------------------


class DoseReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ctdi_vol_mgy: float | None = None
    dlp_mgy_cm: float | None = None
    source: Literal["dose_report", "tags", "none"] = "none"
    noted: tuple[str, ...] = ()

    @property
    def recorded(self) -> bool:
        return self.ctdi_vol_mgy is not None or self.dlp_mgy_cm is not None


def dose(target: HarnessTarget) -> DoseReport:
    """CTDIvol and DLP when the study records them. Never estimated."""
    if target.series.modality not in (Modality.CT,):
        raise HarnessError(
            "dose is recorded for CT; this series is " + str(target.series.modality.value)
        )
    # The ingested metadata does not carry dose tags, so this reports that
    # honestly rather than computing a number from kVp and mAs.
    return DoseReport(
        source="none",
        noted=(
            "Dose is usually carried by a Radiation Dose Structured Report (RDSR) or by "
            "CTDIvol/DLPCoil tags outside Image Storage. This build does not parse RDSR yet, "
            "so no dose is reported rather than an estimate.",
        ),
    )


# -- quality ----------------------------------------------------------------


class QualityCheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    check: str
    status: Literal["pass", "warn", "fail", "not_checked"]
    detail: str


def quality(target: HarnessTarget, *, expected_region: str | None = None) -> list[QualityCheck]:
    """The checks that decide whether a millimetre may be reported at all."""
    geometry = target.geometry
    checks: list[QualityCheck] = []

    spacing = (geometry.row_spacing_mm, geometry.col_spacing_mm, geometry.slice_spacing_mm)
    if any(value <= 0 for value in spacing):
        checks.append(
            QualityCheck(
                check="spacing",
                status="fail",
                detail="a spacing of zero or less means no length can be reported",
            )
        )
    elif target.projection and abs(spacing[0] - 1.0) < 1e-9 and abs(spacing[1] - 1.0) < 1e-9:
        checks.append(
            QualityCheck(
                check="spacing",
                status="warn",
                detail=(
                    "no PixelSpacing/ImagerPixelSpacing: any length is in pixels, not millimetres"
                ),
            )
        )
    else:
        checks.append(
            QualityCheck(
                check="spacing",
                status="pass",
                detail=f"row {spacing[0]:g} mm, column {spacing[1]:g} mm, slice {spacing[2]:g} mm",
            )
        )

    if target.series.spacing_between_slices_mm and target.series.slice_thickness_mm:
        ratio = target.series.spacing_between_slices_mm / target.series.slice_thickness_mm
        if ratio > 1.5:
            checks.append(
                QualityCheck(
                    check="slice_gap",
                    status="warn",
                    detail=(
                        f"spacing {target.series.spacing_between_slices_mm:g} mm exceeds "
                        f"thickness {target.series.slice_thickness_mm:g} mm: there may be gaps"
                    ),
                )
            )
        else:
            checks.append(
                QualityCheck(check="slice_gap", status="pass", detail="contiguous or overlapping")
            )
    else:
        checks.append(
            QualityCheck(
                check="slice_gap",
                status="not_checked",
                detail="the series does not record both SliceThickness and SpacingBetweenSlices",
            )
        )

    if target.projection:
        checks.append(
            QualityCheck(
                check="coverage",
                status="not_checked",
                detail="a projection has one image; anatomy coverage is not assessable from pixels",
            )
        )
        checks.append(
            QualityCheck(
                check="truncation",
                status="not_checked",
                detail="projection: check the edges of the image by eye",
            )
        )
    else:
        air = np.asarray(target.array)
        # Truncation: tissue-like values touching the edge of the field of view.
        limit = 400.0 if not target.projection else float(np.percentile(air, 99.5))
        edges = {
            "anterior": air[:, 0, :],
            "posterior": air[:, -1, :],
            "right": air[:, :, 0],
            "left": air[:, :, -1],
        }
        touching = [name for name, edge in edges.items() if float(edge.mean()) > limit]
        checks.append(
            QualityCheck(
                check="truncation",
                status="warn" if touching else "pass",
                detail=(
                    f"tissue-density values touch the {', '.join(touching)} edge: the field of "
                    "view may be truncated"
                    if touching
                    else "the field of view does not cut through tissue"
                ),
            )
        )
        checks.append(
            QualityCheck(
                check="coverage",
                status="not_checked",
                detail=(
                    f"expected region {expected_region!r}: coverage is not checked without an "
                    "anatomy model (phase B4)"
                    if expected_region
                    else "no expected region was stated"
                ),
            )
        )
    return checks


__all__ = [
    "AcquisitionField",
    "DoseReport",
    "FIELD_TAGS",
    "QualityCheck",
    "SeriesAcquisition",
    "acquisition",
    "dose",
    "quality",
]
