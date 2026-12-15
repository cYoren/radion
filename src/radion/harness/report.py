"""Draft a report from grounded lines, or reject it.

An impression line is a claim like any other. It must cite an observation, a
view or a measurement, and any number carrying a unit must match a measurement
attached to that line. This is what stops a fluent agent from writing a number
that no tool produced.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from radion.harness.evidence import GroundingError, _known_ids
from radion.harness.measure import (
    AngleMeasurement,
    AnyMeasurement,
    AreaMeasurement,
    BidimensionalMeasurement,
    CobbMeasurement,
    DistanceMeasurement,
    MaskMeasurement,
    RatioMeasurement,
    RoiStats,
)

Quantity = AnyMeasurement

_UNIT_NUMBER = re.compile(r"(-?\d+(?:\.\d+)?)\s*(mm3|mm³|mm2|mm²|mm|mL|HU|%|°|deg)", re.IGNORECASE)


class ReportLine(BaseModel):
    """One impression line and the evidence it rests on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    section: str = "impression"
    evidence_refs: tuple[str, ...] = ()
    view_refs: tuple[str, ...] = ()
    measurements: tuple[Quantity, ...] = Field(default_factory=tuple)


class ReportSection(BaseModel):
    """A named group of validated lines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    lines: tuple[str, ...]


class DraftReport(BaseModel):
    """A validated report draft. The pipeline's report builder can consume it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_uid: str
    impression: tuple[str, ...]
    sections: tuple[ReportSection, ...]
    lines: tuple[ReportLine, ...]
    grounded: bool = True


def _allowed_values(line: ReportLine) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {
        "mm": [],
        "mm3": [],
        "mm2": [],
        "ml": [],
        "hu": [],
        "%": [],
        "deg": [],
    }
    for item in line.measurements:
        if isinstance(item, DistanceMeasurement):
            values["mm"].append(item.mm)
        elif isinstance(item, MaskMeasurement):
            values["mm"].append(item.equivalent_diameter_mm)
            values["mm3"].append(item.volume_mm3)
            values["ml"].append(item.volume_mm3 / 1000.0)
        elif isinstance(item, RoiStats):
            values["hu"].extend(
                [item.mean, item.std, item.minimum, item.maximum, item.p5, item.p95]
            )
        elif isinstance(item, RatioMeasurement):
            values["%"].extend([item.value, item.value * 100.0])
        elif isinstance(item, AreaMeasurement):
            values["mm2"].append(item.area_mm2)
        elif isinstance(item, AngleMeasurement | CobbMeasurement):
            values["deg"].append(item.degrees)
        elif isinstance(item, BidimensionalMeasurement):
            values["mm"].extend([item.long_mm, item.short_mm])
    return values


def _number_is_backed(number: float, unit: str, allowed: dict[str, list[float]]) -> bool:
    key = unit.lower().replace("³", "3").replace("²", "2").replace("°", "deg")
    candidates = allowed.get(key, [])
    for value in candidates:
        tolerance = max(0.06, abs(value) * 0.01)
        if abs(number - value) <= tolerance:
            return True
    return False


def draft_report(
    evidence: dict,
    lines: Iterable[ReportLine],
    *,
    known_views: Iterable[str] = (),
) -> DraftReport:
    """Validate every line and return the impression, or raise GroundingError."""
    entries = tuple(lines)
    if not entries:
        raise GroundingError("an impression needs at least one grounded line")

    known = _known_ids(evidence) | set(known_views)
    for line in entries:
        if not line.text.strip():
            raise GroundingError("an impression line cannot be empty")
        if not line.section.strip():
            raise GroundingError("a report line needs a section name")

        unknown = [ref for ref in (*line.evidence_refs, *line.view_refs) if ref not in known]
        if unknown:
            raise GroundingError(
                "unknown reference(s) in an impression line: " + ", ".join(unknown)
            )
        if not (line.evidence_refs or line.view_refs or line.measurements):
            raise GroundingError(
                "an impression line needs an evidence_ref, a view_ref or a measurement: "
                f"{line.text!r}"
            )

        allowed = _allowed_values(line)
        for number_text, unit in _UNIT_NUMBER.findall(line.text):
            if not _number_is_backed(float(number_text), unit, allowed):
                raise GroundingError(
                    f"{number_text} {unit} in {line.text!r} does not match any measurement "
                    "attached to this line"
                )

    order: list[str] = []
    grouped: dict[str, list[str]] = {}
    for line in entries:
        name = line.section.strip()
        if name not in grouped:
            order.append(name)
            grouped[name] = []
        grouped[name].append(line.text)

    study = evidence.get("study") or {}
    study_uid = study.get("study_uid") or (study.get("meta") or {}).get("study_uid") or ""
    return DraftReport(
        study_uid=str(study_uid),
        impression=tuple(grouped.get("impression", ())),
        sections=tuple(ReportSection(name=name, lines=tuple(grouped[name])) for name in order),
        lines=entries,
    )
