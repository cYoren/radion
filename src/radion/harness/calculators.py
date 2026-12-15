"""Calculators: formulas with a published source, and never a recommendation.

Every calculator here takes **measurement ids**, states its formula, names its
source and refuses when the modality or the inputs are wrong. A calculator returns
a number or a category — never a sentence in its own words and never a diagnosis.

Rules from ``docs/TOOL-CATALOGUE.md`` section 7:

* a source and a version on every one, and the old version stays callable when a
  guideline is revised;
* category systems need a licence check before they are implemented, recorded in
  ``docs/LICENSES-DEMO.md``;
* clinical review before release, with the reviewer and the date next to it.

Nothing in this module has had a physician review yet, so every calculator says
so: ``reviewed_by`` is empty and the output states
``review_status: pending``. That is the honest state and it must not be hidden.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from radion.harness.target import HarnessError


class CalculatorInput(BaseModel):
    """One role a calculator needs, and what may fill it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    kind: str = Field(description="measurement kind: mask | distance | roi | bidimensional | ratio")
    unit: str
    description: str


class CalculatorSpec(BaseModel):
    """What a calculator is, what it takes and where it comes from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: int
    title: str
    inputs: tuple[CalculatorInput, ...]
    output: str
    output_unit: str
    source: str
    source_url: str | None = None
    licence_checked: bool = False
    reviewed_by: str | None = None
    reviewed_on: str | None = None
    modality: tuple[str, ...] = ()
    min_inputs: int | None = None

    @property
    def review_status(self) -> str:
        return "reviewed" if self.reviewed_by else "pending"

    def public(self) -> dict:
        return {
            **self.model_dump(mode="json"),
            "review_status": self.review_status,
        }


class CalculatorResult(BaseModel):
    """A number or a category, with the formula and the inputs that produced it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["calculation"] = "calculation"
    name: str
    version: int
    value: float
    unit: str
    category: str | None = None
    formula: str
    inputs: dict[str, float]
    source: str
    review_status: str
    notes: tuple[str, ...] = ()

    def summary(self) -> str:
        text = f"{self.value:.4g} {self.unit}".strip()
        if self.category:
            text += f" ({self.category})"
        return text


def _quantity(measurement: dict, *names: str) -> float:
    for name in names:
        if name in measurement and isinstance(measurement[name], int | float):
            return float(measurement[name])
    raise HarnessError(
        "this calculator needs "
        + " or ".join(names)
        + f"; the measurement is a {measurement.get('kind')!r} carrying "
        + ", ".join(sorted(key for key in measurement if isinstance(measurement[key], int | float)))
    )


def _mask_volume(measurement: dict) -> float:
    if measurement.get("kind") != "mask":
        raise HarnessError("this input must be a mask measurement (measure_mask)")
    return float(measurement["volume_mm3"])


def _mask_diameter(measurement: dict) -> float:
    if measurement.get("kind") == "bidimensional":
        return float(measurement["long_mm"])
    if measurement.get("kind") == "mask":
        return float(measurement["equivalent_diameter_mm"])
    if measurement.get("kind") == "distance":
        return float(measurement["mm"])
    raise HarnessError("this input must be a diameter: a bidimensional, distance or mask measurement")


def _mean_hu(measurement: dict) -> float:
    if measurement.get("kind") != "roi":
        raise HarnessError("this input must be a region measurement (measure_roi)")
    return float(measurement["mean"])


SPECS: dict[str, CalculatorSpec] = {
    "ellipsoid_volume": CalculatorSpec(
        name="ellipsoid_volume",
        version=1,
        title="Ellipsoid volume",
        inputs=(
            CalculatorInput(role="a", kind="distance", unit="mm", description="first diameter"),
            CalculatorInput(role="b", kind="distance", unit="mm", description="second diameter"),
            CalculatorInput(role="c", kind="distance", unit="mm", description="third diameter"),
        ),
        output="volume",
        output_unit="mm3",
        source="Euclid, Elements XII; the prolate/oblate spheroid volume π/6·a·b·c",
        licence_checked=True,
        min_inputs=3,
    ),
    "volume_doubling_time": CalculatorSpec(
        name="volume_doubling_time",
        version=1,
        title="Volume doubling time",
        inputs=(
            CalculatorInput(role="v1", kind="mask", unit="mm3", description="earlier volume"),
            CalculatorInput(role="v2", kind="mask", unit="mm3", description="later volume"),
        ),
        output="doubling time",
        output_unit="days",
        source=(
            "Schwartz M. A biomathematical approach to clinical tumor growth. Cancer "
            "1961;14:1272-1294. DT = Δt · ln2 / ln(V2/V1)"
        ),
        licence_checked=True,
    ),
    "sum_of_diameters": CalculatorSpec(
        name="sum_of_diameters",
        version=1,
        title="Sum of target lesion diameters",
        inputs=(
            CalculatorInput(
                role="lesions",
                kind="bidimensional",
                unit="mm",
                description="one or more target lesions",
            ),
        ),
        output="sum",
        output_unit="mm",
        source="RECIST 1.1 (Eisenhauer et al., Eur J Cancer 2009;45:228-247), section 4.1",
        licence_checked=False,
    ),
    "cardiothoracic_ratio": CalculatorSpec(
        name="cardiothoracic_ratio",
        version=1,
        title="Cardiothoracic ratio",
        inputs=(
            CalculatorInput(role="cardiac", kind="distance", unit="mm", description="cardiac width"),
            CalculatorInput(role="thoracic", kind="distance", unit="mm", description="thoracic width"),
        ),
        output="ratio",
        output_unit="ratio",
        source=(
            "Danzer CS. The cardiothoracic ratio: an index of cardiac enlargement. "
            "Am J Med Sci 1919;157:513-521"
        ),
        licence_checked=True,
        modality=("CR", "DX"),
    ),
    "ventricular_width_ratio": CalculatorSpec(
        name="ventricular_width_ratio",
        version=1,
        title="Ventricular width ratio",
        inputs=(
            CalculatorInput(role="frontal_horn", kind="distance", unit="mm", description="frontal horn width"),
            CalculatorInput(role="skull", kind="distance", unit="mm", description="inner skull width"),
        ),
        output="ratio",
        output_unit="ratio",
        source=(
            "Evans WA. An encephalographic ratio for estimating ventricular enlargement "
            "and cerebral atrophy. Arch Neurol Psychiatry 1942;47:931-937"
        ),
        licence_checked=True,
        modality=("CT", "MR"),
    ),
    "low_attenuation_percent": CalculatorSpec(
        name="low_attenuation_percent",
        version=1,
        title="Low-attenuation area percentage",
        inputs=(
            CalculatorInput(role="lung", kind="roi", unit="HU", description="lung measurement"),
        ),
        output="percentage of lung voxels below the threshold",
        output_unit="%",
        source=(
            "Müller NL et al. 'Density mask': an objective method to quantitate emphysema "
            "using computed tomography. Chest 1988;94:782-787. Default threshold -950 HU"
        ),
        licence_checked=True,
        modality=("CT",),
    ),
    "liver_spleen_attenuation": CalculatorSpec(
        name="liver_spleen_attenuation",
        version=1,
        title="Liver-to-spleen attenuation",
        inputs=(
            CalculatorInput(role="liver", kind="roi", unit="HU", description="liver ROI"),
            CalculatorInput(role="spleen", kind="roi", unit="HU", description="spleen ROI"),
        ),
        output="difference and ratio",
        output_unit="HU",
        source=(
            "Radiology metrics for hepatic steatosis: a liver-spleen attenuation difference "
            "of more than 10 HU on unenhanced CT. Reviewed thresholds are entered on review."
        ),
        licence_checked=True,
        modality=("CT",),
    ),
    "pa_aorta_ratio": CalculatorSpec(
        name="pa_aorta_ratio",
        version=1,
        title="Pulmonary artery to aorta ratio",
        inputs=(
            CalculatorInput(role="pa", kind="distance", unit="mm", description="main pulmonary artery diameter"),
            CalculatorInput(role="aorta", kind="distance", unit="mm", description="ascending aorta diameter"),
        ),
        output="ratio",
        output_unit="ratio",
        source=(
            "A ratio above 1 at the level of the bifurcation is the conventional threshold; "
            "the measurement definition is Truong QA et al., JACC Cardiovasc Imaging 2012"
        ),
        licence_checked=True,
        modality=("CT",),
    ),
    "adrenal_washout": CalculatorSpec(
        name="adrenal_washout",
        version=1,
        title="Adrenal washout",
        inputs=(
            CalculatorInput(role="unenhanced", kind="roi", unit="HU", description="unenhanced ROI"),
            CalculatorInput(role="enhanced", kind="roi", unit="HU", description="enhanced ROI"),
            CalculatorInput(role="delayed", kind="roi", unit="HU", description="delayed ROI"),
        ),
        output="absolute and relative washout",
        output_unit="%",
        source=(
            "Korobkin M et al. Delayed enhanced CT for adrenal masses. Radiology "
            "1996;200:737-742; Blake MA et al. AJR 2006;187:1374-1378"
        ),
        licence_checked=True,
        modality=("CT",),
    ),
    "organ_volume": CalculatorSpec(
        name="organ_volume",
        version=1,
        title="Organ volume",
        inputs=(
            CalculatorInput(role="organ", kind="mask", unit="mm3", description="organ mask"),
        ),
        output="volume",
        output_unit="mL",
        source="Volume of a segmentation mask in millilitres (1 mL = 1000 mm3)",
        licence_checked=True,
    ),
}


def list_calculators() -> list[dict]:
    return [spec.public() for spec in SPECS.values()]


def _require(name: str, modality: str | None) -> CalculatorSpec:
    spec = SPECS.get(name)
    if spec is None:
        raise HarnessError(
            f"no calculator named {name!r}; known: {', '.join(sorted(SPECS))}"
        )
    if spec.modality and modality is not None and modality not in spec.modality:
        raise HarnessError(
            f"{name} applies to {', '.join(spec.modality)}; this study is {modality}"
        )
    return spec


def calculate(name: str, inputs: dict[str, list[dict]], *, modality: str | None = None) -> CalculatorResult:
    """Run a calculator over measurements. ``inputs`` maps a role to measurements.

    A typed number is rejected here, before any arithmetic: the rule is ids in,
    ids out, and a calculator that silently accepted ``25.0`` as a diameter would
    let a report cite a number no instrument produced. The rejection names the
    role and the tool that would supply it, because an agent has to recover.
    """
    spec = _require(name, modality)
    for role, measurements in inputs.items():
        if not isinstance(measurements, (list, tuple)):
            raise HarnessError(
                f"calculate takes measurement ids for {role!r}, not a bare value "
                f"({type(measurements).__name__}). Measure it first and pass the id."
            )
        for item in measurements:
            if not isinstance(item, dict) or "kind" not in item:
                raise HarnessError(
                    f"calculate takes measurement payloads for {role!r}; "
                    f"{item!r} is not one. Measure it first and pass the id."
                )
    flat = {
        role: (measurements[0] if measurements else None)
        for role, measurements in inputs.items()
    }
    missing = [item.role for item in spec.inputs if item.role not in flat and item.role != "lesions"]
    if missing:
        raise HarnessError(f"{name} needs {', '.join(missing)}")

    notes: list[str] = []
    if not spec.reviewed_by:
        notes.append(
            "No physician review recorded yet: this calculator is engineering output and "
            "its thresholds are not in this tool."
        )

    if name == "ellipsoid_volume":
        a = _mask_diameter(flat["a"])
        b = _mask_diameter(flat["b"])
        c = _mask_diameter(flat["c"])
        value = math.pi / 6.0 * a * b * c
        return _result(spec, value, "mm3", "π/6 · a · b · c", {"a": a, "b": b, "c": c}, notes)

    if name == "volume_doubling_time":
        v1 = _mask_volume(flat["v1"])
        v2 = _mask_volume(flat["v2"])
        interval = flat["v1"].get("interval_days")
        if not interval:
            raise HarnessError(
                "volume doubling time needs the interval between the two studies in days; "
                "supply it as an input measurement with interval_days"
            )
        if v1 <= 0 or v2 <= 0 or v2 == v1:
            raise HarnessError("the two volumes must be positive and different")
        value = float(interval) * math.log(2.0) / math.log(v2 / v1)
        return _result(
            spec,
            value,
            "days",
            "Δt · ln2 / ln(V2/V1)",
            {"v1": v1, "v2": v2, "interval_days": float(interval)},
            notes,
        )

    if name == "sum_of_diameters":
        lesions = inputs.get("lesions") or []
        if not lesions:
            raise HarnessError("sum_of_diameters needs at least one measured lesion")
        diameters = [_mask_diameter(item) for item in lesions]
        value = float(sum(diameters))
        return _result(
            spec,
            value,
            "mm",
            "Σ d_i",
            {f"lesion_{index + 1}": d for index, d in enumerate(diameters)},
            notes,
        )

    if name in ("cardiothoracic_ratio", "ventricular_width_ratio", "pa_aorta_ratio"):
        first, second = (
            ("cardiac", "thoracic")
            if name == "cardiothoracic_ratio"
            else ("frontal_horn", "skull")
            if name == "ventricular_width_ratio"
            else ("pa", "aorta")
        )
        numerator = _mask_diameter(flat[first])
        denominator = _mask_diameter(flat[second])
        if denominator == 0:
            raise HarnessError("the denominator is zero")
        value = numerator / denominator
        return _result(
            spec,
            value,
            "ratio",
            f"{first} / {second}",
            {first: numerator, second: denominator},
            notes,
        )

    if name == "low_attenuation_percent":
        measurement = flat["lung"]
        if measurement.get("kind") != "roi":
            raise HarnessError("this needs a measure_roi or measure_histogram result")
        fraction = measurement.get("fraction_below")
        if fraction is None:
            raise HarnessError(
                "the ROI has no fraction_below; call measure_histogram with below=-950 and use it"
            )
        return _result(
            spec,
            float(fraction) * 100.0,
            "%",
            "share of voxels below the threshold",
            {"fraction_below": float(fraction)},
            notes,
        )

    if name == "liver_spleen_attenuation":
        liver = _mean_hu(flat["liver"])
        spleen = _mean_hu(flat["spleen"])
        return _result(
            spec,
            liver - spleen,
            "HU",
            "mean(liver) − mean(spleen)",
            {"liver": liver, "spleen": spleen},
            notes,
        )

    if name == "adrenal_washout":
        unenhanced = _mean_hu(flat["unenhanced"])
        enhanced = _mean_hu(flat["enhanced"])
        delayed = _mean_hu(flat["delayed"])
        denominator = enhanced - unenhanced
        if denominator == 0:
            raise HarnessError("enhanced and unenhanced attenuation are equal; washout is undefined")
        absolute = (enhanced - delayed) / denominator * 100.0
        relative = (enhanced - delayed) / enhanced * 100.0 if enhanced else float("nan")
        return CalculatorResult(
            name=spec.name,
            version=spec.version,
            value=absolute,
            unit="%",
            formula="absolute (E−D)/(E−U)·100; relative (E−D)/E·100",
            inputs={"unenhanced": unenhanced, "enhanced": enhanced, "delayed": delayed},
            source=spec.source,
            review_status=spec.review_status,
            notes=(*notes, f"absolute {absolute:.1f} %, relative {relative:.1f} %"),
        )

    if name == "organ_volume":
        volume_mm3 = _mask_volume(flat["organ"])
        return _result(
            spec, volume_mm3 / 1000.0, "mL", "volume_mm3 / 1000", {"volume_mm3": volume_mm3}, notes
        )

    raise HarnessError(f"{name} has a spec but no implementation")  # pragma: no cover


def _result(
    spec: CalculatorSpec,
    value: float,
    unit: str,
    formula: str,
    inputs: dict[str, float],
    notes: list[str],
) -> CalculatorResult:
    return CalculatorResult(
        name=spec.name,
        version=spec.version,
        value=float(value),
        unit=unit,
        formula=formula,
        inputs=inputs,
        source=spec.source,
        review_status=spec.review_status,
        notes=tuple(notes),
    )


__all__ = [
    "CalculatorInput",
    "CalculatorResult",
    "CalculatorSpec",
    "SPECS",
    "calculate",
    "list_calculators",
]
