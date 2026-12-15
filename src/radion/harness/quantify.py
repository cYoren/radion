"""The T1 measurement instruments.

Each of these is a contract from ``docs/TOOL-CONTRACTS.md``. They are here rather
than in ``measure.py`` so that file stays the small set of primitives that the
derivations and the oracle share: anything added here must not silently change
what ``measure_mask`` or ``bidimensional`` mean.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from radion.domain.geometry import PatientPoint
from radion.harness.target import HarnessError, HarnessTarget, value_unit


class LineProfile(BaseModel):
    """Intensity along a line, with its edges and its width if it has one peak."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["profile"] = "profile"
    length_mm: float
    unit: str
    minimum: float
    maximum: float
    mean: float
    edges_mm: tuple[float, ...] = Field(
        description="positions of the steepest gradient along the line, in mm from p1"
    )
    fwhm_mm: float | None = Field(
        default=None, description="full width at half maximum, only for a single peak"
    )
    samples: tuple[float, ...] = Field(default=(), description="at most 64 samples, evenly spaced")
    p1_mm: tuple[float, float, float]
    p2_mm: tuple[float, float, float]
    frame_of_reference_uid: str
    view_id: str | None = None

    def summary(self) -> str:
        width = f"{self.fwhm_mm:.1f} mm FWHM" if self.fwhm_mm is not None else "no single peak"
        return f"{self.length_mm:.1f} mm line, {self.minimum:.0f}..{self.maximum:.0f} {self.unit}, {width}"


class Histogram(BaseModel):
    """The intensity distribution inside a mask, with the fractions asked for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["histogram"] = "histogram"
    unit: str
    voxels: int
    volume_mm3: float
    mean: float
    sd: float
    percentiles: dict[str, float]
    below: float | None = None
    above: float | None = None
    fraction_below: float | None = None
    fraction_above: float | None = None
    frame_of_reference_uid: str
    artifact_id: str = ""
    view_id: str | None = None

    def summary(self) -> str:
        parts = [f"{self.mean:.0f} {self.unit} mean over {self.voxels} voxels"]
        if self.fraction_below is not None:
            parts.append(f"{self.fraction_below:.1%} below {self.below:g}")
        if self.fraction_above is not None:
            parts.append(f"{self.fraction_above:.1%} above {self.above:g}")
        return ", ".join(parts)


class Change(BaseModel):
    """The difference between two measurements of the same thing at two times."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["change"] = "change"
    absolute: float
    percent: float
    unit: str
    before: float
    after: float
    interval_days: float | None = None
    doubling_time_days: float | None = None
    rate_per_day_percent: float | None = None
    label: str | None = None

    def summary(self) -> str:
        text = f"{self.absolute:+.2f} {self.unit} ({self.percent:+.1f}%)"
        if self.doubling_time_days is not None:
            text += f", doubling time {self.doubling_time_days:.0f} days"
        return text


class Probe(BaseModel):
    """The value of one voxel: what a pixel under the cursor reads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["probe"] = "probe"
    value: float
    unit: str
    point_mm: tuple[float, float, float]
    voxel: tuple[int, int, int] = Field(description="(i, j, k) of the voxel read, 0-based")
    phase: int = 0
    n_phases: int = 1
    frame_of_reference_uid: str
    view_id: str | None = None

    def summary(self) -> str:
        return f"{self.value:.1f} {self.unit} at voxel {self.voxel}"


class TimeCurve(BaseModel):
    """Mean intensity of one region at every time point of a 4D series, and its numbers.

    Nothing here is a category: the curve and the scalars derived from it are
    reported, and what they mean is for the reader.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["time_curve"] = "time_curve"
    unit: str
    voxels: int
    ordered_by: str = Field(description="the DICOM attribute that ordered the phases")
    time_unit: str | None = Field(description="s or ms; null when only the order is known")
    times: tuple[float | None, ...] = Field(description="offset of each phase from phase 0")
    mean: tuple[float, ...]
    sd: tuple[float, ...]
    direction: str = Field(description="'up' looks for a maximum, 'down' for a minimum")
    baseline: float = Field(description="mean at phase 0")
    peak: float
    peak_phase: int
    peak_change: float = Field(description="peak minus baseline, signed, in the unit")
    peak_change_percent: float | None = Field(
        default=None, description="of the baseline; only for an uncalibrated signal"
    )
    time_to_peak: float | None = None
    slope_to_peak: float | None = Field(
        default=None, description="peak_change / time_to_peak, per time unit"
    )
    washout_fraction: float | None = Field(
        default=None,
        description="(peak - last) / (peak - baseline): 0 stays at the peak, 1 is back to baseline",
    )
    area_under_change: float | None = Field(
        default=None, description="trapezoid area of (mean - baseline) over time"
    )
    frame_of_reference_uid: str
    view_id: str | None = None

    def summary(self) -> str:
        when = f" at {self.time_to_peak:g} {self.time_unit}" if self.time_to_peak is not None else ""
        return (
            f"peak {self.peak:.1f} {self.unit} at phase {self.peak_phase}{when} "
            f"({self.peak_change:+.1f} from baseline)"
        )


# -- profile ---------------------------------------------------------------


def profile(
    target: HarnessTarget,
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    *,
    frame: str = "patient",
    width_mm: float = 0.0,
    view_id: str | None = None,
) -> LineProfile:
    """Sample intensity along a line, with the steepest gradients as edges.

    ``width_mm`` averages a cylinder of that diameter around the line, which is
    what makes a profile through a noisy structure readable without inventing
    smoothing that the caller cannot see.
    """
    from scipy import ndimage

    geometry = target.geometry
    if frame == "voxel":
        p1_mm = geometry.voxel_to_patient(*p1).as_tuple()
        p2_mm = geometry.voxel_to_patient(*p2).as_tuple()
    elif frame == "patient":
        p1_mm, p2_mm = tuple(p1), tuple(p2)  # type: ignore[assignment]
    else:
        raise HarnessError("frame must be 'voxel' or 'patient'")

    length = math.dist(p1_mm, p2_mm)
    if length <= 0:
        raise HarnessError("the two points of a profile must be distinct")
    spacing = min(
        geometry.row_spacing_mm, geometry.col_spacing_mm, geometry.slice_spacing_mm
    )
    count = max(8, min(512, int(round(length / spacing)) + 1))
    t = np.linspace(0.0, 1.0, count)
    points = np.array(
        [
            [p1_mm[axis] + value * (p2_mm[axis] - p1_mm[axis]) for axis in range(3)]
            for value in t
        ]
    )
    # ``patient_to_voxel`` returns (i, j, k) - the order a human reads - while the
    # array is (k, j, i). Passing the tuple straight to ``map_coordinates`` samples
    # the transpose, which returns a plausible but wrong profile: every value comes
    # from the wrong slice. Reversing here is the one conversion point.
    indices = np.array(
        [
            geometry.patient_to_voxel(PatientPoint(x=row[0], y=row[1], z=row[2]))[::-1]
            for row in points
        ]
    )

    array = np.asarray(target.array, dtype=np.float32)
    values = ndimage.map_coordinates(array, indices.T, order=1, mode="nearest")

    if width_mm > 0:
        # Average a disc of the requested diameter perpendicular to the line.
        direction = (np.array(p2_mm) - np.array(p1_mm)) / length
        radius_mm = width_mm / 2.0
        samples = [values]
        for angle in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            reference = np.array([0.0, 0.0, 1.0])
            if abs(float(direction @ reference)) > 0.9:
                reference = np.array([1.0, 0.0, 0.0])
            side = np.cross(direction, reference)
            side /= np.linalg.norm(side)
            other = np.cross(direction, side)
            offset = radius_mm * (
                math.cos(angle) * side + math.sin(angle) * other
            ) * 0.5
            shifted = np.array(
                [
                    geometry.patient_to_voxel(
                        PatientPoint(
                            x=row[0] + offset[0], y=row[1] + offset[1], z=row[2] + offset[2]
                        )
                    )[::-1]
                    for row in points
                ]
            )
            samples.append(
                ndimage.map_coordinates(array, shifted.T, order=1, mode="nearest")
            )
        values = np.mean(samples, axis=0)

    gradient = np.abs(np.gradient(values))
    edges: list[float] = []
    if gradient.max() > 0:
        # The two steepest, non-adjacent crossings: an edge has two sides.
        order = np.argsort(gradient)[::-1]
        for index in order:
            position = float(t[index]) * length
            if all(abs(position - other) > length * 0.15 for other in edges):
                edges.append(position)
            if len(edges) == 2:
                break
    edges.sort()

    fwhm = None
    baseline = float(np.percentile(values, 10))
    peak = float(values.max())
    if peak > baseline:
        half = baseline + (peak - baseline) / 2.0
        above = np.nonzero(values >= half)[0]
        if above.size >= 2 and _single_peak(values, above):
            fwhm = float((t[above[-1]] - t[above[0]]) * length)

    step = max(1, count // 64)
    unit = value_unit(target)
    return LineProfile(
        length_mm=length,
        unit=unit,
        minimum=float(values.min()),
        maximum=peak,
        mean=float(values.mean()),
        edges_mm=tuple(round(value, 3) for value in edges),
        fwhm_mm=fwhm,
        samples=tuple(round(float(value), 2) for value in values[::step][:64]),
        p1_mm=p1_mm,
        p2_mm=p2_mm,
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        view_id=view_id,
    )


def _single_peak(values: np.ndarray, above: np.ndarray) -> bool:
    """True when the region above half maximum has one contiguous run."""
    gaps = np.diff(above)
    return bool(gaps.size == 0 or gaps.max() == 1)


# -- histogram -------------------------------------------------------------


def histogram(
    target: HarnessTarget,
    mask: np.ndarray,
    *,
    below: float | None = None,
    above: float | None = None,
    artifact_id: str = "",
    view_id: str | None = None,
) -> Histogram:
    """The distribution of intensities inside a mask, with the fractions asked for."""
    array = np.asarray(mask, dtype=bool)
    if array.shape != target.array.shape:
        raise HarnessError(
            f"mask shape {array.shape} does not match the volume {target.array.shape}"
        )
    if not array.any():
        raise HarnessError("the mask is empty, so it has no distribution")
    values = np.asarray(target.array[array], dtype=np.float64)
    percentiles = {
        f"p{int(q)}": round(float(np.percentile(values, q)), 3) for q in (5, 25, 50, 75, 95)
    }
    unit = value_unit(target)
    return Histogram(
        unit=unit,
        voxels=int(values.size),
        volume_mm3=float(values.size) * target.geometry.voxel_volume_mm3,
        mean=float(values.mean()),
        sd=float(values.std()),
        percentiles=percentiles,
        below=below,
        above=above,
        fraction_below=float((values < below).mean()) if below is not None else None,
        fraction_above=float((values > above).mean()) if above is not None else None,
        frame_of_reference_uid=target.geometry.frame_of_reference_uid,
        artifact_id=artifact_id,
        view_id=view_id,
    )


# -- change ----------------------------------------------------------------


def change(
    before: float,
    after: float,
    *,
    unit: str,
    interval_days: float | None = None,
    kind: str = "volume",
    label: str | None = None,
) -> Change:
    """Absolute and percent change, with doubling time when it is defined.

    Doubling time needs two **volumes** and a real interval:
    ``interval_days * ln 2 / ln(V2 / V1)``. Asking for it on a diameter would be
    a different formula (and a wrong one), so it is refused.
    """
    if before == 0:
        raise HarnessError("the earlier measurement is zero, so percent change is undefined")
    absolute = after - before
    percent = absolute / abs(before) * 100.0
    doubling = None
    rate = None
    if interval_days is not None and interval_days > 0:
        rate = percent / interval_days
        if kind == "volume" and before > 0 and after > 0 and after != before:
            ratio = after / before
            doubling = interval_days * math.log(2.0) / math.log(ratio)
    return Change(
        absolute=absolute,
        percent=percent,
        unit=unit,
        before=before,
        after=after,
        interval_days=interval_days,
        doubling_time_days=doubling,
        rate_per_day_percent=rate,
        label=label,
    )




# -- probe -----------------------------------------------------------------


def probe(
    target: HarnessTarget,
    point_mm: tuple[float, float, float],
    *,
    view_id: str | None = None,
) -> Probe:
    """The stored value of the voxel containing a patient point (LPS mm)."""
    geometry = target.geometry
    i, j, k = geometry.patient_to_voxel(PatientPoint(x=point_mm[0], y=point_mm[1], z=point_mm[2]))
    ri, rj, rk = round(i), round(j), round(k)
    depth, rows, cols = target.array.shape
    if not (0 <= rk < depth and 0 <= rj < rows and 0 <= ri < cols):
        raise HarnessError(
            f"the point is outside the volume (nearest voxel would be i={ri}, j={rj}, k={rk}; "
            f"the volume is {cols} x {rows} x {depth})"
        )
    return Probe(
        value=float(target.array[rk, rj, ri]),
        unit=value_unit(target),
        point_mm=tuple(float(v) for v in point_mm),  # type: ignore[arg-type]
        voxel=(ri, rj, rk),
        phase=target.phase,
        n_phases=target.n_phases,
        frame_of_reference_uid=geometry.frame_of_reference_uid,
        view_id=view_id,
    )


# -- time curve ------------------------------------------------------------


def time_curve(
    target: HarnessTarget,
    *,
    mask: np.ndarray | None = None,
    center_mm: tuple[float, float, float] | None = None,
    radius_mm: float | None = None,
    direction: str = "up",
    view_id: str | None = None,
) -> TimeCurve:
    """Region mean over every phase of a 4D series, with peak, slope, washout and area."""
    from radion.harness.measure import _sphere_mask

    if target.phases is None:
        raise HarnessError(
            "this series is not 4D: no slice position repeats, so there is no time axis"
        )
    if direction not in ("up", "down"):
        raise HarnessError("direction must be 'up' or 'down'")
    if (mask is None) == (center_mm is None):
        raise HarnessError("give either a mask or center_mm+radius_mm, not both")

    arrays = target.phases.arrays
    if mask is not None:
        region = np.asarray(mask, dtype=bool)
        if region.shape != arrays[0].shape:
            raise HarnessError(f"mask shape {region.shape} does not match the volume {arrays[0].shape}")
        if not region.any():
            raise HarnessError("the ROI is empty")
        series = [np.asarray(a[region], dtype=np.float64) for a in arrays]
    else:
        if radius_mm is None:
            raise HarnessError("radius_mm is required with center_mm")
        inside, (k0, j0, i0), (k1, j1, i1) = _sphere_mask(target, center_mm, radius_mm)
        if not inside.any():
            raise HarnessError(
                "the sphere holds no voxel centre: enlarge radius_mm or move center_mm"
            )
        series = [
            np.asarray(a[k0 : k1 + 1, j0 : j1 + 1, i0 : i1 + 1][inside], dtype=np.float64)
            for a in arrays
        ]

    means = np.array([v.mean() for v in series])
    sds = np.array([v.std() for v in series])
    times = target.phases.times
    timed = all(t is not None for t in times)
    baseline = float(means[0])
    peak_phase = int(np.argmax(means) if direction == "up" else np.argmin(means))
    peak = float(means[peak_phase])
    change = peak - baseline
    unit = value_unit(target)

    time_to_peak = slope = auc = None
    if timed:
        clock = np.array(times, dtype=np.float64)
        time_to_peak = float(clock[peak_phase])
        if peak_phase > 0 and time_to_peak > 0:
            slope = change / time_to_peak
        auc = float(np.trapezoid(means - baseline, clock))
    washout = None
    if change != 0 and peak_phase < len(means) - 1:
        washout = float((peak - means[-1]) / change)

    return TimeCurve(
        unit=unit,
        voxels=int(series[0].size),
        ordered_by=target.phases.ordered_by,
        time_unit=target.phases.time_unit if timed else None,
        times=tuple(times),
        mean=tuple(float(v) for v in means),
        sd=tuple(float(v) for v in sds),
        direction=direction,
        baseline=baseline,
        peak=peak,
        peak_phase=peak_phase,
        peak_change=change,
        peak_change_percent=(100.0 * change / baseline) if unit == "a.u." and baseline > 0 else None,
        time_to_peak=time_to_peak,
        slope_to_peak=slope,
        washout_fraction=washout,
        area_under_change=auc,
        frame_of_reference_uid=target.geometry.frame_of_reference_uid,
        view_id=view_id,
    )


__all__ = [
    "Change",
    "Histogram",
    "LineProfile",
    "Probe",
    "TimeCurve",
    "change",
    "histogram",
    "probe",
    "profile",
    "time_curve",
]
