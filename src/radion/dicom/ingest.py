"""From DICOM instances to a validated volume.

Two sources are supported:

* ``DicomwebSource`` - production; QIDO-RS to enumerate, WADO-RS to retrieve.
* ``DirectorySource`` - a folder of ``.dcm`` files; used by tests, the demo and
  one-off imports.

Everything downstream sees the same ``StudyBundle``. Geometry is validated at
this boundary, because a volume whose slice spacing is inconsistent must fail
loudly here rather than silently produce measurements that are wrong by 20%.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
from pydicom import dcmread
from pydicom.dataset import Dataset

from radion.dicom.client import DicomwebClient
from radion.domain.enums import Modality
from radion.domain.geometry import VolumeGeometry
from radion.domain.study import SeriesMeta

logger = logging.getLogger(__name__)


class IngestError(RuntimeError):
    pass


def dicom_json_value(item: dict, tag: str) -> object | None:
    """Read one DICOM JSON attribute, tolerating both legal response shapes.

    DICOM JSON is ``{tag: {"Value": [...]}}``; some archives (Orthanc) wrap the
    attribute in a one-element list, and return a bare object instead of a
    one-element list for single-result queries. Both appear in practice, and
    getting this wrong raises ``KeyError: 0`` at ingest time.
    """
    entry = item.get(tag)
    if isinstance(entry, list):
        entry = entry[0] if entry else None
    if not isinstance(entry, dict):
        return None
    values = entry.get("Value") or []
    return values[0] if values else None


@dataclass(frozen=True)
class PhaseSet:
    """The time points of a 4D series (cardiac or respiratory phases, contrast time points).

    ``arrays[t]`` is the full ``(k, j, i)`` volume at phase ``t``; every phase shares
    one geometry. ``times[t]`` is the offset from phase 0 in ``time_unit`` when the
    ordering tag is a clock (acquisition or content time in seconds, trigger time in
    milliseconds), and ``None`` when the order is all that is known.
    """

    arrays: tuple[np.ndarray, ...]
    instances: tuple[tuple[str, ...], ...]
    times: tuple[float | None, ...]
    time_unit: str | None
    ordered_by: str

    @property
    def count(self) -> int:
        return len(self.arrays)


@dataclass
class Volume:
    """A loaded series with validated geometry.

    For a 4D series ``array`` and ``instances`` are phase 0 and ``phases`` holds
    all of them.
    """

    array: np.ndarray  # (k, j, i), float32; Hounsfield units for CT
    geometry: VolumeGeometry
    instances: tuple[str, ...]  # SOP Instance UIDs ordered along k
    series: SeriesMeta
    warnings: list[str] = field(default_factory=list)
    # True for a planar radiograph held as a one-slice array. Its geometry is
    # image space, NOT patient space: tools must not report patient-space mm.
    projection: bool = False
    phases: PhaseSet | None = None

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.array.shape)  # type: ignore[return-value]

    def pixel_digest(self) -> str:
        payload = np.ascontiguousarray(np.rint(self.array).astype(np.int16))
        return "sha256:" + hashlib.sha256(payload.tobytes()).hexdigest()

    def images_digest(self) -> str:
        """Every phase's pixels and where they lie in the patient."""
        digest = hashlib.sha256(self.pixel_digest().encode())
        for array in self.phases.arrays if self.phases else ():
            digest.update(np.ascontiguousarray(np.rint(array).astype(np.int16)).tobytes())
        g = self.geometry
        place = (g.row_spacing_mm, g.col_spacing_mm, g.slice_spacing_mm, *g.orientation, *g.origin)
        digest.update(repr((self.shape, [round(float(v), 4) + 0.0 for v in place])).encode())
        return "sha256:" + digest.hexdigest()


@dataclass
class StudyBundle:
    study_uid: str
    study_date: date | None
    study_description: str | None
    series: tuple[SeriesMeta, ...]
    volumes: dict[str, Volume]
    warnings: list[str] = field(default_factory=list)
    #: Data that belongs to the study but was not read: unreadable or
    #: conflicting files, series past the per-study cap. Non-empty means the
    #: analysis would see less than the archive holds.
    dropped: list[str] = field(default_factory=list)

    @property
    def is_partial(self) -> bool:
        return bool(self.dropped)


class StudySource(Protocol):
    study_uid: str

    def series_meta(self) -> list[SeriesMeta]: ...

    def read_instance(self, series_uid: str, sop_uid: str) -> Dataset: ...


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


class DirectorySource:
    """Read a folder of DICOM files. Not a PACS: just files."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.study_uid = ""
        self._index: dict[str, dict[str, Path]] = defaultdict(dict)
        self._headers: dict[str, Dataset] = {}
        #: Files that look like DICOM but could not be used (see StudyBundle.dropped).
        self.problems: list[str] = []
        self._scan()

    def _scan(self) -> None:
        files = sorted(p for p in self.root.rglob("*") if p.is_file())
        studies: set[str] = set()
        conflicted: set[tuple[str, str]] = set()
        for path in files:
            try:
                ds = dcmread(path, stop_before_pixels=True, force=True)
            except Exception as exc:  # noqa: BLE001
                # A README or a thumbnail is not DICOM and is skipped quietly;
                # a file that *claims* to be DICOM and does not parse is part
                # of the study that we failed to read, and must be reported.
                if _looks_like_dicom(path):
                    self.problems.append(
                        f"unreadable DICOM file {path.name}: {type(exc).__name__}"
                    )
                continue
            study_uid = getattr(ds, "StudyInstanceUID", None)
            series_uid = getattr(ds, "SeriesInstanceUID", None)
            sop_uid = getattr(ds, "SOPInstanceUID", None)
            if not (study_uid and series_uid and sop_uid):
                # A DICOMDIR index legitimately has none; anything else named or
                # marked as DICOM without them is a file of the study we lost.
                if _looks_like_dicom(path) and not _is_dicomdir(path, ds):
                    self.problems.append(
                        f"DICOM file {path.name} is unreadable or has no study/series/instance UID"
                    )
                continue
            previous = self._index[str(series_uid)].get(str(sop_uid))
            if previous is not None:
                if _file_digest(previous) != _file_digest(path):
                    self.problems.append(
                        f"instance {sop_uid} appears twice with different content "
                        f"({previous.name}, {path.name}); neither copy can be trusted"
                    )
                    conflicted.add((str(series_uid), str(sop_uid)))
                # An identical copy is harmless: keep the first.
                continue
            studies.add(str(study_uid))
            self._index[str(series_uid)][str(sop_uid)] = path
            self._headers[str(sop_uid)] = ds
        # "Neither copy can be trusted" holds even when partial ingest is
        # allowed: the instance is left out, not read from whichever came first.
        for series_uid, sop_uid in conflicted:
            self._index[series_uid].pop(sop_uid, None)
            self._headers.pop(sop_uid, None)
            if not self._index[series_uid]:
                del self._index[series_uid]
        if not studies:
            raise IngestError(f"no DICOM instances found under {self.root}")
        if len(studies) > 1:
            raise IngestError(
                f"{self.root} contains {len(studies)} studies; ingest one study at a time "
                f"(found {sorted(studies)[:3]})"
            )
        self.study_uid = studies.pop()

    def series_meta(self) -> list[SeriesMeta]:
        out = []
        for series_uid, instances in self._index.items():
            headers = [self._headers[uid] for uid in instances]
            out.append(_series_meta_from_headers(series_uid, headers))
        return sorted(out, key=lambda s: (s.series_number if s.series_number is not None else 1 << 30))

    def read_instance(self, series_uid: str, sop_uid: str) -> Dataset:
        path = self._index[series_uid][sop_uid]
        return dcmread(path, force=True)

    def study_header(self) -> Dataset:
        return next(iter(self._headers.values()))


def _looks_like_dicom(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(132)
    except OSError:
        head = b""
    if head.startswith(b"\x00\x05\x16\x07"):
        # AppleDouble: the "._name.dcm" companion macOS writes next to each file
        # on a USB stick or in a zip. File-system metadata, not a lost image.
        return False
    if path.suffix.lower() in (".dcm", ".dicom"):
        return True
    return len(head) == 132 and head[128:132] == b"DICM"


def _is_dicomdir(path: Path, ds: Dataset) -> bool:
    media = str(getattr(getattr(ds, "file_meta", None), "MediaStorageSOPClassUID", "") or "")
    return path.name.upper() == "DICOMDIR" or media == "1.2.840.10008.1.3.10"


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_instance_identity(ds: Dataset, study_uid: str, series_uid: str, sop_uid: str) -> None:
    """Refuse an instance whose own UIDs are not the ones that were asked for.

    An archive or a folder that answers a request with another study's object
    would otherwise have that object analysed, exported and STOWed under this
    study's identity.
    """
    got = (
        str(getattr(ds, "StudyInstanceUID", "") or ""),
        str(getattr(ds, "SeriesInstanceUID", "") or ""),
        str(getattr(ds, "SOPInstanceUID", "") or ""),
    )
    want = (study_uid, series_uid, sop_uid)
    if got != want:
        names = ("study", "series", "instance")
        diffs = [f"{n} {g or '(missing)'} != {w}" for n, g, w in zip(names, got, want, strict=True) if g != w]
        raise IngestError("retrieved object does not match the request: " + "; ".join(diffs))


class DicomwebSource:
    def __init__(self, client: DicomwebClient, study_uid: str) -> None:
        self.client = client
        self.study_uid = study_uid
        self._series = client.query_series(study_uid)
        self._instance_cache: dict[str, list[str]] = {}

    def series_meta(self) -> list[SeriesMeta]:
        out: list[SeriesMeta] = []
        for qido in self._series:
            instances = self._instances(qido.series_uid)
            if not instances:
                continue
            probe = self.read_instance(qido.series_uid, instances[0])
            sample = [probe]
            if len(instances) > 1:
                sample.append(self.read_instance(qido.series_uid, instances[-1]))
            out.append(_series_meta_from_headers(qido.series_uid, sample, fallback_count=len(instances)))
        return out

    def _instances(self, series_uid: str) -> list[str]:
        if series_uid not in self._instance_cache:
            payload = self.client.query_instances(self.study_uid, series_uid)
            uids = []
            for item in payload:
                value = dicom_json_value(item, "00080018")  # SOPInstanceUID
                if value:
                    uids.append(str(value))
            self._instance_cache[series_uid] = uids
        return self._instance_cache[series_uid]

    def read_instance(self, series_uid: str, sop_uid: str) -> Dataset:
        ds = self.client.retrieve_instance(self.study_uid, series_uid, sop_uid)
        check_instance_identity(ds, self.study_uid, series_uid, sop_uid)
        return ds


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------


def _num(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _fg_attr(ds: Dataset, seq_name: str, attr_name: str, frame_index: int = 0) -> object | None:
    """Read a tag from top-level dataset, PerFrameFunctionalGroups, or SharedFunctionalGroups."""
    direct = getattr(ds, attr_name, None)
    if direct is not None:
        return direct
    per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if per_frame and 0 <= frame_index < len(per_frame):
        sub = getattr(per_frame[frame_index], seq_name, None)
        if sub and len(sub) > 0:
            val = getattr(sub[0], attr_name, None)
            if val is not None:
                return val
    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    if shared and len(shared) > 0:
        sub = getattr(shared[0], seq_name, None)
        if sub and len(sub) > 0:
            val = getattr(sub[0], attr_name, None)
            if val is not None:
                return val
    return None


def _series_meta_from_headers(series_uid: str, headers: list[Dataset], fallback_count: int | None = None) -> SeriesMeta:
    head = headers[0]
    modality_raw = str(getattr(head, "Modality", "OT") or "OT")
    try:
        modality = Modality(modality_raw)
    except ValueError:
        modality = Modality.OT

    spacing = _fg_attr(head, "PixelMeasuresSequence", "PixelSpacing", 0)
    pixel_spacing = (float(spacing[0]), float(spacing[1])) if spacing and len(spacing) == 2 else None

    iop = _fg_attr(head, "PlaneOrientationSequence", "ImageOrientationPatient", 0)
    plane = "unknown"
    if iop and len(iop) == 6:
        row = [float(v) for v in iop[0:3]]
        col = [float(v) for v in iop[3:6]]
        normal = [
            row[1] * col[2] - row[2] * col[1],
            row[2] * col[0] - row[0] * col[2],
            row[0] * col[1] - row[1] * col[0],
        ]
        if abs(normal[2]) > 0.9:
            plane = "axial"
        elif abs(normal[1]) > 0.9:
            plane = "coronal"
        elif abs(normal[0]) > 0.9:
            plane = "sagittal"
        else:
            plane = "oblique"

    frame_sum = sum(max(1, int(getattr(h, "NumberOfFrames", 1) or 1)) for h in headers)
    count = max(frame_sum, fallback_count or len(headers))

    series_number = getattr(head, "SeriesNumber", None)
    description = getattr(head, "SeriesDescription", None)
    ipp_raw = _fg_attr(head, "PlanePositionSequence", "ImagePositionPatient", 0)

    return SeriesMeta(
        series_uid=series_uid,
        series_number=int(series_number) if series_number is not None else None,
        description=str(description) if description else None,
        modality=modality,
        body_part=str(getattr(head, "BodyPartExamined", "") or "") or None,
        view_position=str(getattr(head, "ViewPosition", "") or "") or None,
        protocol_name=str(getattr(head, "ProtocolName", "") or "") or None,
        rows=int(getattr(head, "Rows", 0) or 0) or None,
        cols=int(getattr(head, "Columns", 0) or 0) or None,
        num_instances=count,
        pixel_spacing_mm=pixel_spacing,
        slice_thickness_mm=_num(_fg_attr(head, "PixelMeasuresSequence", "SliceThickness", 0)),
        spacing_between_slices_mm=_num(
            _fg_attr(head, "PixelMeasuresSequence", "SpacingBetweenSlices", 0)
        ),
        frame_of_reference_uid=str(getattr(head, "FrameOfReferenceUID", "") or "") or None,
        image_orientation_patient=tuple(float(v) for v in iop) if iop and len(iop) == 6 else None,
        image_position_patient=(
            tuple(float(v) for v in ipp_raw[:3])  # type: ignore[index]
            if ipp_raw
            else None
        ),
        plane=plane,  # type: ignore[arg-type]
        role=_infer_role(str(description or ""), modality, count, plane),
        manufacturer=str(getattr(head, "Manufacturer", "") or "") or None,
        manufacturer_model=str(getattr(head, "ManufacturerModelName", "") or "") or None,
        convolution_kernel=str(getattr(head, "ConvolutionKernel", "") or "")
        or (str(getattr(head, "SoftwareVersions", "")) or None),
        kvp=_num(getattr(head, "KVP", None)),
        contrast_agent=str(getattr(head, "ContrastBolusAgent", "") or "") or None,
        acquisition_datetime=_parse_dt(head),
    )


def _infer_role(description: str, modality: Modality, count: int, plane: str) -> str:
    text = description.lower()
    if any(k in text for k in ("localizer", "scout", "topogram", "surview")):
        return "localizer"
    if "mip" in text or "maximum intensity" in text:
        return "mip"
    if "minip" in text:
        return "minip"
    if "perfusion" in text:
        return "perfusion"
    if modality in (Modality.CR, Modality.DX):
        return "primary_projection"
    if modality in (Modality.CT, Modality.MR) and plane == "axial" and count >= 20:
        return "primary_volume"
    if modality in (Modality.CT, Modality.MR) and count >= 8:
        return "reformat"
    return "other"


def _parse_dt(ds: Dataset) -> datetime | None:
    raw = getattr(ds, "AcquisitionDateTime", None) or getattr(ds, "SeriesDate", None)
    if not raw:
        return None
    try:
        text = str(raw)
        fmt = "%Y%m%d%H%M%S.%f" if "." in text else ("%Y%m%d%H%M%S" if len(text) >= 14 else "%Y%m%d")
        return datetime.strptime(text, fmt)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Volume construction
# ---------------------------------------------------------------------------


def load_series(source: StudySource, series: SeriesMeta) -> Volume:
    """Read every instance of a series and build a validated volume."""
    if series.modality is Modality.SEG:
        raise IngestError("segmentation objects are not treated as source volumes")
    if series.is_projection:
        return load_projection(source, series)

    instance_uids = _instance_uids(source, series)
    if not instance_uids:
        raise IngestError(f"series {series.series_uid} has no instances")

    # Classic (1 frame per instance) and Enhanced multi-frame (N frames per instance,
    # PerFrameFunctionalGroupsSequence / SharedFunctionalGroupsSequence) share one
    # frame-level geometry assembly path.
    raw_frames: list[tuple[str, Dataset, int, list[float], np.ndarray | None]] = []
    first_ds: Dataset | None = None
    for sop_uid in instance_uids:
        ds = source.read_instance(series.series_uid, sop_uid)
        if first_ds is None:
            first_ds = ds
        n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
        if n_frames > 1:
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim != 3 or arr.shape[0] != n_frames:
                raise IngestError(
                    f"enhanced instance {sop_uid} declares {n_frames} frames, got pixel shape {arr.shape}"
                )
            for f_idx in range(n_frames):
                ipp_raw = _fg_attr(ds, "PlanePositionSequence", "ImagePositionPatient", f_idx)
                if ipp_raw is None:
                    raise IngestError(
                        f"instance {sop_uid} frame {f_idx} has no ImagePositionPatient; cannot build "
                        "a geometrically valid volume"
                    )
                raw_frames.append((sop_uid, ds, f_idx, [float(v) for v in ipp_raw], arr[f_idx]))  # type: ignore[union-attr]
        else:
            ipp_raw = _fg_attr(ds, "PlanePositionSequence", "ImagePositionPatient", 0)
            if ipp_raw is None:
                raise IngestError(
                    f"instance {sop_uid} has no ImagePositionPatient; cannot build a geometrically "
                    "valid volume (this is a hard requirement, not a heuristic)"
                )
            raw_frames.append((sop_uid, ds, 0, [float(v) for v in ipp_raw], None))  # type: ignore[union-attr]

    assert first_ds is not None
    iop = _fg_attr(first_ds, "PlaneOrientationSequence", "ImageOrientationPatient", 0)
    if iop is None or len(iop) != 6:  # type: ignore[arg-type]
        raise IngestError(f"series {series.series_uid} has no valid ImageOrientationPatient")
    orientation = tuple(float(v) for v in iop)  # type: ignore[union-attr]
    row = orientation[0:3]
    col = orientation[3:6]
    normal = (
        row[1] * col[2] - row[2] * col[1],
        row[2] * col[0] - row[0] * col[2],
        row[0] * col[1] - row[1] * col[0],
    )

    positioned = []
    for sop_uid, ds, f_idx, ipp, pre_slice in raw_frames:
        proj = sum(p * n for p, n in zip(ipp, normal, strict=True))
        positioned.append((proj, sop_uid, ds, f_idx, ipp, pre_slice))
    positioned.sort(key=lambda item: item[0])

    # A 4D series stores every slice position once per phase. Split it into phases
    # instead of letting repeated positions poison the slice spacing.
    all_frames = list(positioned)
    groups = _position_groups(positioned)
    phase_frames: list[list[tuple]] | None = None
    phase_times: tuple[float | None, ...] = ()
    phase_unit: str | None = None
    ordered_by = ""
    if any(len(group) > 1 for group in groups):
        sizes = sorted({len(group) for group in groups})
        if len(sizes) != 1:
            raise IngestError(
                f"series {series.series_uid} repeats some slice positions and not others "
                f"({len(groups)} positions with {sizes[0]} to {sizes[-1]} frames each); "
                "refusing to guess which frames belong together"
            )
        phase_frames, phase_times, phase_unit, ordered_by = _order_phases(groups)
        positioned = phase_frames[0]

    origin = tuple(positioned[0][4])
    spacing = _fg_attr(positioned[0][2], "PixelMeasuresSequence", "PixelSpacing", positioned[0][3])
    if spacing is None or len(spacing) != 2:  # type: ignore[arg-type]
        raise IngestError(f"series {series.series_uid} has no PixelSpacing")
    row_spacing, col_spacing = float(spacing[0]), float(spacing[1])  # type: ignore[index]

    if len(positioned) > 1:
        deltas = np.diff([p for p, *_ in positioned])
    else:
        single = (
            _num(
                _fg_attr(
                    positioned[0][2], "PixelMeasuresSequence", "SliceThickness", positioned[0][3]
                )
            )
            or 1.0
        )
        deltas = np.array([single])
    slice_spacing = float(np.median(deltas)) if len(deltas) else 1.0
    if slice_spacing <= 0:
        raise IngestError(f"series {series.series_uid} has non-positive slice spacing {slice_spacing}")
    warnings: list[str] = []
    if len(deltas) and float(np.max(np.abs(deltas - slice_spacing))) > max(0.01, 0.05 * slice_spacing):
        spread = float(np.max(np.abs(deltas - slice_spacing)))
        warnings.append(
            f"irregular slice spacing (max deviation {spread:.2f}mm); measurements assume "
            f"uniform {slice_spacing:.3f}mm and may be inaccurate"
        )

    rows = int(positioned[0][2].Rows)
    cols = int(positioned[0][2].Columns)
    k = len(positioned)
    for _, _, ds, _, _, _ in all_frames:
        if int(ds.Rows) != rows or int(ds.Columns) != cols:
            raise IngestError("series mixes image sizes; refusing to stack mismatched instances")

    volume, sop_order = _stack(positioned, rows, cols)
    phases: PhaseSet | None = None
    if phase_frames is not None:
        stacked = [(volume, sop_order)] + [_stack(frames, rows, cols) for frames in phase_frames[1:]]
        phases = PhaseSet(
            arrays=tuple(item[0] for item in stacked),
            instances=tuple(tuple(item[1]) for item in stacked),
            times=phase_times,
            time_unit=phase_unit,
            ordered_by=ordered_by,
        )

    geometry = VolumeGeometry(
        frame_of_reference_uid=str(
            getattr(positioned[0][2], "FrameOfReferenceUID", "")
            or series.frame_of_reference_uid
            or ""
        ),
        rows=rows,
        cols=cols,
        slices=k,
        row_spacing_mm=row_spacing,
        col_spacing_mm=col_spacing,
        slice_spacing_mm=slice_spacing,
        orientation=orientation,  # type: ignore[arg-type]
        origin=origin,  # type: ignore[arg-type]
    )
    if not geometry.frame_of_reference_uid:
        raise IngestError("missing FrameOfReferenceUID; cannot place findings in patient space")

    return Volume(
        array=volume,
        geometry=geometry,
        instances=tuple(sop_order),
        series=series,
        warnings=warnings,
        phases=phases,
    )


def _stack(frames: list[tuple], rows: int, cols: int) -> tuple[np.ndarray, list[str]]:
    """Stack position-sorted frames into a ``(k, j, i)`` float32 volume."""
    volume = np.empty((len(frames), rows, cols), dtype=np.float32)
    sop_order: list[str] = []
    for idx, (_, sop_uid, ds, f_idx, _, pre_slice) in enumerate(frames):
        pixels = pre_slice if pre_slice is not None else ds.pixel_array.astype(np.float32)
        slope = float(
            _fg_attr(ds, "PixelValueTransformationSequence", "RescaleSlope", f_idx) or 1.0
        )
        intercept = float(
            _fg_attr(ds, "PixelValueTransformationSequence", "RescaleIntercept", f_idx) or 0.0
        )
        volume[idx] = pixels * slope + intercept
        sop_order.append(sop_uid)
    return volume, sop_order


#: Two frames closer than this along the slice normal are the same position.
_SAME_POSITION_MM = 0.01

#: How a 4D series is ordered in time, first usable tag wins: (keyword, unit of its clock).
_PHASE_TAGS: tuple[tuple[str, str | None], ...] = (
    ("TemporalPositionIdentifier", None),
    ("TriggerTime", "ms"),
    ("AcquisitionNumber", None),
    ("AcquisitionTime", "s"),
    ("ContentTime", "s"),
)


def _position_groups(positioned: list[tuple]) -> list[list[tuple]]:
    """Frames sorted along the normal, grouped by slice position."""
    groups: list[list[tuple]] = [[positioned[0]]]
    for item in positioned[1:]:
        if abs(item[0] - groups[-1][-1][0]) <= _SAME_POSITION_MM:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _clock_seconds(raw: object) -> float | None:
    """DICOM TM ``HHMMSS.ffffff`` (trailing parts optional) as seconds since midnight."""
    text = str(raw).strip()
    if len(text) < 2 or not text[:2].isdigit():
        return None
    try:
        hours = float(text[0:2])
        minutes = float(text[2:4] or 0)
        seconds = float(text[4:] or 0)
    except ValueError:
        return None
    return hours * 3600 + minutes * 60 + seconds


def _date_ordinal(raw: object) -> int:
    """Days since year 1 of a DICOM date (``YYYYMMDD``), 0 when it is missing or unreadable."""
    text = str(raw or "").strip()
    try:
        return date(int(text[0:4]), int(text[4:6]), int(text[6:8])).toordinal()
    except ValueError:
        return 0


#: Where an Enhanced multi-frame instance keeps a per-frame time tag, when the
#: top-level dataset (a classic one-frame instance) does not carry it.
_PER_FRAME_TAGS = {
    "TemporalPositionIdentifier": ("FrameContentSequence", "TemporalPositionIndex"),
    "AcquisitionTime": ("FrameContentSequence", "FrameAcquisitionDateTime"),
}


def _phase_value(ds: Dataset, keyword: str, frame: int = 0) -> float | None:
    raw = getattr(ds, keyword, None)
    if raw is None and keyword in _PER_FRAME_TAGS:
        raw = _fg_attr(ds, *_PER_FRAME_TAGS[keyword], frame)
    if raw is None or str(raw).strip() == "":
        return None
    if keyword in ("AcquisitionTime", "ContentTime"):
        text = str(raw).strip()
        if len(text) >= 14 and text[:14].isdigit():  # a DateTime: YYYYMMDDHHMMSS.ffffff
            date_text, text = text[:8], text[8:]
        else:
            date_text = getattr(ds, keyword.replace("Time", "Date"), None)
        seconds = _clock_seconds(text)
        # The date keeps a run that crosses midnight in order (23:59 then 00:01 next day).
        return seconds if seconds is None else seconds + 86400 * _date_ordinal(date_text)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _order_phases(
    groups: list[list[tuple]],
) -> tuple[list[list[tuple]], tuple[float | None, ...], str | None, str]:
    """Split position groups into phases, ordered by the first tag that tells them apart.

    Returns the frames of each phase (one frame per position, position-sorted), the
    time of each phase relative to the first and its unit (``None`` when no clock tag
    is complete), and the name of the ordering tag. When no tag separates the frames the file order is used and
    ``ordered_by`` says so: the order is then unverified.
    """
    count = len(groups[0])
    for keyword, unit in _PHASE_TAGS:
        values = [[_phase_value(item[2], keyword, item[3]) for item in group] for group in groups]
        if any(None in row or len(set(row)) != count for row in values):
            continue
        # An identifier names a time point, so every position must hold the same ones:
        # sorting each position on its own would stack {1, 2} with {2, 3} into volumes
        # that mix time points. (A clock may differ between slices of one phase.)
        if unit is None and len({tuple(sorted(row)) for row in values}) != 1:
            continue
        ranked = [
            [group[n] for n in sorted(range(count), key=row.__getitem__)]
            for group, row in zip(groups, values, strict=True)
        ]
        phases = [[group[t] for group in ranked] for t in range(count)]
        return (phases, *_phase_times(phases), keyword)
    phases = [[group[t] for group in groups] for t in range(count)]
    return (phases, *_phase_times(phases), "instance_order")


def _phase_times(phases: list[list[tuple]]) -> tuple[tuple[float | None, ...], str | None]:
    """Offset of each phase from the first, from the first clock tag every frame has."""
    for keyword, unit in _PHASE_TAGS:
        if unit is None:
            continue
        means = []
        for phase in phases:
            values = [_phase_value(frame[2], keyword, frame[3]) for frame in phase]
            if None in values:
                break
            means.append(float(np.mean(values)))
        else:
            if all(b > a for a, b in zip(means, means[1:], strict=False)):
                return tuple(v - means[0] for v in means), unit
    return (None,) * len(phases), None


_FRONTAL_VIEWS = ("PA", "AP")


def load_projection(source: StudySource, series: SeriesMeta) -> Volume:
    """Load a planar radiograph as a one-slice array with *image-space* geometry.

    A CR/DX image has no ImagePositionPatient and usually no FrameOfReferenceUID,
    so the strict 3-D checks in :func:`load_series` do not apply and must not be
    loosened for it. Instead the geometry is declared synthetic: a frame of
    reference derived from the SOP instance, identity orientation, zero origin.
    Nothing here pretends to know where the image sits in the patient.
    """
    uids = _instance_uids(source, series)
    if not uids:
        raise IngestError(f"series {series.series_uid} has no instances")
    datasets = [(uid, source.read_instance(series.series_uid, uid)) for uid in uids]
    # ponytail: one view per series (frontal preferred); lateral/other views are
    # skipped with a warning. Per-view volumes if a head needs the lateral.
    datasets.sort(key=lambda item: 0 if str(getattr(item[1], "ViewPosition", "")).upper() in _FRONTAL_VIEWS else 1)
    sop_uid, ds = datasets[0]
    warnings: list[str] = []
    if len(datasets) > 1:
        warnings.append(f"series has {len(datasets)} images; only the first (frontal preferred) was loaded")

    pixels = ds.pixel_array.astype(np.float32)
    if pixels.ndim != 2:
        raise IngestError(f"radiograph {sop_uid} is not a single 2-D image (shape {pixels.shape})")
    pixels = pixels * float(getattr(ds, "RescaleSlope", 1.0) or 1.0) + float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        pixels = float(pixels.max()) + float(pixels.min()) - pixels  # make "brighter = denser" uniform
        warnings.append("MONOCHROME1 image inverted to MONOCHROME2 convention")

    spacing = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
    if spacing is not None and len(spacing) == 2:
        row_spacing, col_spacing = float(spacing[0]), float(spacing[1])
    else:
        row_spacing = col_spacing = 1.0
        warnings.append("no PixelSpacing/ImagerPixelSpacing: sizes are in pixels, not millimetres")
    if not getattr(ds, "PixelSpacing", None) and getattr(ds, "ImagerPixelSpacing", None):
        warnings.append("ImagerPixelSpacing is detector-plane spacing: sizes are not magnification-corrected")

    rows, cols = pixels.shape
    geometry = VolumeGeometry(
        frame_of_reference_uid=f"radion.projection.{sop_uid}",
        rows=rows,
        cols=cols,
        slices=1,
        row_spacing_mm=row_spacing,
        col_spacing_mm=col_spacing,
        slice_spacing_mm=1.0,
        orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin=(0.0, 0.0, 0.0),
    )
    return Volume(
        array=pixels[np.newaxis],
        geometry=geometry,
        instances=(sop_uid,),
        series=series,
        warnings=warnings,
        projection=True,
    )


def _instance_uids(source: StudySource, series: SeriesMeta) -> list[str]:
    if isinstance(source, DirectorySource):
        return list(source._index[series.series_uid].keys())
    if isinstance(source, DicomwebSource):
        return source._instances(series.series_uid)
    raise IngestError(f"unsupported source {type(source).__name__}")


def load_study(source: StudySource, *, max_series: int = 40) -> StudyBundle:
    metas: list[SeriesMeta] = []
    over_cap: list[SeriesMeta] = []
    images = 0
    for meta in source.series_meta():
        # The cap is on image series. SEG and SR series (Radion's own exports
        # come back from the archive as one series per segment) are never read,
        # so they must not push a study over it and have it refused.
        if meta.modality not in (Modality.SEG, Modality.SR):
            images += 1
            if images > max_series:
                over_cap.append(meta)
                continue
        metas.append(meta)
    volumes: dict[str, Volume] = {}
    warnings: list[str] = []
    dropped: list[str] = list(getattr(source, "problems", ()) or ())
    for meta in over_cap:
        dropped.append(
            f"series {meta.series_uid} ({meta.description or meta.modality.value}) not read: "
            f"past the {max_series}-series limit"
        )
    for meta in metas:
        if meta.modality is Modality.SEG or meta.modality is Modality.SR:
            warnings.append(f"skipped non-source series {meta.series_uid} ({meta.modality.value})")
            continue
        if not meta.is_volumetric and not meta.is_projection:
            warnings.append(
                f"skipped non-volumetric series {meta.series_uid} ({meta.description or meta.modality.value})"
            )
            continue
        try:
            volumes[meta.series_uid] = load_series(source, meta)
        except IngestError as exc:
            warnings.append(f"series {meta.series_uid} not loaded: {exc}")

    study_date = None
    study_description = None
    if isinstance(source, DirectorySource):
        head = source.study_header()
        study_date = _parse_ds_date(getattr(head, "StudyDate", None))
        study_description = str(getattr(head, "StudyDescription", "") or "") or None
    elif isinstance(source, DicomwebSource):
        # Ask for *this* study and check the answer is this study: an archive
        # that ignores the filter must not lend another study's date and
        # description to this one.
        studies = source.client.query_studies(limit=1, study_uid=source.study_uid)
        match = next(
            (
                item
                for item in studies
                if str(dicom_json_value(item, "0020000D") or "") == source.study_uid
            ),
            None,
        )
        if match is not None:
            raw = dicom_json_value(match, "00080020")  # StudyDate
            study_date = _parse_ds_date(raw)
            description = dicom_json_value(match, "00081030")  # StudyDescription
            study_description = str(description) if description else None
        else:
            warnings.append("archive returned no study-level metadata for this study uid")

    return StudyBundle(
        study_uid=source.study_uid,
        study_date=study_date,
        study_description=study_description,
        series=tuple(metas),
        volumes=volumes,
        warnings=warnings,
        dropped=dropped,
    )


def _parse_ds_date(raw: object) -> date | None:
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw)[:8], "%Y%m%d").date()
    except ValueError:
        return None
