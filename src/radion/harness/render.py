"""Render a view for an agent: a PNG it can look at, with the mapping back.

The agent never receives raw pixels without geometry. Every view carries the
exact patient-space box it came from, the source SOP instance, the window and
spacing, and a content digest, so a sentence written from the view can be traced
back to what was on screen.

The scale bar is drawn by this service, not by the agent. Pixels are never the
unit of a clinical claim.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import weakref
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, model_validator

from radion.domain.geometry import PatientPoint
from radion.harness.target import HarnessError, HarnessTarget

# CT display presets (level, width) in Hounsfield units.
WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "lung": (-600.0, 1500.0),
    "soft_tissue": (40.0, 400.0),
    "mediastinum": (50.0, 350.0),
    "bone": (400.0, 1800.0),
    "brain": (40.0, 80.0),
    "abdomen": (50.0, 350.0),
}


class ViewRequest(BaseModel):
    """What to render. ``crop`` is a box in *patient* millimetres on one slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slice_index: int | None = Field(
        default=None, description="0-based slice; defaults to the middle (0 for a projection)"
    )
    window: str = Field(default="auto", description="preset name, 'auto', or 'c:w'")
    center_mm: tuple[float, float, float] | None = None
    size_mm: tuple[float, float] | None = Field(
        default=None, description="(width along rows, height along columns) in mm"
    )
    out_size: int = Field(default=512, ge=64, le=1536)
    scale_bar: bool = True
    plane: str = Field(
        default="axial",
        description="axial | coronal | sagittal | oblique (needs oblique_*) | mpr (all three)",
    )
    position_mm: float | None = Field(
        default=None, description="position of the plane along its normal, patient mm"
    )
    oblique_origin_mm: tuple[float, float, float] | None = None
    oblique_normal: tuple[float, float, float] | None = None
    oblique_points_mm: tuple[
        tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
    ] | None = None
    slab_mode: str | None = Field(default=None, description="mip | minip | mean")
    slab_thickness_mm: float | None = None
    montage_start: int | None = None
    montage_stop: int | None = None
    montage_count: int | None = Field(default=None, ge=1, le=16)
    grid_mm: float | None = Field(default=None, gt=0)
    marks_mm: tuple[tuple[float, float, float], ...] = ()
    point_mm: tuple[float, float, float] | None = Field(
        default=None,
        description="plane 'mpr' only: the patient point the three planes cross; default the centre",
    )
    phase: int | None = Field(
        default=None, ge=0, description="0-based time point of a 4D series; default the first"
    )

    @model_validator(mode="after")
    def _crop_is_complete(self) -> ViewRequest:
        if (self.center_mm is None) != (self.size_mm is None):
            raise ValueError("center_mm and size_mm must be given together, or both omitted")
        if self.size_mm is not None and (self.size_mm[0] <= 0 or self.size_mm[1] <= 0):
            raise ValueError("size_mm must be positive")
        if self.window not in ("auto", *WINDOW_PRESETS) and ":" not in self.window:
            raise ValueError(f"unknown window {self.window!r}; use 'auto', a preset, or 'c:w'")
        if self.plane not in ("axial", "coronal", "sagittal", "oblique", "mpr"):
            raise ValueError(f"unknown plane {self.plane!r}")
        if self.plane == "mpr" and (
            self.slab_mode or self.montage_count is not None or self.center_mm is not None
        ):
            raise ValueError(
                "plane 'mpr' takes point_mm; it cannot be combined with a slab, a montage or a crop"
            )
        if self.plane == "oblique" and self.oblique_points_mm is None and (
            self.oblique_origin_mm is None or self.oblique_normal is None
        ):
            raise ValueError(
                "an oblique plane needs oblique_points_mm or oblique_origin_mm+oblique_normal"
            )
        if self.slab_mode is not None:
            if self.slab_mode not in ("mip", "minip", "mean"):
                raise ValueError(f"unknown slab mode {self.slab_mode!r}")
            if self.slab_thickness_mm is None or self.slab_thickness_mm <= 0:
                raise ValueError("a slab needs a positive slab_thickness_mm")
        if (self.montage_count is None) != (self.montage_start is None):
            raise ValueError("a montage needs montage_start and montage_count together")
        return self

    @property
    def oblique(self) -> bool:
        return self.plane == "oblique"


class ViewDescriptor(BaseModel):
    """Everything needed to interpret, reproduce and cite a rendered view."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    view_id: str
    study_uid: str
    series_uid: str
    sop_instance_uid: str
    frame_of_reference_uid: str
    slice_index: int
    projection: bool
    voxel_window: tuple[int, int, int, int] = Field(
        description="(i0, i1, j0, j1) inclusive, 0-based"
    )
    bbox_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    spacing_mm: tuple[float, float, float] = Field(description="(row, column, slice)")
    rows: int
    cols: int
    width_px: int
    height_px: int
    window: dict = Field(description="mode/preset/center/width actually applied")
    scale_bar_mm: float | None = None
    spacing_known: bool = Field(
        default=True, description="false when no pixel spacing was found; sizes are then in pixels"
    )
    overlay: bool = False
    overlay_artifact_id: str | None = None
    overlay_label: str | None = None
    pixel_digest: str = Field(description="sha256 of the PNG bytes")
    artifact: str = Field(description="path relative to the harness views directory")
    # -- reformats and aids (T1) ------------------------------------------
    phase: int = Field(default=0, description="the time point shown, 0 for a single-phase series")
    n_phases: int = Field(default=1, description="how many time points the series has")
    plane: str = "axial"
    normal: tuple[float, float, float] | None = Field(
        default=None, description="the plane's normal in patient space"
    )
    oblique: bool = False
    interpolation: str | None = Field(
        default=None, description="the reformat interpolation actually used, or null"
    )
    slab: dict | None = Field(
        default=None, description="{mode, thickness_mm, slices_used, from_slice, to_slice}"
    )
    tiles: tuple[dict, ...] = Field(
        default=(),
        description=(
            "montage: [{index, slice_index}]; mpr: [{index, plane, view_id, slice_index, "
            "artifact, crosshair_pixel: {row, column}, x_offset}] where each tile is itself a view"
        ),
    )
    crosshair_mm: tuple[float, float, float] | None = Field(
        default=None, description="plane 'mpr': the patient point the three planes cross"
    )
    marks: tuple[dict, ...] = Field(
        default=(), description="numbered marks: [{mark_id, label, point_mm, pixel}]"
    )
    grid: dict | None = Field(default=None, description="{origin_mm, step_mm, labels}")
    patient_point_at: dict | None = Field(
        default=None,
        description=(
            "the affine that turns a pixel of this PNG into patient mm: "
            "{pixel_origin: {x, y}, step_mm: {row, column}}"
        ),
    )

    @property
    def tile_count(self) -> int:
        return len(self.tiles)


def _resolve_slice(target: HarnessTarget, requested: int | None) -> int:
    slices = target.array.shape[0]
    if requested is None:
        return 0 if target.projection else slices // 2
    if not 0 <= requested < slices:
        raise HarnessError(f"slice {requested} out of range for {slices} slice(s)")
    return requested


def _voxel_window(
    target: HarnessTarget, slice_index: int, request: ViewRequest
) -> tuple[int, int, int, int]:
    """In-plane inclusive (i0, i1, j0, j1) for the requested patient-space crop."""
    geometry = target.geometry
    rows, cols = target.array.shape[1], target.array.shape[2]
    if request.center_mm is None or request.size_mm is None:
        return 0, cols - 1, 0, rows - 1

    norm, rc, cc = geometry.normal, geometry.row_cosine, geometry.col_cosine
    so = tuple(
        geometry.origin[axis] + slice_index * geometry.slice_spacing_mm * norm[axis]
        for axis in range(3)
    )
    delta = tuple(request.center_mm[axis] - so[axis] for axis in range(3))
    off_plane = sum(a * b for a, b in zip(delta, norm, strict=True))
    if abs(off_plane) > geometry.slice_spacing_mm / 2 + 1e-6:
        raise HarnessError(
            f"center_mm is {off_plane:.2f} mm off slice {slice_index}; "
            "give a center on the slice you want to render"
        )
    u = sum(a * b for a, b in zip(delta, rc, strict=True))
    v = sum(a * b for a, b in zip(delta, cc, strict=True))
    i_center, j_center = u / geometry.col_spacing_mm, v / geometry.row_spacing_mm
    half_i = (request.size_mm[0] / 2) / geometry.col_spacing_mm
    half_j = (request.size_mm[1] / 2) / geometry.row_spacing_mm

    i0 = max(0, math.floor(i_center - half_i))
    i1 = min(cols - 1, math.ceil(i_center + half_i))
    j0 = max(0, math.floor(j_center - half_j))
    j1 = min(rows - 1, math.ceil(j_center + half_j))
    if i0 > i1 or j0 > j1:
        raise HarnessError("the requested crop does not intersect the slice")
    return i0, i1, j0, j1


_SERIES_WINDOWS: dict[int, tuple[float, float]] = {}  # by id(PhaseSet); dropped when it dies


def _series_percentiles(phases) -> tuple[float, float]:  # noqa: ANN001
    """1st and 99th percentile over all phases, computed once per phase set."""
    cached = _SERIES_WINDOWS.get(id(phases))
    if cached is not None:
        return cached
    sample = np.concatenate([np.asarray(a)[::2, ::2, ::2].ravel() for a in phases.arrays])
    lo, hi = (float(v) for v in np.percentile(sample, (1.0, 99.0)))
    if hi <= lo:  # a flat background: fall back to the series range, not one frame's
        lo, hi = float(sample.min()), float(sample.max())
    # Hold the numbers, not the volumes: the entry goes when the phase set is evicted,
    # so this cache never keeps a 4D acquisition in memory.
    _SERIES_WINDOWS[id(phases)] = (lo, hi)
    weakref.finalize(phases, _SERIES_WINDOWS.pop, id(phases), None)
    return lo, hi


def _window_values(
    target: HarnessTarget, patch: np.ndarray, window: str
) -> tuple[dict, np.ndarray]:
    """Return the applied window and an 8-bit image of the patch."""
    if window == "auto":
        if target.phases is not None:
            # One window across every time point: enhancement must read as a change in
            # brightness, not be rescaled away frame by frame.
            lo, hi = _series_percentiles(target.phases)
        else:
            lo, hi = (float(v) for v in np.percentile(patch, (1.0, 99.0)))
        if hi <= lo:
            lo, hi = float(patch.min()), float(patch.max())
        width = max(hi - lo, 1.0)
        center = (lo + hi) / 2
        applied = {"mode": "auto", "center": center, "width": width}
    elif window in WINDOW_PRESETS:
        center, width = WINDOW_PRESETS[window]
        applied = {"mode": "preset", "preset": window, "center": center, "width": width}
    else:
        head, _, tail = window.partition(":")
        center, width = float(head), float(tail)
        if width <= 0:
            raise HarnessError(f"window width must be positive, got {width}")
        applied = {"mode": "explicit", "center": center, "width": width}

    low = center - width / 2
    scaled = np.clip((patch - low) / width, 0.0, 1.0) * 255.0
    return applied, scaled.astype(np.uint8)


def _nice_length_mm(target_mm: float) -> float:
    """Largest 1/2/5 x 10^n that does not exceed the target."""
    if target_mm <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(target_mm))
    for step in (5.0, 2.0, 1.0):
        if step * magnitude <= target_mm:
            return step * magnitude
    return magnitude


def _draw_scale_bar(image: Image.Image, mm_per_px: float, width_mm: float) -> float:
    """Draw a bar of ~20% of the crop width; return its length in mm."""
    bar_mm = _nice_length_mm(width_mm * 0.2)
    bar_px = max(2, int(round(bar_mm / mm_per_px)))
    bar_px = min(bar_px, image.width - 16)
    x0, y0 = 8, image.height - 14
    draw = ImageDraw.Draw(image)
    draw.rectangle([x0 - 2, y0 - 2, x0 + bar_px + 2, y0 + 6], fill=0)
    draw.rectangle([x0, y0, x0 + bar_px, y0 + 4], fill=255)
    try:
        font = ImageFont.load_default(size=12)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    label = f"{bar_mm:g} mm"
    draw.text((x0, y0 - 14), label, fill=255, stroke_width=2, stroke_fill=0, font=font)
    return float(bar_mm)


def _draw_marks(
    image: Image.Image,
    marks: list[dict],
    *,
    offset_rows: int = 0,
) -> None:
    """Number the marks on the image. The label is the id the agent answers with."""
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    for mark in marks:
        row, column = mark["_pixel"]
        x = float(column)
        y = float(row - offset_rows)
        if not (0 <= x < image.width and 0 <= y < image.height):
            continue
        draw.line([(x - 6, y), (x + 6, y)], fill=255, width=1)
        draw.line([(x, y - 6), (x, y + 6)], fill=255, width=1)
        draw.text(
            (x + 7, y - 12), f"{mark['label']}", fill=255, stroke_width=2, stroke_fill=0, font=font
        )


def _draw_grid(
    image: Image.Image,
    *,
    step_mm: float,
    mm_per_px: float,
    origin_px: tuple[float, float],
) -> dict:
    """A labelled millimetre grid, so a location can be named by cell."""
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=11)
    except TypeError:
        font = ImageFont.load_default()
    step_px = step_mm / mm_per_px
    if step_px < 12:
        # Too dense to read: coarsen rather than draw ink over the anatomy.
        step_mm *= 2
        step_px = step_mm / mm_per_px
    labels: list[str] = []
    row = 0
    y = origin_px[0]
    while y < image.height:
        draw.line([(0, y), (image.width, y)], fill=90, width=1)
        y += step_px
        row += 1
    column = 0
    x = origin_px[1]
    while x < image.width:
        draw.line([(x, 0), (x, image.height)], fill=90, width=1)
        x += step_px
        column += 1
    # Column letters along the top, row numbers down the left.
    x = origin_px[1]
    index = 0
    while x < image.width and index < 26:
        draw.text((x + 2, 2), chr(ord("A") + index), fill=255, stroke_width=2, stroke_fill=0, font=font)
        labels.append(chr(ord("A") + index))
        x += step_px
        index += 1
    y = origin_px[0]
    index = 0
    while y < image.height and index < 99:
        draw.text((2, y + 1), str(index + 1), fill=255, stroke_width=2, stroke_fill=0, font=font)
        y += step_px
        index += 1
    return {"step_mm": step_mm, "columns": labels}


def _compose(pixels: np.ndarray, overlay_patch: np.ndarray | None) -> Image.Image:
    """Grey or grey-with-a-red-tint, as an 8-bit image."""
    if overlay_patch is not None and overlay_patch.any():
        rgb = np.repeat(pixels[..., None], 3, axis=2).astype(np.float32)
        colour = np.array([255.0, 45.0, 45.0], dtype=np.float32)
        rgb[overlay_patch] = 0.55 * rgb[overlay_patch] + 0.45 * colour
        return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    return Image.fromarray(pixels, mode="L")


def _safe_instance(target: HarnessTarget, slice_index: int) -> str:
    try:
        return target.sop_instance_uid(slice_index)
    except HarnessError:
        return target.sop_instance_uid(0)


def _axial_slab(
    target: HarnessTarget, slice_index: int, request: ViewRequest
) -> tuple[dict, np.ndarray]:
    """MIP / MinIP / mean over a slab of the *acquired* slices (axial only)."""
    thickness = float(request.slab_thickness_mm or 0.0)
    spacing = target.geometry.slice_spacing_mm
    half = max(1, int(round(thickness / (2 * spacing))))
    k0 = max(0, slice_index - half)
    k1 = min(target.array.shape[0] - 1, slice_index + half)
    stack = np.asarray(target.array[k0 : k1 + 1], dtype=np.float32)
    if request.slab_mode == "mip":
        patch = stack.max(axis=0)
    elif request.slab_mode == "minip":
        patch = stack.min(axis=0)
    else:
        patch = stack.mean(axis=0)
    applied = {
        "mode": str(request.slab_mode),
        "thickness_mm": round((k1 - k0 + 1) * spacing, 3),
        "requested_thickness_mm": thickness,
        "slices_used": int(k1 - k0 + 1),
        "from_slice": int(k0),
        "to_slice": int(k1),
    }
    return applied, patch


def _render_montage(
    target: HarnessTarget, request: ViewRequest, out_dir: Path
) -> tuple[Image.Image, int, list[dict]]:
    """N evenly spaced slices in one numbered image: the substitute for scrolling."""
    from radion.harness import reformat

    indices = reformat.montage_slices(target, request)
    count = len(indices)
    columns = int(math.ceil(math.sqrt(count)))
    rows = int(math.ceil(count / columns))
    tile = max(96, int(request.out_size / columns))
    canvas = Image.new("L", (columns * tile, rows * tile), 0)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    tiles: list[dict] = []
    for index, slice_index in enumerate(indices):
        patch = np.asarray(target.array[slice_index], dtype=np.float32)
        _, pixels = _window_values(target, patch, request.window)
        thumb = Image.fromarray(pixels, mode="L").resize(
            (tile, tile), Image.Resampling.BILINEAR
        )
        row, column = divmod(index, columns)
        canvas.paste(thumb, (column * tile, row * tile))
        label = f"t{index + 1} s{slice_index}"
        draw.rectangle(
            [column * tile, row * tile, column * tile + 8 * len(label) + 6, row * tile + 17], fill=0
        )
        draw.text(
            (column * tile + 3, row * tile + 2),
            label,
            fill=255,
            stroke_width=1,
            stroke_fill=0,
            font=font,
        )
        tiles.append({"index": index + 1, "slice_index": int(slice_index)})
    return canvas, int(indices[0]), tiles


_CROSSHAIR = (255, 214, 0)
_CROSSHAIR_GAP_PX = 4


def _view_id(digest: str, phase: int, n_phases: int) -> str:
    """Pixels name a view, except in a 4D series where two time points can print the same
    bytes: the phase then joins the identity, so one never overwrites the other's record."""
    if n_phases <= 1:
        return f"view_{digest[:16]}"
    return f"view_{hashlib.sha256(f'{digest}|phase{phase}'.encode()).hexdigest()[:16]}"


def _tile_view(plane: str, view: ViewDescriptor) -> ViewDescriptor:
    """The tile's descriptor under an id that depends on the plane as well as the pixels."""
    identity = f"{view.pixel_digest}|{plane}|{view.normal}|{view.slice_index}|{view.phase}"
    return view.model_copy(
        update={"view_id": f"view_{hashlib.sha256(identity.encode()).hexdigest()[:16]}"}
    )


def _render_mpr(
    target: HarnessTarget,
    request: ViewRequest,
    out_dir: Path,
    overlay_mask: np.ndarray | None,
    overlay_artifact_id: str,
    overlay_label: str,
) -> ViewDescriptor:
    """Axial, coronal and sagittal through one point, side by side, crosshair on each.

    Every tile is a complete view of its own (rendered, written and described like
    any other), so a measurement can be made on a tile by its ``view_id``. The
    composite only places them next to each other and draws the shared crosshair.
    """
    from radion.harness import reformat

    if target.projection:
        raise HarnessError(
            "a radiograph is a projection: it has one slice, so there are no planes to cross"
        )
    geometry = target.geometry
    if request.point_mm is not None:
        point = request.point_mm
    else:
        point = geometry.voxel_to_patient(
            (geometry.cols - 1) / 2.0, (geometry.rows - 1) / 2.0, (geometry.slices - 1) / 2.0
        ).as_tuple()
    i, j, k = _index_along(geometry, point)
    if not (
        -0.5 <= i <= geometry.cols - 0.5
        and -0.5 <= j <= geometry.rows - 0.5
        and -0.5 <= k <= geometry.slices - 0.5
    ):
        raise HarnessError(f"point_mm {tuple(point)} is outside the volume")
    tile_size = max(64, request.out_size // 2)
    shared = {
        "window": request.window,
        "out_size": tile_size,
        "marks_mm": (point,),
        "scale_bar": False,
    }
    views: list[tuple[str, ViewDescriptor]] = []
    for plane in ("axial", "coronal", "sagittal"):
        if plane == "axial":
            sub = ViewRequest(slice_index=int(round(max(0.0, min(geometry.slices - 1.0, k)))), **shared)
        else:
            normal = reformat.plane_normal(target, ViewRequest(plane=plane))
            sub = ViewRequest(
                plane=plane,
                center_mm=point,
                size_mm=reformat.default_size_mm(target, normal),
                **shared,
            )
        views.append(
            (plane, render(target, sub, out_dir, overlay_mask=overlay_mask,
                           overlay_artifact_id=overlay_artifact_id, overlay_label=overlay_label))
        )

    # Two planes can render byte-identical PNGs (a symmetric volume): the id of a tile
    # therefore includes its plane, so each tile stays its own view.
    views = [(plane, _tile_view(plane, view)) for plane, view in views]
    images = [Image.open(out_dir / view.artifact).convert("RGB") for _, view in views]
    gap = 6
    height = max(image.height for image in images)
    canvas = Image.new("RGB", (sum(im.width for im in images) + gap * 2, height), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    tiles: list[dict] = []
    x_offset = 0
    for index, ((plane, view), image) in enumerate(zip(views, images, strict=True)):
        mark = view.marks[0]["pixel"]
        col, row = int(round(mark["column"])), int(round(mark["row"]))
        y_offset = (height - image.height) // 2
        canvas.paste(image, (x_offset, y_offset))
        cx, cy = x_offset + col, y_offset + row
        for a, b in (
            ((x_offset, cy), (cx - _CROSSHAIR_GAP_PX, cy)),
            ((cx + _CROSSHAIR_GAP_PX, cy), (x_offset + image.width - 1, cy)),
            ((cx, y_offset), (cx, cy - _CROSSHAIR_GAP_PX)),
            ((cx, cy + _CROSSHAIR_GAP_PX), (cx, y_offset + image.height - 1)),
        ):
            draw.line([a, b], fill=_CROSSHAIR, width=1)
        tiles.append(
            {
                "index": index,
                "plane": plane,
                "view_id": view.view_id,
                "artifact": view.artifact,
                "descriptor": view.model_dump(mode="json"),
                "slice_index": view.slice_index,
                "crosshair_pixel": {"row": cy, "column": cx},
                "x_offset": x_offset,
            }
        )
        x_offset += image.width + gap

    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG", optimize=False)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{digest}.png").write_bytes(payload)
    descriptor = views[0][1].model_copy(
        update={
            "view_id": _view_id(digest, target.phase, target.n_phases),
            "plane": "mpr",
            "normal": None,
            "interpolation": "trilinear",
            "width_px": canvas.width,
            "height_px": canvas.height,
            "pixel_digest": f"sha256:{digest}",
            "artifact": f"{digest}.png",
            "scale_bar_mm": None,
            "marks": (),
            "grid": None,
            "patient_point_at": None,
            "tiles": tuple(tiles),
            "crosshair_mm": tuple(float(v) for v in point),
        }
    )
    (out_dir / f"{digest}.json").write_text(
        json.dumps(descriptor.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
    return descriptor


def render(
    target: HarnessTarget,
    request: ViewRequest,
    out_dir: Path,
    *,
    overlay_mask: np.ndarray | None = None,
    overlay_artifact_id: str = "",
    overlay_label: str = "",
) -> ViewDescriptor:
    """Render one view and write the PNG plus its descriptor beside it.

    ``overlay_mask`` is a boolean volume; the slice under the crop is tinted so
    an agent can see the segmentation it is about to cite. A montage returns one
    image with numbered tiles; its descriptor carries every tile's slice index.
    """
    from radion.harness import reformat

    target = target.at_phase(request.phase)
    if request.plane == "mpr":
        return _render_mpr(target, request, out_dir, overlay_mask, overlay_artifact_id, overlay_label)
    marks: list[dict] = []
    grid: dict | None = None
    slab: dict | None = None
    tiles: list[dict] = []
    normal: tuple[float, float, float] | None = None
    interpolation: str | None = None
    geometry = target.geometry

    if request.plane != "axial" and target.projection:
        raise HarnessError(
            "a radiograph is a projection: it has one slice, so there is no coronal "
            "or sagittal reformat out of it"
        )

    reformat_affine: dict | None = None
    if request.plane == "axial":
        slice_index = _resolve_slice(target, request.slice_index)
        if request.montage_count is not None:
            image, slice_index, tiles = _render_montage(target, request, out_dir)
            i0, i1 = 0, target.array.shape[2] - 1
            j0, j1 = 0, target.array.shape[1] - 1
            applied = {"mode": "montage"}
            crop_width_mm = target.array.shape[2] * geometry.col_spacing_mm
        else:
            i0, i1, j0, j1 = _voxel_window(target, slice_index, request)
            if request.slab_mode:
                slab, patch = _axial_slab(target, slice_index, request)
                applied = {"mode": "slab", **slab}
            else:
                patch = np.asarray(
                    target.array[slice_index, j0 : j1 + 1, i0 : i1 + 1], dtype=np.float32
                )
                applied, _ = _window_values(target, patch, request.window)
            _, pixels = _window_values(target, patch, request.window)
            overlay_patch = None
            if overlay_mask is not None:
                overlay_array = np.asarray(overlay_mask, dtype=bool)
                if overlay_array.shape != target.array.shape:
                    raise HarnessError(
                        f"overlay shape {overlay_array.shape} does not match the volume "
                        f"{target.array.shape}"
                    )
                overlay_patch = overlay_array[slice_index, j0 : j1 + 1, i0 : i1 + 1]
            image = _compose(pixels, overlay_patch)
            crop_width_mm = (i1 - i0 + 1) * geometry.col_spacing_mm
        plane_center_mm = geometry.voxel_to_patient(
            (i0 + i1) / 2.0, (j0 + j1) / 2.0, float(slice_index)
        ).as_tuple()
    else:
        normal = reformat.plane_normal(target, request)
        center_mm = reformat.plane_position_mm(target, request)
        u, v = reformat._inplane_axes(target, normal)
        size_mm = request.size_mm or reformat.default_size_mm(target, normal)
        slab_arg = (
            (str(request.slab_mode), float(request.slab_thickness_mm or 0.0))
            if request.slab_mode
            else None
        )
        patch, _inside, applied_raw, step = reformat._volume_samples(
            target,
            normal=normal,
            u=u,
            v=v,
            center_mm=center_mm,
            size_mm=size_mm,
            out_size=request.out_size,
            slab=slab_arg,
        )
        reformat_affine = applied_raw.get("affine")
        applied = {key: value for key, value in applied_raw.items() if key != "affine"}
        if slab_arg is not None:
            slab = {key: value for key, value in applied.items()}
        _, pixels = _window_values(target, patch, request.window)
        image = _compose(pixels, None)
        crop_width_mm = patch.shape[1] * step
        interpolation = "trilinear"
        slice_index = int(round(_index_along(geometry, center_mm)[2]))
        slice_index = max(0, min(geometry.slices - 1, slice_index))
        i0 = i1 = j0 = j1 = 0
        plane_center_mm = (center_mm[0], center_mm[1], center_mm[2])

    if max(image.width, image.height) > request.out_size:
        scale = request.out_size / max(image.width, image.height)
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)

    mm_per_px = crop_width_mm / image.width if image.width else 1.0
    crop_height_mm = (j1 - j0 + 1) * geometry.row_spacing_mm if request.plane == "axial" else 0.0
    row_mm_per_px = crop_height_mm / image.height if image.height else mm_per_px

    patient_point_at: dict | None = None
    if reformat_affine is not None:
        patient_point_at = reformat_affine
    elif request.plane == "axial" and not tiles:
        top_left = geometry.voxel_to_patient(float(i0), float(j0), float(slice_index))
        patient_point_at = {
            "pixel_origin": {"x": top_left.x, "y": top_left.y, "z": top_left.z},
            "column_step_mm": [float(mm_per_px * c) for c in geometry.row_cosine],
            "row_step_mm": [float(row_mm_per_px * c) for c in geometry.col_cosine],
        }

    # -- marks and grid ---------------------------------------------------
    for index, point in enumerate(request.marks_mm, start=1):
        row, column = _point_to_pixel(
            target,
            point,
            window=None if (normal is not None or tiles) else (i0, i1, j0, j1),
            plane_center_mm=plane_center_mm,
            normal=normal,
            mm_per_px=mm_per_px,
            width=image.width,
            height=image.height,
        )
        # A mark that falls outside the image, or on another slice, is not a
        # silent zero: an agent answering "mark 2" trusts this mapping, so the
        # descriptor has to say when the mark is not visible here.
        off_slice = None
        if normal is None and not tiles:
            voxel = _index_along(target.geometry, point)
            off_slice = round(float(voxel[2]) - float(slice_index), 3)
        visible = 0 <= row < image.height and 0 <= column < image.width
        marks.append(
            {
                "mark_id": f"mark_{index}",
                "label": str(index),
                "point_mm": list(point),
                "_pixel": (row, column),
                "on_this_view": bool(visible and (off_slice is None or abs(off_slice) < 0.5)),
                "slice_offset": off_slice,
            }
        )
    if marks:
        _draw_marks(image, marks)

    if request.grid_mm:
        grid = _draw_grid(
            image, step_mm=float(request.grid_mm), mm_per_px=mm_per_px, origin_px=(0.0, 0.0)
        )

    bar_mm = None
    if request.scale_bar and not tiles and target.geometry.spacing_known:
        bar_mm = _draw_scale_bar(image, mm_per_px, crop_width_mm)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{digest}.png").write_bytes(payload)

    bbox = geometry.voxel_bbox_to_patient(
        (slice_index, j0, i0), (slice_index, j1, i1)
    )
    spacing_mm = (
        geometry.row_spacing_mm,
        geometry.col_spacing_mm,
        geometry.slice_spacing_mm,
    )
    clean_marks = tuple(
        {
            "mark_id": mark["mark_id"],
            "label": mark["label"],
            "point_mm": mark["point_mm"],
            "pixel": {"row": round(mark["_pixel"][0], 2), "column": round(mark["_pixel"][1], 2)},
            "on_this_view": mark["on_this_view"],
            "slice_offset": mark["slice_offset"],
        }
        for mark in marks
    )
    descriptor = ViewDescriptor(
        view_id=_view_id(digest, target.phase, target.n_phases),
        study_uid=target.study.study_uid,
        series_uid=target.series.series_uid,
        sop_instance_uid=_safe_instance(target, slice_index),
        frame_of_reference_uid=target.geometry.frame_of_reference_uid,
        slice_index=slice_index,
        projection=target.projection,
        voxel_window=(i0, i1, j0, j1),
        bbox_mm=(bbox.min, bbox.max),
        spacing_mm=spacing_mm,
        rows=target.array.shape[1],
        cols=target.array.shape[2],
        width_px=image.width,
        height_px=image.height,
        window=applied,
        scale_bar_mm=bar_mm,
        spacing_known=target.geometry.spacing_known,
        overlay=overlay_mask is not None and bool(np.asarray(overlay_mask).any()),
        overlay_artifact_id=overlay_artifact_id or None,
        overlay_label=overlay_label or None,
        pixel_digest=f"sha256:{digest}",
        artifact=f"{digest}.png",
        phase=target.phase,
        n_phases=target.n_phases,
        plane=request.plane,
        normal=normal,
        oblique=request.plane == "oblique",
        interpolation=interpolation,
        slab=slab,
        tiles=tuple(tiles),
        marks=clean_marks,
        grid=grid,
        patient_point_at=patient_point_at,
    )
    (out_dir / f"{digest}.json").write_text(
        json.dumps(descriptor.model_dump(mode="json"), indent=2, default=str), encoding="utf-8"
    )
    return descriptor


def _index_along(
    geometry, point_mm: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Continuous voxel index of a patient point."""
    return geometry.patient_to_voxel(
        PatientPoint(x=point_mm[0], y=point_mm[1], z=point_mm[2])
    )


def _point_to_pixel(
    target: HarnessTarget,
    point_mm: tuple[float, float, float],
    *,
    window: tuple[int, int, int, int] | None,
    plane_center_mm: tuple[float, float, float] | None,
    normal: tuple[float, float, float] | None,
    mm_per_px: float,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Where a patient point lands on the rendered PNG, in pixels from the top-left.

    Marks must be exact or they are worse than useless: an agent that answers
    "mark 3" is trusting this mapping. Axial views map through the crop window;
    reformats use the same in-plane axes the sampler used.
    """
    if window is not None:
        i0, _i1, j0, _j1 = window
        voxel = _index_along(target.geometry, point_mm)
        row = (voxel[1] - j0) * target.geometry.row_spacing_mm / mm_per_px
        column = (voxel[0] - i0) * target.geometry.col_spacing_mm / mm_per_px
        return float(row), float(column)

    from radion.harness import reformat

    if plane_center_mm is None or normal is None:
        return (0.0, 0.0)
    u, v = reformat._inplane_axes(target, normal)
    return reformat._patient_to_pixel(
        point_mm,
        center_mm=plane_center_mm,
        u=u,
        v=v,
        step_mm=mm_per_px,
        rows=height,
        cols=width,
    )
