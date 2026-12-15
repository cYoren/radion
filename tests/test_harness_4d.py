"""4D series, the probe and the time curve: each against an analytic answer.

The series is a synthetic dynamic contrast MR written as real DICOM: 6 slice
positions x 4 time points, a lesion whose mean follows a known enhancement curve
and a flat background. Nothing is fitted; every expected number is arithmetic on
the constants below.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from radion.config import Settings
from radion.dicom.ingest import DirectorySource, load_study
from radion.harness.quantify import probe, time_curve
from radion.harness.render import ViewDescriptor, ViewRequest, render
from radion.harness.target import HarnessError, load_target
from radion.mcp.session import HarnessSession
from radion.mcp.tools import HarnessTools, ToolRefusal

ROWS = COLS = 24
SLICES = 6
SPACING = 3.0  # mm between slices
PIXEL = 1.5  # mm
BACKGROUND = 100
#: lesion mean at each phase: baseline, wash-in, peak, partial washout
CURVE = [100, 260, 400, 340]
CLOCK = ["120000.0", "120100.0", "120200.0", "120300.0"]  # 0, 60, 120, 180 s
LESION = (slice(2, 4), slice(10, 14), slice(10, 14))  # (k, j, i): 2 x 4 x 4 voxels


def _write(
    root: Path,
    *,
    temporal_position: bool = True,
    clock: bool = True,
    drop_one: bool = False,
    shuffle: bool = True,
    constant_trigger: bool = False,
) -> Path:
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    frames = [(t, k) for t in range(len(CURVE)) for k in range(SLICES)]
    if shuffle:
        random.Random(3).shuffle(frames)  # file order must not matter when a tag orders them
    if drop_one:
        frames = [f for f in frames if f != (1, 4)]
    root.mkdir(parents=True, exist_ok=True)
    for number, (t, k) in enumerate(frames):
        pixels = np.full((ROWS, COLS), BACKGROUND, dtype=np.int16)
        if LESION[0].start <= k < LESION[0].stop:
            pixels[LESION[1], LESION[2]] = CURVE[t]
        sop = generate_uid()
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = sop
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(root / f"f{number:03d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = sop
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality = "MR"
        ds.StudyDescription = "Synthetic DCE"
        ds.SeriesDescription = "DCE post-contrast"
        ds.PatientName, ds.PatientID, ds.PatientSex = "PHANTOM^4D", "PH-4D", "O"
        ds.StudyDate = "20260101"
        ds.InstanceNumber = number + 1  # deliberately not the time order
        ds.SeriesNumber = 1
        if temporal_position:
            ds.TemporalPositionIdentifier = t + 1
        if constant_trigger:
            ds.TriggerTime = 0.0  # a tag every frame has, that tells nothing
        if clock:
            ds.AcquisitionTime = CLOCK[t]
        ds.SliceThickness = SPACING
        ds.PixelSpacing = [PIXEL, PIXEL]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0.0, 0.0, k * SPACING]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.Rows, ds.Columns = ROWS, COLS
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.PixelData = pixels.tobytes()
        ds.save_as(root / f"f{number:03d}.dcm")
    return root


@pytest.fixture(scope="module")
def dce(tmp_path_factory):
    return load_target(DirectorySource(_write(tmp_path_factory.mktemp("dce"))))


def _lesion_point(target) -> tuple[float, float, float]:
    """Patient mm of the lesion centre: voxel (i, j, k) = (11.5, 11.5, 2.5)."""
    return target.geometry.voxel_to_patient(11.5, 11.5, 2.5).as_tuple()


# -- ingest -----------------------------------------------------------------


def test_a_series_that_repeats_every_position_is_split_into_phases(dce):
    assert dce.n_phases == 4
    assert dce.array.shape == (SLICES, ROWS, COLS)
    assert dce.geometry.slices == SLICES
    assert dce.geometry.slice_spacing_mm == pytest.approx(SPACING)
    assert dce.phases.ordered_by == "TemporalPositionIdentifier"
    assert dce.phases.time_unit == "s"
    assert dce.phases.times == pytest.approx((0.0, 60.0, 120.0, 180.0))
    # every phase is its own volume with the lesion at the known value
    for t, value in enumerate(CURVE):
        assert dce.at_phase(t).array[LESION].mean() == pytest.approx(value)
        assert dce.at_phase(t).array[0].mean() == pytest.approx(BACKGROUND)


def test_the_sop_instances_of_each_phase_are_distinct_and_in_position_order(dce):
    seen: set[str] = set()
    for t in range(4):
        uids = dce.at_phase(t).instances
        assert len(uids) == SLICES
        assert seen.isdisjoint(uids)
        seen.update(uids)


def test_without_a_temporal_position_the_clock_orders_the_phases(tmp_path):
    target = load_target(DirectorySource(_write(tmp_path / "a", temporal_position=False)))
    assert target.phases.ordered_by == "AcquisitionTime"
    assert target.phases.times == pytest.approx((0.0, 60.0, 120.0, 180.0))
    assert [target.at_phase(t).array[LESION].mean() for t in range(4)] == pytest.approx(CURVE)


def test_a_constant_trigger_time_does_not_hide_the_acquisition_clock(tmp_path):
    target = load_target(
        DirectorySource(
            _write(tmp_path / "c", temporal_position=False, constant_trigger=True)
        )
    )
    assert target.phases.ordered_by == "AcquisitionTime"
    assert target.phases.times == pytest.approx((0.0, 60.0, 120.0, 180.0))


def test_identifiers_that_differ_between_positions_do_not_order_the_phases():
    from radion.dicom.ingest import _order_phases

    def frame(identifier):
        return (None, None, type("D", (), {"TemporalPositionIdentifier": identifier})(), 0)

    groups = [[frame(1), frame(2)], [frame(2), frame(3)]]
    assert _order_phases(groups)[3] == "instance_order"
    same = [[frame(1), frame(2)], [frame(2), frame(1)]]
    assert _order_phases(same)[3] == "TemporalPositionIdentifier"


def test_seed_segmentation_grows_in_the_requested_phase(dce, tmp_path):
    tools = HarnessTools(
        HarnessSession(
            Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
            data_class=lambda _uid: "public",
            target_loader=lambda _uid: dce,
        )
    )
    mask = tools.segment_region(
        dce.study.study_uid, hu_min=300, hu_max=500, seed_mm=_lesion_point(dce), phase=2
    )
    assert mask.measurement.volume_mm3 > 0  # the lesion is 400 only at the peak
    with pytest.raises(HarnessError):
        tools.segment_region(dce.study.study_uid, hu_min=300, hu_max=500, seed_mm=_lesion_point(dce))


def test_with_no_ordering_tag_the_file_order_is_used_and_says_so(tmp_path):
    target = load_target(
        DirectorySource(_write(tmp_path / "b", temporal_position=False, clock=False))
    )
    assert target.phases.ordered_by == "instance_order"
    assert target.phases.times == (None,) * 4
    assert target.phases.time_unit is None


def test_a_series_that_repeats_some_positions_and_not_others_is_refused(tmp_path):
    root = _write(tmp_path / "c", drop_one=True)
    bundle = load_study(DirectorySource(root))
    assert not bundle.volumes
    assert any("repeats some slice positions" in w for w in bundle.warnings)
    with pytest.raises(HarnessError, match="no loaded series"):
        load_target(DirectorySource(root))


def test_a_three_dimensional_series_is_not_4d(phantom_dir):
    target = load_target(DirectorySource(phantom_dir))
    assert target.phases is None and target.n_phases == 1
    assert target.at_phase(None) is target and target.at_phase(0) is target


# -- phase selection --------------------------------------------------------


def test_a_phase_out_of_range_is_refused_with_the_range(dce):
    with pytest.raises(HarnessError, match=r"phase 9 is out of range.*0\.\.3"):
        dce.at_phase(9)


def test_a_phase_on_a_single_phase_series_is_refused(phantom_dir):
    target = load_target(DirectorySource(phantom_dir))
    with pytest.raises(HarnessError, match="not 4D"):
        target.at_phase(1)


def test_render_shows_the_requested_phase(dce, tmp_path):
    # a 24 px image: the scale bar would paint over the lesion, so leave it out
    request = {"slice_index": 2, "window": "250:300", "scale_bar": False}
    first = render(dce, ViewRequest(phase=0, **request), tmp_path)
    peak = render(dce, ViewRequest(phase=2, **request), tmp_path)
    assert (first.phase, peak.phase, peak.n_phases) == (0, 2, 4)
    assert first.pixel_digest != peak.pixel_digest
    # the descriptor names the SOP instance of that phase, not of phase 0
    assert first.sop_instance_uid == dce.at_phase(0).instances[2]
    assert peak.sop_instance_uid == dce.at_phase(2).instances[2]


# -- probe ------------------------------------------------------------------


def test_probe_reads_the_voxel_under_a_point_at_each_phase(dce):
    point = _lesion_point(dce)
    for t, value in enumerate(CURVE):
        result = probe(dce.at_phase(t), point)
        assert result.value == pytest.approx(value)
        assert result.voxel in {(i, j, k) for i in (11, 12) for j in (11, 12) for k in (2, 3)}
        assert (result.phase, result.n_phases, result.unit) == (t, 4, "a.u.")


def test_probe_off_the_lesion_reads_the_background(dce):
    corner = dce.geometry.voxel_to_patient(0, 0, 0).as_tuple()
    assert probe(dce, corner).value == pytest.approx(BACKGROUND)


def test_probe_outside_the_volume_is_refused(dce):
    far = dce.geometry.voxel_to_patient(COLS + 40, 0, 0).as_tuple()
    with pytest.raises(HarnessError, match="outside the volume"):
        probe(dce, far)


def test_probe_reports_hounsfield_on_ct(phantom_dir):
    ct = load_target(DirectorySource(phantom_dir))
    centre = ct.geometry.voxel_to_patient(
        ct.geometry.cols / 2, ct.geometry.rows / 2, ct.geometry.slices / 2
    ).as_tuple()
    assert probe(ct, centre).unit == "HU"


# -- time curve -------------------------------------------------------------


def test_time_curve_matches_the_enhancement_curve_exactly(dce):
    curve = time_curve(dce, center_mm=_lesion_point(dce), radius_mm=3.0)
    # the sphere covers lesion voxels only at this radius: 3 mm < half the lesion
    assert curve.mean == pytest.approx(CURVE)
    assert curve.baseline == pytest.approx(100)
    assert curve.peak == pytest.approx(400)
    assert curve.peak_phase == 2
    assert curve.peak_change == pytest.approx(300)
    assert curve.peak_change_percent == pytest.approx(300.0)
    assert curve.time_to_peak == pytest.approx(120.0)
    assert curve.slope_to_peak == pytest.approx(300 / 120)
    # (400 - 340) / (400 - 100): 0 would stay at the peak, 1 would be back to baseline
    assert curve.washout_fraction == pytest.approx(0.2)
    # trapezoid of change [0, 160, 300, 240] over t [0, 60, 120, 180]
    assert curve.area_under_change == pytest.approx(34800.0)
    assert (curve.unit, curve.time_unit, curve.ordered_by) == (
        "a.u.",
        "s",
        "TemporalPositionIdentifier",
    )


def test_time_curve_from_a_mask_equals_the_sphere_over_the_same_voxels(dce):
    mask = np.zeros(dce.array.shape, dtype=bool)
    mask[LESION] = True
    curve = time_curve(dce, mask=mask)
    assert curve.voxels == 2 * 4 * 4
    assert curve.mean == pytest.approx(CURVE)
    assert curve.sd == pytest.approx([0.0] * 4)


def test_time_curve_mean_mixes_lesion_and_background_in_proportion(dce):
    # A mask of the lesion plus the same number of background voxels: the mean is
    # the midpoint of the two at every phase.
    mask = np.zeros(dce.array.shape, dtype=bool)
    mask[LESION] = True
    mask[(slice(2, 4), slice(0, 4), slice(0, 8))] = True  # 2 x 4 x 8 = 64 background voxels
    # lesion 32 voxels at CURVE[t], background 64 at 100
    expected = [(32 * v + 64 * BACKGROUND) / 96 for v in CURVE]
    assert time_curve(dce, mask=mask).mean == pytest.approx(expected)


def test_time_curve_down_finds_a_dip(dce):
    bg = np.zeros(dce.array.shape, dtype=bool)
    bg[0] = True  # background never changes
    curve = time_curve(dce, mask=bg, direction="down")
    assert curve.peak_phase == 0 and curve.peak_change == pytest.approx(0)
    assert curve.washout_fraction is None  # no change, so no fraction of it


def test_time_curve_without_times_reports_order_only(tmp_path):
    # files in time order, so the unverified instance order happens to be right
    target = load_target(
        DirectorySource(
            _write(tmp_path / "d", temporal_position=False, clock=False, shuffle=False)
        )
    )
    curve = time_curve(target, center_mm=_lesion_point(target), radius_mm=3.0)
    assert curve.time_unit is None and curve.times == (None,) * 4
    assert curve.time_to_peak is None and curve.slope_to_peak is None
    assert curve.area_under_change is None
    assert curve.peak_phase == 2 and curve.peak_change == pytest.approx(300)


def test_time_curve_is_refused_on_a_series_with_no_time_axis(phantom_dir):
    ct = load_target(DirectorySource(phantom_dir))
    with pytest.raises(HarnessError, match="not 4D"):
        time_curve(ct, center_mm=(0.0, 0.0, 0.0), radius_mm=5.0)


def test_time_curve_is_deterministic(dce):
    point = _lesion_point(dce)
    first = time_curve(dce, center_mm=point, radius_mm=3.0).model_dump_json()
    second = time_curve(dce, center_mm=point, radius_mm=3.0).model_dump_json()
    assert first == second


# -- through the tool layer -------------------------------------------------


@pytest.fixture()
def tools(dce, tmp_path):
    settings = Settings(
        artifacts_dir=tmp_path / "artifacts", work_dir=tmp_path / "work", ingest_dir=tmp_path
    )
    session = HarnessSession(
        settings, data_class=lambda _uid: "public", target_loader=lambda _uid: dce
    )
    return HarnessTools(session)


def test_the_tools_expose_phases_and_record_ids(tools, dce):
    uid = dce.study.study_uid
    row = next(
        r for r in tools.list_series(uid) if r["series_uid"] == dce.series.series_uid
    )
    assert row["n_phases"] == 4
    assert row["phases"]["ordered_by"] == "TemporalPositionIdentifier"
    assert row["phases"]["times"] == pytest.approx([0.0, 60.0, 120.0, 180.0])

    measured = tools.measure_time_curve(uid, center_mm=_lesion_point(dce), radius_mm=3.0)
    assert measured.measurement_id.startswith("meas_")
    assert measured.measurement.peak_phase == 2

    # the roi at a phase equals the curve at that phase
    at_two = tools.measure_roi(uid, center_mm=_lesion_point(dce), radius_mm=3.0, phase=2)
    assert at_two.measurement.mean == pytest.approx(400)
    assert tools.measure_probe(uid, _lesion_point(dce), phase=1).measurement.value == pytest.approx(
        260
    )
    assert any(
        r["kind"] == "time_curve" and r["unit"] == "a.u." for r in tools.list_measurements(uid)
    )


def test_a_probe_on_a_view_reads_the_phase_the_view_shows(tools, dce):
    uid = dce.study.study_uid
    view, _ = tools.render_view(uid, phase=2)
    probed = tools.measure_probe(uid, _lesion_point(dce), view_id=view.view_id)
    assert probed.measurement.value == pytest.approx(400)  # phase 2, not the phase-0 baseline


def test_list_series_reports_phases_for_the_series_asked_about(tools, dce):
    uid = dce.study.study_uid
    rows = tools.list_series(uid, series_uid=dce.series.series_uid)
    assert next(r for r in rows if r["series_uid"] == dce.series.series_uid)["n_phases"] == 4


def test_the_time_curve_tool_needs_a_region(tools, dce):
    with pytest.raises(ToolRefusal, match="mask_id, or center_mm and radius_mm"):
        tools.measure_time_curve(dce.study.study_uid)


# -- MPR: three planes, one crosshair ---------------------------------------


def test_mpr_crosshair_lands_on_the_same_cube_in_all_three_planes(dce, tmp_path):
    # Use the lesion of the 4D series as the cube: 2 x 4 x 4 voxels at phase 2.
    target = dce.at_phase(2)
    point = _lesion_point(dce)
    view = render(
        target,
        ViewRequest(plane="mpr", point_mm=point, window="250:300", out_size=512),
        tmp_path,
    )
    assert view.plane == "mpr" and view.crosshair_mm == pytest.approx(point)
    assert [t["plane"] for t in view.tiles] == ["axial", "coronal", "sagittal"]
    from PIL import Image

    sheet = np.array(Image.open(tmp_path / view.artifact))
    for tile in view.tiles:
        # tile image: crop out of the sheet and find the grey (non-crosshair) bright pixels
        tile_view = ViewDescriptor.model_validate_json(
            (tmp_path / tile["artifact"].replace(".png", ".json")).read_text()
        )
        x0, y0 = tile["x_offset"], (sheet.shape[0] - tile_view.height_px) // 2
        patch = sheet[y0 : y0 + tile_view.height_px, x0 : x0 + tile_view.width_px]
        grey = (patch[..., 0] == patch[..., 1]) & (patch[..., 1] == patch[..., 2]) & (patch[..., 0] > 200)
        rows, cols = np.nonzero(grey)
        assert rows.size > 0, f"no lesion visible in the {tile['plane']} tile"
        cross = tile["crosshair_pixel"]
        # the cube's centre is within one voxel (<= ~1.5 px per 1.5 mm voxel) of the crosshair
        step = max(1, patch.shape[1] // 24)
        assert abs(cols.mean() + x0 - cross["column"]) <= 1.5 * step, tile["plane"]
        assert abs(rows.mean() + y0 - cross["row"]) <= 1.5 * step, tile["plane"]


def test_mpr_tiles_are_views_a_measurement_can_cite(dce, tmp_path):
    session = HarnessSession(
        Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
        data_class=lambda _uid: "public",
        target_loader=lambda _uid: dce,
    )
    tools = HarnessTools(session)
    uid = dce.study.study_uid
    view, _ = tools.render_view(uid, plane="mpr", point_mm=_lesion_point(dce), phase=2)
    for tile in view.tiles:
        assert session.view(uid, tile["view_id"]).view_id == tile["view_id"]


def test_mpr_refuses_a_point_outside_the_volume(dce, tmp_path):
    far = dce.geometry.voxel_to_patient(COLS + 50, 0, 0).as_tuple()
    with pytest.raises(HarnessError, match="outside the volume"):
        render(dce, ViewRequest(plane="mpr", point_mm=far), tmp_path)


def test_mpr_cannot_be_combined_with_a_slab(dce):
    with pytest.raises(ValueError, match="plane 'mpr' takes point_mm"):
        ViewRequest(plane="mpr", slab_mode="mip", slab_thickness_mm=5.0)


def test_the_automatic_window_is_the_same_at_every_time_point(dce, tmp_path):
    windows = [
        render(dce, ViewRequest(slice_index=2, phase=t), tmp_path).window for t in range(4)
    ]
    assert all(w == windows[0] for w in windows), windows
    # and so enhancement shows: the lesion is brighter at the peak than at baseline
    # (no scale bar: on a 24-px phantom it would paint over the lesion)
    base = render(dce, ViewRequest(slice_index=2, phase=0, scale_bar=False), tmp_path)
    peak = render(dce, ViewRequest(slice_index=2, phase=2, scale_bar=False), tmp_path)
    assert base.pixel_digest != peak.pixel_digest


def test_mpr_tiles_have_their_own_ids_even_when_their_pixels_match(dce, tmp_path):
    from radion.harness.render import _tile_view

    view, _ = HarnessTools(
        HarnessSession(
            Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
            data_class=lambda _uid: "public",
            target_loader=lambda _uid: dce,
        )
    ).render_view(dce.study.study_uid, plane="mpr", point_mm=_lesion_point(dce))
    ids = [tile["view_id"] for tile in view.tiles]
    assert len(set(ids)) == 3
    same_pixels = view.model_copy(update={"normal": (0.0, 1.0, 0.0)})
    assert _tile_view("coronal", same_pixels).view_id != _tile_view("sagittal", same_pixels).view_id


def test_a_measurement_remembers_its_time_point_and_export_refuses_a_late_one(dce, tmp_path):
    from radion.service import ServiceError, refuse_off_phase

    tools = HarnessTools(
        HarnessSession(
            Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
            data_class=lambda _uid: "public",
            target_loader=lambda _uid: dce,
        )
    )
    uid = dce.study.study_uid
    roi = tools.measure_roi(uid, center_mm=_lesion_point(dce), radius_mm=2.0, phase=2)
    assert roi.measurement.phase == 2
    mask = tools.segment_region(uid, hu_min=300, hu_max=500, seed_mm=_lesion_point(dce), phase=2)
    assert mask.measurement.phase == 2
    refuse_off_phase([("m0", {"phase": 0}), ("m1", {})])
    with pytest.raises(ServiceError, match="later time point"):
        refuse_off_phase([("m2", roi.measurement.model_dump(mode="json"))])


def test_two_time_points_that_print_the_same_pixels_keep_separate_view_ids(dce, tmp_path):
    # outside the lesion every phase is the same flat background: identical PNG bytes
    corner = dict(slice_index=0, scale_bar=False)
    a = render(dce, ViewRequest(phase=0, **corner), tmp_path)
    b = render(dce, ViewRequest(phase=3, **corner), tmp_path)
    assert a.pixel_digest == b.pixel_digest
    assert a.view_id != b.view_id


def test_a_run_that_crosses_midnight_stays_in_time_order(tmp_path):
    from pydicom.dataset import Dataset

    from radion.dicom.ingest import _phase_value

    def frame(date, time):
        ds = Dataset()
        ds.AcquisitionDate, ds.AcquisitionTime = date, time
        return ds

    before = _phase_value(frame("20260101", "235900"), "AcquisitionTime")
    after = _phase_value(frame("20260102", "000100"), "AcquisitionTime")
    assert after - before == pytest.approx(120.0)
    assert _phase_value(frame("", "000100"), "AcquisitionTime") == pytest.approx(60.0)


def test_enhanced_frames_are_ordered_by_their_own_temporal_index():
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence

    from radion.dicom.ingest import _order_phases

    def enhanced(*indices):
        ds = Dataset()
        frames = []
        for index in indices:
            content, per = Dataset(), Dataset()
            content.TemporalPositionIndex = index
            per.FrameContentSequence = Sequence([content])
            frames.append(per)
        ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
        return ds

    def group(ds, n):
        return [(0.0, f"sop{n}", ds, f, None, None) for f in range(2)]

    phases, _times, _unit, ordered_by = _order_phases(
        [group(enhanced(2, 1), 0), group(enhanced(1, 2), 1)]
    )
    assert ordered_by == "TemporalPositionIdentifier"
    # each phase takes the frame carrying its own index from each position
    assert [[(f[1], f[3]) for f in phase] for phase in phases] == [
        [("sop0", 1), ("sop1", 0)],
        [("sop0", 0), ("sop1", 1)],
    ]


def test_a_mask_only_export_of_a_later_time_point_is_refused(dce, tmp_path):
    from radion.service import ServiceError

    session = HarnessSession(
        Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
        data_class=lambda _uid: "public",
        target_loader=lambda _uid: dce,
    )
    tools = HarnessTools(session)
    uid = dce.study.study_uid
    mask = tools.segment_region(uid, hu_min=300, hu_max=500, seed_mm=_lesion_point(dce), phase=2)
    with pytest.raises(ServiceError, match="later time point"):
        session.export_annotations(uid, mask_ids=(mask.mask_id,))


def test_the_window_cache_does_not_keep_a_phase_set_alive(tmp_path):
    import gc
    import sys

    render_module = sys.modules["radion.harness.render"]

    target = load_target(DirectorySource(_write(tmp_path / "gc")))
    render(target, ViewRequest(slice_index=2), tmp_path)
    key = id(target.phases)
    assert key in render_module._SERIES_WINDOWS
    del target
    gc.collect()
    assert key not in render_module._SERIES_WINDOWS


def test_a_sphere_that_holds_no_voxel_centre_is_refused(dce):
    # the lesion point sits halfway between voxel centres on every axis
    with pytest.raises(HarnessError, match="no voxel centre"):
        time_curve(dce, center_mm=_lesion_point(dce), radius_mm=1.0)


def test_a_distance_drawn_on_a_later_time_point_is_refused_for_export(dce, tmp_path):
    from radion.service import ServiceError

    session = HarnessSession(
        Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
        data_class=lambda _uid: "public",
        target_loader=lambda _uid: dce,
    )
    tools = HarnessTools(session)
    uid = dce.study.study_uid
    view, _ = tools.render_view(uid, slice_index=2, phase=2)
    drawn = tools.measure_distance(uid, p1=(2, 2, 2), p2=(8, 2, 2), view_id=view.view_id)
    with pytest.raises(ServiceError, match="later time point"):
        session.export_annotations(uid, measurement_ids=(drawn.measurement_id,))


def test_a_profile_drawn_on_a_later_view_samples_that_time_point(dce, tmp_path):
    tools = HarnessTools(
        HarnessSession(
            Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
            data_class=lambda _uid: "public",
            target_loader=lambda _uid: dce,
        )
    )
    uid = dce.study.study_uid
    centre = _lesion_point(dce)
    p1 = (centre[0] - 6.0, centre[1], centre[2])
    p2 = (centre[0] + 6.0, centre[1], centre[2])
    peak, _ = tools.render_view(uid, slice_index=2, phase=2)
    base, _ = tools.render_view(uid, slice_index=2, phase=0, window="lung")
    at_peak = tools.measure_profile(uid, p1=p1, p2=p2, view_id=peak.view_id)
    at_base = tools.measure_profile(uid, p1=p1, p2=p2, view_id=base.view_id)
    assert at_peak.measurement.maximum > at_base.measurement.maximum


def test_an_exported_probe_cites_the_slice_it_read(dce, tmp_path):

    from radion.service import _session_annotation_bundle
    from radion.storage.artifacts import ArtifactStore

    probe = HarnessTools(
        HarnessSession(
            Settings(artifacts_dir=tmp_path / "a", work_dir=tmp_path / "w", ingest_dir=tmp_path),
            data_class=lambda _uid: "public",
            target_loader=lambda _uid: dce,
        )
    ).measure_probe(dce.study.study_uid, point_mm=_lesion_point(dce), phase=0)
    sops = list(dce.instances)
    loaded = dce
    bundle = _session_annotation_bundle(
        study_context=dce.study,
        loaded_volume=loaded,
        measurements=[("p", probe.measurement.model_dump(mode="json"))],
        mask_ids=[],
        artifacts=ArtifactStore(tmp_path / "a"),
    )
    cited = {i.sop_instance_uid for o in bundle.observations for i in o.geometry.instances}
    k = probe.measurement.voxel[2]
    assert k > 0 and cited == {sops[k]}


# -- value units ------------------------------------------------------------


def test_roi_on_an_mr_series_reports_arbitrary_units(tools, dce):
    stats = tools.measure_roi(
        dce.study.study_uid, center_mm=_lesion_point(dce), radius_mm=3.0, phase=2
    ).measurement
    assert stats.unit == "a.u."
    assert stats.mean == pytest.approx(CURVE[2], abs=1.0)


def test_profile_on_an_mr_series_reports_arbitrary_units(tools, dce):
    uid = dce.study.study_uid
    centre = _lesion_point(dce)
    view, _ = tools.render_view(uid, slice_index=2, phase=2)
    profile = tools.measure_profile(
        uid,
        p1=(centre[0] - 6.0, centre[1], centre[2]),
        p2=(centre[0] + 6.0, centre[1], centre[2]),
        view_id=view.view_id,
    ).measurement
    assert profile.unit == "a.u."
    assert profile.maximum == pytest.approx(CURVE[2], abs=1.0)


def test_histogram_on_an_mr_series_reports_arbitrary_units(tools, dce):
    uid = dce.study.study_uid
    mask = tools.segment_region(uid, hu_min=300, hu_max=500, seed_mm=_lesion_point(dce), phase=2)
    histogram = tools.measure_histogram(uid, mask_id=mask.mask_id).measurement
    assert histogram.unit == "a.u."
    # the histogram reads the series' current time point, where the lesion is at baseline
    assert histogram.mean == pytest.approx(CURVE[0], abs=1.0)
