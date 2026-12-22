"""The T1 instruments: determinism, refusal, and the quantity each one answers.

``docs/TOOL-CATALOGUE.md`` says a tool is finished when it has a determinism test,
a refusal test, a description that states its coordinate system, and a task
family that scores it. These are the first three; the fourth is ``test_bench.py``
and the packs.
"""

from __future__ import annotations

import numpy as np
import pytest

from radion.bench.derive import max_axial_diameter_mm
from radion.config import Settings
from radion.dicom.ingest import DirectorySource
from radion.domain.geometry import VolumeGeometry
from radion.harness import context, quantify
from radion.harness.calculators import SPECS, calculate, list_calculators
from radion.harness.measure import bidimensional, measure_mask
from radion.harness.segment_tools import (
    EditRequest,
    ShapeRequest,
    ThresholdRequest,
    edit_mask,
    segment_shape,
    segment_threshold,
)
from radion.harness.target import HarnessError, HarnessTarget, load_target
from radion.storage.artifacts import ArtifactStore


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("harness-t1")
    return Settings(
        artifacts_dir=root / "artifacts",
        work_dir=root / "work",
        ingest_dir=root,
    )


@pytest.fixture(scope="module")
def target(phantom_dir, settings: Settings) -> HarnessTarget:
    del settings
    return load_target(DirectorySource(phantom_dir))


@pytest.fixture(scope="module")
def artifacts(settings: Settings) -> ArtifactStore:
    return ArtifactStore(settings.artifacts_dir)


def _geometry(**overrides) -> VolumeGeometry:
    values = {
        "frame_of_reference_uid": "1.2.3",
        "rows": 64,
        "cols": 64,
        "slices": 8,
        "row_spacing_mm": 1.0,
        "col_spacing_mm": 1.0,
        "slice_spacing_mm": 2.0,
        "orientation": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        "origin": (0.0, 0.0, 0.0),
    }
    values.update(overrides)
    return VolumeGeometry(**values)


def _box(geometry: VolumeGeometry, lo, hi) -> np.ndarray:
    mask = np.zeros((geometry.slices, geometry.rows, geometry.cols), dtype=bool)
    mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = True
    return mask


# -- bidimensional ---------------------------------------------------------


def test_bidimensional_is_deterministic():
    geometry = _geometry()
    mask = _box(geometry, (4, 20, 20), (4, 39, 49))
    first = bidimensional(mask, geometry)
    second = bidimensional(mask, geometry)
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_bidimensional_ignores_unrelated_slices():
    geometry = _geometry()
    mask = _box(geometry, (2, 10, 10), (2, 19, 19))
    with_blob = mask.copy()
    with_blob[6, 40:50, 40:50] = True  # a smaller blob elsewhere
    base = bidimensional(mask, geometry)
    other = bidimensional(with_blob, geometry)
    assert other.slice_index == base.slice_index == 2


def test_bidimensional_refuses_a_mask_of_the_wrong_shape():
    geometry = _geometry()
    with pytest.raises(HarnessError, match="does not match the volume"):
        bidimensional(np.ones((2, 2, 2), dtype=bool), geometry)


def test_bidimensional_refuses_an_empty_mask():
    geometry = _geometry()
    with pytest.raises(HarnessError, match="empty"):
        bidimensional(np.zeros((8, 64, 64), dtype=bool), geometry)


def test_bidimensional_agrees_with_the_derivation_that_scores_it():
    """The oracle baseline is only a check if these two agree by construction."""
    geometry = _geometry()
    mask = _box(geometry, (4, 20, 20), (4, 39, 49))
    tool = bidimensional(mask, geometry)
    derived = max_axial_diameter_mm(mask, geometry)
    assert tool.long_mm == pytest.approx(derived.value, rel=1e-9)


# -- profile ---------------------------------------------------------------


def test_a_profile_finds_edges_inside_the_line_and_is_deterministic(target):
    """The contract is: edges lie on the line, sorted, at most two, and the same
    call gives the same numbers. Which *anatomical* edges are steepest depends on
    where the line goes, so asserting a body edge here would test the phantom."""
    slice_index = target.array.shape[0] // 2
    z = target.geometry.voxel_to_patient(0, 0, slice_index).z
    p1 = (-150.0, 0.0, z)
    p2 = (150.0, 0.0, z)
    profile = quantify.profile(target, p1, p2)
    assert profile.length_mm == pytest.approx(300.0, abs=1.0)
    assert profile.unit == "HU"
    assert len(profile.edges_mm) <= 2
    assert profile.edges_mm == tuple(sorted(profile.edges_mm))
    assert all(0.0 <= position <= profile.length_mm for position in profile.edges_mm)
    assert profile.samples and len(profile.samples) <= 64
    assert profile.maximum > profile.minimum
    again = quantify.profile(target, p1, p2)
    assert profile.model_dump(mode="json") == again.model_dump(mode="json")


def test_width_mm_measures_a_step_profile_between_its_two_edges(target):
    """Two edges on a synthetic step: the edges are where the intensity changes."""
    geometry = _geometry(slices=1)
    values = np.full((1, 64, 64), -1000.0, dtype=np.float32)
    values[0, 32, 20:44] = 40.0  # a 24 mm wide band of soft tissue
    fake = HarnessTarget(
        study=target.study,
        series=target.series,
        geometry=geometry,
        instances=("1.2.3",),
        array=values,
        projection=False,
    )
    profile = quantify.profile(fake, (10.0, 32.0, 0.0), (53.0, 32.0, 0.0))
    assert len(profile.edges_mm) == 2
    assert profile.edges_mm[1] - profile.edges_mm[0] == pytest.approx(24.0, abs=2.0)
    assert profile.minimum == pytest.approx(-1000.0)
    assert profile.maximum == pytest.approx(40.0)


def test_a_profile_on_a_projection_reports_values_not_hu(phantom_dir, settings):
    del settings
    # Any one-slice study behaves like a projection for units.
    geometry = _geometry(slices=1)
    values = np.zeros((1, 64, 64), dtype=np.float32)
    values[0, 30:34, :] = 200.0
    target = HarnessTarget(
        study=load_target(DirectorySource(phantom_dir)).study,
        series=load_target(DirectorySource(phantom_dir)).series,
        geometry=geometry,
        instances=("1.2.3",),
        array=values,
        projection=True,
    )
    profile = quantify.profile(target, (10.0, 31.0, 0.0), (10.0, 33.0, 0.0))
    assert profile.unit == "value"
    assert profile.maximum == pytest.approx(200.0, rel=0.2)


def test_a_projection_without_pixel_spacing_gets_no_millimetre_scale(phantom_dir, settings, tmp_path):
    del settings
    from radion.harness.render import ViewRequest, render

    loaded = load_target(DirectorySource(phantom_dir))
    values = np.zeros((1, 64, 64), dtype=np.float32)
    values[0, 20:40, 20:40] = 200.0
    for known in (True, False):
        target = HarnessTarget(
            study=loaded.study,
            series=loaded.series,
            geometry=_geometry(slices=1, spacing_known=known),
            instances=("1.2.3",),
            array=values,
            projection=True,
        )
        view = render(target, ViewRequest(scale_bar=True), tmp_path)
        assert view.spacing_known is known
        assert (view.scale_bar_mm is not None) is known


def test_a_profile_needs_two_distinct_points(target):
    with pytest.raises(HarnessError, match="distinct"):
        quantify.profile(target, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_a_profile_refuses_a_bad_frame(target):
    with pytest.raises(HarnessError, match="frame"):
        quantify.profile(target, (0, 0, 0), (1, 1, 1), frame="banana")


# -- histogram -------------------------------------------------------------


def test_a_histogram_of_a_mask_reports_the_fractions_asked_for(target):
    geometry = target.geometry
    mask = np.zeros(target.array.shape, dtype=bool)
    nucleus = target.array.shape[0] // 2
    mask[nucleus - 2 : nucleus + 3, 200:260, 200:260] = True
    histogram = quantify.histogram(target, mask, below=-950.0, above=100.0)
    assert histogram.unit == "HU"
    assert histogram.voxels == int(mask.sum())
    assert histogram.volume_mm3 == pytest.approx(histogram.voxels * geometry.voxel_volume_mm3)
    assert 0.0 <= histogram.fraction_below <= 1.0
    assert 0.0 <= histogram.fraction_above <= 1.0
    assert set(histogram.percentiles) == {"p5", "p25", "p50", "p75", "p95"}
    again = quantify.histogram(target, mask, below=-950.0, above=100.0)
    assert histogram.model_dump(mode="json") == again.model_dump(mode="json")


def test_a_histogram_refuses_an_empty_mask(target):
    with pytest.raises(HarnessError, match="empty"):
        quantify.histogram(target, np.zeros(target.array.shape, dtype=bool))


# -- change ----------------------------------------------------------------


def test_change_computes_percent_change_and_doubling_time():
    result = quantify.change(1000.0, 2000.0, unit="mm3", interval_days=100.0)
    assert result.absolute == pytest.approx(1000.0)
    assert result.percent == pytest.approx(100.0)
    assert result.doubling_time_days == pytest.approx(100.0)  # doubling in 100 days


def test_change_refuses_doubling_time_for_a_diameter():
    """Doubling time is a volume formula. On a diameter it must be absent, and the
    rate it does report is percent per day: 40 % over 100 days is 0.4 %/day."""
    result = quantify.change(10.0, 14.0, unit="mm", interval_days=100.0, kind="distance")
    assert result.doubling_time_days is None
    assert result.percent == pytest.approx(40.0)
    assert result.rate_per_day_percent == pytest.approx(0.4)


def test_change_refuses_a_zero_baseline():
    with pytest.raises(HarnessError, match="undefined"):
        quantify.change(0.0, 5.0, unit="mm3")


def test_change_without_an_interval_has_no_rate_or_doubling_time():
    result = quantify.change(10.0, 12.0, unit="mm3")
    assert result.interval_days is None
    assert result.doubling_time_days is None
    assert result.rate_per_day_percent is None


# -- segmentation without a model ------------------------------------------


def test_threshold_segmentation_is_deterministic(target, artifacts):
    geometry = target.geometry
    centre = target.geometry.voxel_to_patient(
        geometry.cols / 2, geometry.rows / 2, geometry.slices / 2
    ).as_tuple()
    bbox = (
        (centre[0] - 30, centre[1] - 30, centre[2] - 3),
        (centre[0] + 30, centre[1] + 30, centre[2] + 3),
    )
    request = dict(min=-250.0, max=250.0, bbox_mm=bbox)
    first = segment_threshold(target, ThresholdRequest(**request), artifacts)
    second = segment_threshold(target, ThresholdRequest(**request), artifacts)
    assert first.artifact_id == second.artifact_id
    assert first.measurement.voxels == second.measurement.voxels


def test_threshold_segmentation_refuses_an_empty_result(target, artifacts):
    bbox = ((-500.0, -500.0, 100.0), (-480.0, -480.0, 110.0))
    with pytest.raises(HarnessError):
        segment_threshold(
            target, ThresholdRequest(min=5000.0, max=6000.0, bbox_mm=bbox), artifacts
        )


def test_a_connect_point_outside_the_window_refuses(target, artifacts):
    with pytest.raises(HarnessError, match="not inside the threshold window"):
        segment_threshold(
            target,
            ThresholdRequest(min=5000.0, max=6000.0, connected_to=(0, 0, 0)),
            artifacts,
        )


def test_shape_segmentation_fills_an_ellipse_and_measures_it(target, artifacts):
    geometry = target.geometry
    centre = geometry.voxel_to_patient(
        geometry.cols / 2, geometry.rows / 2, geometry.slices / 2
    ).as_tuple()
    # An ellipse is the box between its two axis endpoints, so the endpoints are
    # opposite corners: a 40 mm x 24 mm ellipse.
    points = (
        (centre[0] - 20.0, centre[1] - 12.0, centre[2]),
        (centre[0] + 20.0, centre[1] + 12.0, centre[2]),
    )
    result = segment_shape(
        target,
        ShapeRequest(shape="ellipse", slices=((geometry.slices // 2, points),)),
        artifacts,
    )
    assert result.mask.any()
    assert result.measurement.volume_mm3 > 0
    bbox_row = result.measurement.bbox_voxel
    assert bbox_row[3] - bbox_row[2] > 0, "the ellipse must have height as well as width"


def test_shape_segmentation_refuses_a_polygon_with_two_points(target, artifacts):
    with pytest.raises(ValueError, match="at least 3"):
        ShapeRequest(shape="polygon", slices=((0, ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),))


def test_grow_and_shrink_take_millimetres_and_cancel_out(target, artifacts):
    geometry = target.geometry
    base = np.zeros((geometry.slices, geometry.rows, geometry.cols), dtype=bool)
    k = geometry.slices // 2
    base[k, geometry.rows // 2 - 2 : geometry.rows // 2 + 3, geometry.cols // 2 - 2 : geometry.cols // 2 + 3] = True
    grown = edit_mask(target, [base], EditRequest(op="grow", radius_mm=4.0), artifacts)
    shrunk = edit_mask(target, [grown.mask], EditRequest(op="shrink", radius_mm=4.0), artifacts)
    assert grown.measurement.voxels > base.sum()
    # Erosion after dilation is not an exact inverse for an anisotropic grid,
    # but it must come back close to the original.
    assert shrunk.measurement.voxels == pytest.approx(int(base.sum()), rel=0.35)


def test_keep_largest_and_fill_holes(target, artifacts):
    base = np.zeros(target.array.shape, dtype=bool)
    k = target.array.shape[0] // 2
    base[k, 100:110, 100:110] = True
    base[k, 200:203, 200:203] = True
    base[k, 300, 300] = True  # a hole in nothing: fill_holes must not invent one
    largest = edit_mask(target, [base], EditRequest(op="keep_largest"), artifacts)
    assert largest.measurement.voxels == pytest.approx(100, rel=0.01)
    filled = edit_mask(
        target,
        [base],
        EditRequest(op="fill_holes"),
        artifacts,
    )
    assert filled.measurement.voxels >= largest.measurement.voxels


def test_subtract_needs_a_parent_and_something_to_remove(target, artifacts):
    with pytest.raises(HarnessError, match="subtract needs"):
        edit_mask(target, [np.ones(target.array.shape, dtype=bool)], EditRequest(op="subtract"), artifacts)


def test_edit_refuses_an_empty_result(target, artifacts):
    base = np.zeros((target.array.shape), dtype=bool)
    base[4, 100:105, 100:105] = True
    with pytest.raises(HarnessError, match="empty"):
        edit_mask(target, [base], EditRequest(op="shrink", radius_mm=20.0), artifacts)


# -- context ---------------------------------------------------------------


def test_acquisition_states_the_tag_for_every_field(target):
    report = context.acquisition(target)
    assert report.modality == "CT"
    assert report.fields["kvp"].value == 120
    assert report.fields["kvp"].tag == "KVP"
    assert report.fields["slice_thickness"].tag == "SliceThickness"
    # A field the source does not record must say so rather than show zero.
    assert report.fields["tr"].recorded is False


def test_the_acquisition_report_is_deterministic(target):
    assert context.acquisition(target).model_dump() == context.acquisition(target).model_dump()


def test_dose_is_never_estimated(target):
    report = context.dose(target)
    assert report.recorded is False
    assert report.source == "none"
    assert report.noted


def test_dose_refuses_a_non_ct_study(phantom_dir):
    target = load_target(DirectorySource(phantom_dir))
    from radion.domain.enums import Modality
    from radion.domain.study import SeriesMeta

    fake = target.__class__(
        study=target.study,
        series=SeriesMeta(
            series_uid="x", modality=Modality.MR, num_instances=10, slice_thickness_mm=1.0
        ),
        geometry=target.geometry,
        instances=target.instances,
        array=target.array,
        projection=False,
    )
    with pytest.raises(HarnessError, match="CT"):
        context.dose(fake)


def test_quality_passes_spacing_and_flags_nothing_it_did_not_check(target):
    checks = {check.check: check for check in context.quality(target)}
    assert checks["spacing"].status == "pass"
    assert "0.78" in checks["spacing"].detail
    # Coverage needs an anatomy model, so it is not_checked, never a silent pass.
    assert checks["coverage"].status == "not_checked"


def test_quality_warns_when_slices_are_gapped(target):

    series = target.series.model_copy(
        update={"spacing_between_slices_mm": 5.0, "slice_thickness_mm": 1.0}
    )
    fake = target.__class__(
        study=target.study,
        series=series,
        geometry=target.geometry,
        instances=target.instances,
        array=target.array,
    )
    checks = {check.check: check for check in context.quality(fake)}
    assert checks["slice_gap"].status == "warn"


# -- calculators -----------------------------------------------------------


def test_every_calculator_states_its_source_and_inputs():
    for row in list_calculators():
        assert row["source"], f"{row['name']} has no source"
        assert row["inputs"] or row["name"] == "sum_of_diameters"
        assert row["review_status"] in ("pending", "reviewed")
        assert row["version"] >= 1


def test_an_unreviewed_calculator_says_so_in_its_result():
    lung = {"kind": "roi", "mean": -880.0, "fraction_below": 0.42}
    result = calculate(
        "low_attenuation_percent", {"lung": [lung]}, modality="CT"
    )
    assert result.review_status == "pending"
    assert any("No physician review" in note for note in result.notes)
    assert result.value == pytest.approx(42.0)


def test_a_calculator_refuses_a_typed_number_in_place_of_a_measurement():
    with pytest.raises(HarnessError):
        calculate("pa_aorta_ratio", {"pa": [25.0], "aorta": [30.0]}, modality="CT")


def test_a_calculator_refuses_the_wrong_modality():
    with pytest.raises(HarnessError, match="applies to"):
        calculate(
            "cardiothoracic_ratio",
            {
                "cardiac": [{"kind": "distance", "mm": 150.0}],
                "thoracic": [{"kind": "distance", "mm": 300.0}],
            },
            modality="CT",
        )


def test_the_wrong_measurement_kind_is_refused_with_a_reason():
    with pytest.raises(HarnessError, match="measure_roi"):
        calculate(
            "liver_spleen_attenuation",
            {
                "liver": [{"kind": "distance", "mm": 10.0}],
                "spleen": [{"kind": "distance", "mm": 10.0}],
            },
            modality="CT",
        )


def test_ellipsoid_volume_is_the_analytic_formula():
    inputs = {
        "a": [{"kind": "distance", "mm": 20.0}],
        "b": [{"kind": "distance", "mm": 10.0}],
        "c": [{"kind": "distance", "mm": 5.0}],
    }
    result = calculate("ellipsoid_volume", inputs)
    assert result.value == pytest.approx(np.pi / 6 * 20 * 10 * 5)
    assert result.formula == "π/6 · a · b · c"


def test_adrenal_washout_reports_both_numbers():
    inputs = {
        "unenhanced": [{"kind": "roi", "mean": 10.0}],
        "enhanced": [{"kind": "roi", "mean": 110.0}],
        "delayed": [{"kind": "roi", "mean": 50.0}],
    }
    result = calculate("adrenal_washout", inputs, modality="CT")
    assert result.value == pytest.approx(60.0)  # (110-50)/(110-10)
    assert any("relative" in note for note in result.notes)


def test_every_calculator_name_is_callable_or_says_why_not():
    """A spec without an implementation is a silent trap for an agent."""
    import inspect

    source = inspect.getsource(calculate)
    for name in SPECS:
        if name == "sum_of_diameters":
            assert f'"{name}"' in source
            continue
        assert f'"{name}"' in source, f"{name} is listed but not implemented"


# -- key images and the measurement table through the session -------------


def test_the_measurement_table_lists_every_measurement_of_a_study(
    target, artifacts, settings
):
    from radion.mcp.session import HarnessSession

    session = HarnessSession(settings, data_class=lambda _uid: "public")
    measured = measure_mask(
        _box(target.geometry, (50, 100, 100), (52, 149, 149)), target.geometry
    )
    measurement_id = session.remember_measurement(target.study.study_uid, measured)
    rows = session.measurement_table(target.study.study_uid)
    assert any(row["measurement_id"] == measurement_id for row in rows)
    assert all(row["unit"] for row in rows)
    # Another study's table must not show it.
    assert session.measurement_table("other-study") == []


# -- the NIfTI-derived CT writer -----------------------------------------


def test_a_ct_series_written_from_nifti_round_trips_hu_exactly(tmp_path):
    """The oracle cannot catch a HU sign error: it reads back through the same
    convention that wrote the file. A known HU value read back through pydicom
    is the only independent check, so it lives here."""
    import numpy as np
    from pydicom import dcmread

    from radion.bench.build_ct import _write_dicom_series

    # Values chosen so the *stored-space* clip is what is tested, not just the
    # sign: 40000 HU is outside the int16 stored range once the -1024 offset is
    # added, so a writer that clips in HU space and then offsets would saturate
    # here and be caught. 45 HU checks the ordinary path and -1024 the air floor.
    volume = np.zeros((8, 6, 4), dtype=np.float32)  # (cols, rows, slices)
    volume[:, :, 0] = -1024.0  # air: the floor of the range
    volume[:, :, 1] = 45.0  # soft tissue: the ordinary path
    volume[:, :, 2] = 2000.0  # dense bone
    volume[:, :, 3] = 40000.0  # beyond int16 once offset: must saturate, not wrap
    written = _write_dicom_series(
        tmp_path / "series",
        volume,
        spacing=(1.0, 1.0, 2.0),
        orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin=(0.0, 0.0, 0.0),
        study_uid="1.2.826.0.1.3680043.10.9999.1",
        series_uid="1.2.826.0.1.3680043.10.9999.1.1",
        frame_uid="1.2.826.0.1.3680043.10.9999.1.2",
        description="HU round trip",
        modality="CT",
    )
    # 40000 HU exceeds the stored maximum (32767), so it must come back as the
    # saturation value, 32767 - 1024 = 31743. A writer that clipped in HU space
    # would give 30719 - 1024 = 29695 instead, and that is the bug this catches.
    expected = (-1024.0, 45.0, 2000.0, 31743.0)
    for index, want in enumerate(expected):
        dataset = dcmread(str(written / f"slice_{index:04d}.dcm"))
        hu = (
            dataset.pixel_array.astype(float) * float(dataset.RescaleSlope)
            + float(dataset.RescaleIntercept)
        )
        assert float(np.unique(hu)[0]) == pytest.approx(want), (
            f"slice {index} reads {np.unique(hu)}, expected {want}"
        )
    # Dimensionality is the other half: rows and columns must match the geometry
    # the pack derives with, or every measurement is transposed.
    dataset = dcmread(str(written / "slice_0000.dcm"))
    assert dataset.Rows == volume.shape[1]
    assert dataset.Columns == volume.shape[0]


def test_no_length_tool_answers_in_millimetres_without_pixel_spacing(phantom_dir, settings):
    del settings
    from radion.mcp.tools import ToolRefusal, _spacing_check

    loaded = load_target(DirectorySource(phantom_dir))
    values = np.zeros((1, 64, 64), dtype=np.float32)
    for projection in (True, False):
        target = HarnessTarget(
            study=loaded.study,
            series=loaded.series,
            geometry=_geometry(slices=1, spacing_known=False),
            instances=("1.2.3",),
            array=values,
            projection=projection,
        )
        with pytest.raises(ToolRefusal) as refused:
            _spacing_check(target)
        assert "pixel" in str(refused.value).lower() or getattr(refused.value, "code", "") == "no_spacing"
    known = HarnessTarget(
        study=loaded.study,
        series=loaded.series,
        geometry=_geometry(slices=1, spacing_known=True),
        instances=("1.2.3",),
        array=values,
        projection=False,
    )
    _spacing_check(known)


def test_session_export_refuses_a_size_without_pixel_spacing():
    from radion.service import ServiceError, refuse_sizes_without_spacing

    unknown = _geometry(slices=4, spacing_known=False)
    known = _geometry(slices=4, spacing_known=True)
    sized = [("m1", {"kind": "distance", "mm": 12.0}), ("m2", {"kind": "angle", "degrees": 30.0})]
    with pytest.raises(ServiceError, match="pixel spacing") as refused:
        refuse_sizes_without_spacing(sized, unknown)
    assert "m1" in str(refused.value) and "m2" not in str(refused.value)
    # angles, ratios and density readings carry no length unit and still export
    refuse_sizes_without_spacing([("m2", {"kind": "angle", "degrees": 30.0}), ("m3", {"kind": "roi", "mean": 40.0})], unknown)
    refuse_sizes_without_spacing(sized, known)
    for kind in ("bidimensional", "mask", "area"):
        with pytest.raises(ServiceError):
            refuse_sizes_without_spacing([("m4", {"kind": kind})], unknown)
