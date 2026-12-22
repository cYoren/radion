"""Ingest and classification tests: real DICOM in, validated geometry out."""

from __future__ import annotations

import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from radion.dicom.classify import classify
from radion.dicom.ingest import DirectorySource, IngestError, StudyBundle, load_series, load_study
from radion.domain.enums import BodyRegion, Modality


def test_directory_source_finds_single_study(phantom_dir):
    source = DirectorySource(phantom_dir)
    assert source.study_uid
    assert len(source.series_meta()) == 1


def test_study_bundle_has_one_volumetric_series(study_bundle: StudyBundle):
    assert len(study_bundle.volumes) == 1
    volume = next(iter(study_bundle.volumes.values()))
    assert volume.series.modality is Modality.CT
    assert volume.array.shape == (120, 512, 512)


def test_geometry_matches_dicom_headers(study_bundle: StudyBundle):
    geometry = next(iter(study_bundle.volumes.values())).geometry
    assert (geometry.rows, geometry.cols, geometry.slices) == (512, 512, 120)
    assert geometry.row_spacing_mm == pytest.approx(0.78)
    assert geometry.col_spacing_mm == pytest.approx(0.78)
    assert geometry.slice_spacing_mm == pytest.approx(1.5)
    assert geometry.orientation == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert geometry.frame_of_reference_uid


def test_slices_are_ordered_by_patient_position(study_bundle: StudyBundle):
    geometry = next(iter(study_bundle.volumes.values())).geometry
    first = geometry.voxel_to_patient(0, 0, 0)
    last = geometry.voxel_to_patient(0, 0, geometry.slices - 1)
    assert first.z < last.z, "slice axis must increase with patient z"


def test_hounsfield_units_survive_rescale(study_bundle: StudyBundle):
    volume = next(iter(study_bundle.volumes.values()))
    assert volume.array.min() < -900
    assert volume.array.max() > 200
    lung_voxels = volume.array[volume.array < -500]
    assert lung_voxels.size > 0
    assert -1000 < float(np.median(lung_voxels)) < -700


def test_instances_align_with_frames(study_bundle: StudyBundle):
    volume = next(iter(study_bundle.volumes.values()))
    assert len(volume.instances) == volume.geometry.slices


def test_missing_image_position_is_a_hard_failure(tmp_path):
    """A volume without geometry must fail loudly, not default to zeros."""
    root = tmp_path / "broken"
    root.mkdir()
    for index in range(4):
        dataset = _synthetic_instance(str(root / f"{index}.dcm"), index)
        del dataset.ImagePositionPatient
        dataset.save_as(dataset.filename, enforce_file_format=True)

    source = DirectorySource(root)
    with pytest.raises(IngestError, match="ImagePositionPatient"):
        load_series(source, source.series_meta()[0])


def test_missing_pixel_spacing_is_a_hard_failure(tmp_path):
    root = tmp_path / "broken-spacing"
    root.mkdir()
    for index in range(4):
        dataset = _synthetic_instance(str(root / f"{index}.dcm"), index)
        del dataset.PixelSpacing
        dataset.save_as(dataset.filename, enforce_file_format=True)

    source = DirectorySource(root)
    with pytest.raises(IngestError, match="PixelSpacing"):
        load_series(source, source.series_meta()[0])


def test_irregular_spacing_produces_a_warning(tmp_path):
    root = tmp_path / "irregular"
    root.mkdir()
    positions = [0.0, 1.0, 2.0, 5.0]  # a 3 mm gap
    for index, z in enumerate(positions):
        dataset = _synthetic_instance(str(root / f"{index}.dcm"), index)
        dataset.ImagePositionPatient = [0.0, 0.0, z]
        dataset.save_as(dataset.filename, enforce_file_format=True)

    source = DirectorySource(root)
    loaded = load_series(source, source.series_meta()[0])
    assert any("irregular slice spacing" in warning for warning in loaded.warnings)


def _synthetic_instance(path: str, index: int) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    dataset = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = CTImageStorage
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = "1.2.826.0.1.3680043.10.3397.900001"
    dataset.SeriesInstanceUID = "1.2.826.0.1.3680043.10.3397.900002"
    dataset.FrameOfReferenceUID = "1.2.826.0.1.3680043.10.3397.900003"
    dataset.Modality = "CT"
    dataset.InstanceNumber = index + 1
    dataset.SeriesNumber = 1
    dataset.Rows = 8
    dataset.Columns = 8
    dataset.PixelSpacing = [1.0, 1.0]
    dataset.SliceThickness = 1.0
    dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    dataset.ImagePositionPatient = [0.0, 0.0, float(index)]
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.RescaleIntercept = 0.0
    dataset.RescaleSlope = 1.0
    dataset.PixelData = np.full((8, 8), -1000, dtype=np.int16).tobytes()
    return dataset


def test_compressed_pixel_data_is_decoded(tmp_path):
    """Real archives store JPEG 2000 / JPEG-LS; ingest must not depend on luck.

    Without the pylibjpeg codecs, ``pixel_array`` raises and every compressed
    study fails at ingest with an opaque error. This round-trips a JPEG 2000
    lossless series through the real loader and checks the HU values survive.
    """
    from pydicom.uid import JPEG2000Lossless

    root = tmp_path / "j2k"
    root.mkdir()
    study_uid, series_uid = generate_uid(), generate_uid()
    values = []
    for index in range(10):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset = FileDataset(str(root / f"{index}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        dataset.SOPClassUID = CTImageStorage
        dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.FrameOfReferenceUID = generate_uid()
        dataset.Modality = "CT"
        dataset.InstanceNumber = index + 1
        dataset.SeriesNumber = 1
        dataset.Rows = dataset.Columns = 64
        dataset.PixelSpacing = [1.0, 1.0]
        dataset.SliceThickness = 1.0
        dataset.SpacingBetweenSlices = 1.0
        dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        dataset.ImagePositionPatient = [0.0, 0.0, float(index)]
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 0
        dataset.RescaleIntercept = 0.0
        dataset.RescaleSlope = 1.0
        # A per-slice value so a silent decode failure cannot pass unnoticed.
        value = 800 + index * 10
        values.append(float(value))
        dataset.PixelData = np.full((64, 64), value, dtype=np.uint16).tobytes()
        dataset.compress(JPEG2000Lossless)
        dataset.save_as(dataset.filename, enforce_file_format=True)

    source = DirectorySource(root)
    series = source.series_meta()[0]
    volume = load_series(source, series)
    assert volume.array.shape == (10, 64, 64)
    assert np.allclose(volume.array.mean(axis=(1, 2)), values), "HU values changed in the codec"


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_chest_ct_classification_is_explainable(study_context):
    classification = study_context.classification
    assert classification.modality is Modality.CT
    assert classification.body_region is BodyRegion.CHEST
    assert classification.region_confidence >= 0.9
    assert classification.is_volumetric
    assert classification.primary_series_uid
    assert any(
        "BodyPartExamined" in reason or "lung" in reason for reason in classification.reasons
    ), classification.reasons


def test_classification_records_its_reasons(study_context):
    assert len(study_context.classification.reasons) >= 3


def test_explicit_body_part_wins_over_content(phantom_dir):
    """Metadata beats the pixel heuristic, and the reason says which was used."""
    bundle = load_study(DirectorySource(phantom_dir))
    series = bundle.series[0].model_copy(
        update={"body_part": "ABDOMEN", "description": "CT abdomen"}
    )
    modified = StudyBundle(
        study_uid=bundle.study_uid,
        study_date=bundle.study_date,
        study_description="CT abdomen",
        series=(series,),
        volumes=bundle.volumes,
    )
    classification = classify(modified)
    assert classification.body_region is BodyRegion.ABDOMEN
    assert any("BodyPartExamined" in reason for reason in classification.reasons)


# ---------------------------------------------------------------------------
# Plain-image import (the "try a PNG" path)
# ---------------------------------------------------------------------------


def test_imported_raster_becomes_a_frontal_projection_without_identifiers(tmp_path):
    from PIL import Image

    from radion.dicom.import_image import write_projection_dicom

    image_path = tmp_path / "chest.png"
    array = np.full((96, 80), 120, dtype=np.uint8)
    array[20:70, 10:35] = 40
    Image.fromarray(array).save(image_path)
    out = tmp_path / "study"
    write_projection_dicom(image_path, out)

    bundle = load_study(DirectorySource(out))
    classification = classify(bundle)
    assert classification.modality is Modality.DX
    assert classification.body_region is BodyRegion.CHEST
    assert classification.is_projection is True
    volume = next(iter(bundle.volumes.values()))
    assert volume.array.shape == (1, 96, 80)
    # A plain image has no pixel spacing: sizes are pixels, and no mm scale may be drawn.
    assert volume.geometry.spacing_known is False

    import pydicom

    dataset = next(out.glob("*.dcm"))
    stored = pydicom.dcmread(dataset, stop_before_pixels=True)
    assert not stored.PatientName
    assert not stored.PatientID
    assert not hasattr(stored, "ImagerPixelSpacing")
    assert stored.ViewPosition == "PA"
    assert stored.BodyPartExamined == "CHEST"


def test_image_to_dicom_writes_exact_target_file(tmp_path):
    from PIL import Image

    from radion.dicom.import_image import image_to_dicom

    image_path = tmp_path / "chest.png"
    Image.new("L", (64, 48), 120).save(image_path)
    target = tmp_path / "wrapped" / "image.dcm"
    study_uid = image_to_dicom(image_path, target)
    assert target.is_file()
    import pydicom

    stored = pydicom.dcmread(target, stop_before_pixels=True)
    assert stored.StudyInstanceUID == study_uid
    assert stored.Modality == "DX"
    assert stored.ViewPosition == "PA"
    assert "chest.png" in stored.StudyDescription
