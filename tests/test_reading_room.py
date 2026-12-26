"""Reading Room (B7), built-in runner, NIfTI/zip upload, site packs, and new T1 tools."""

from __future__ import annotations

import gzip
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from radion.config import Settings, reset_settings_cache
from radion.dicom.ingest import DirectorySource
from radion.harness import load_target
from radion.mcp.session import HarnessSession
from radion.mcp.tools import HarnessTools, ToolRefusal
from radion.storage.artifacts import ArtifactStore

pytestmark = pytest.mark.slow


def _make_nifti1_bytes(
    arr_xyz: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] = (1.0, 1.0, 2.0),
    sform_code: int = 1,
    spatial_unit_code: int = 2,  # 2 = mm, 0 = unknown
    gzipped: bool = True,
) -> bytes:
    nx, ny, nz = arr_xyz.shape
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)  # sizeof_hdr
    struct.pack_into("<8h", header, 40, 3, nx, ny, nz, 1, 1, 1, 1)  # dim
    struct.pack_into("<2h", header, 70, 16, 32)  # datatype=float32, bitpix=32
    struct.pack_into(
        "<8f", header, 76, 1.0, spacing_mm[0], spacing_mm[1], spacing_mm[2], 0.0, 0.0, 0.0, 0.0
    )
    struct.pack_into("<f", header, 108, 352.0)  # vox_offset
    struct.pack_into("<2f", header, 112, 1.0, 0.0)  # scl_slope, scl_inter
    struct.pack_into("<B", header, 123, spatial_unit_code)  # xyzt_units
    struct.pack_into("<2h", header, 252, 0, sform_code)  # qform_code, sform_code
    if sform_code > 0:
        struct.pack_into("<4f", header, 280, spacing_mm[0], 0.0, 0.0, -50.0)
        struct.pack_into("<4f", header, 296, 0.0, spacing_mm[1], 0.0, -50.0)
        struct.pack_into("<4f", header, 312, 0.0, 0.0, spacing_mm[2], -20.0)
    header[344:348] = b"n+1\x00"
    payload = bytes(header) + np.asarray(arr_xyz, dtype="<f4").tobytes(order="F")
    return gzip.compress(payload) if gzipped else payload


# -- T1 tools & MCP inline-image ledger regression --------------------------


def test_t1_cobb_four_point_bidimensional_find_extreme_and_map_point(
    analysis_run, phantom_dir, tmp_path
):
    target = load_target(DirectorySource(phantom_dir))
    evidence = analysis_run.bundle.model_dump(mode="json")
    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
        mcp_allow_writes=True,
    )
    session = HarnessSession(
        settings,
        data_class=lambda _uid: "public",
        artifacts=ArtifactStore(analysis_run.artifacts_dir),
        target_loader=lambda _uid: target,
        evidence_loader=lambda _uid: evidence,
    )
    tools = HarnessTools(session)
    uid = target.study.study_uid

    # 1. 4-point bidimensional caliper: orthogonal lines succeed; non-orthogonal refuses
    bi = tools.measure_bidimensional(
        uid,
        points=((20.0, 30.0, 10.0), (40.0, 30.0, 10.0), (30.0, 22.0, 10.0), (30.0, 38.0, 10.0)),
        frame="voxel",
    )
    assert bi.measurement_id.startswith("meas_")
    assert bi.measurement.long_mm > 0 and bi.measurement.short_mm > 0

    with pytest.raises(Exception, match="within 10°"):
        tools.measure_bidimensional(
            uid,
            points=((20.0, 30.0, 10.0), (40.0, 30.0, 10.0), (20.0, 30.0, 10.0), (40.0, 32.0, 10.0)),
            frame="voxel",
        )

    # 2. Cobb angle: 30 deg endplate tilt
    cobb_res = tools.measure_cobb(
        uid,
        line1=((10.0, 10.0, 5.0), (30.0, 10.0, 5.0)),
        line2=((10.0, 20.0, 5.0), (30.0, 20.0, 5.0)),
        frame="voxel",
    )
    assert abs(cobb_res.measurement.degrees - 0.0) < 1e-4

    # 3. find_extreme on an observation mask
    obs = next(o for o in evidence["observations"] if (o.get("geometry") or {}).get("mask"))
    largest = tools.find_extreme(uid, observation_id=obs["id"], what="largest_section")
    assert largest["unit"] == "mm2" and largest["value"] > 0
    brightest = tools.find_extreme(uid, observation_id=obs["id"], what="max_value")
    assert "point_mm" in brightest

    # 4. map_point within same frame of reference
    mapped = tools.map_point(
        uid,
        point=(10.0, 12.0, 5.0),
        to_series=target.series.series_uid,
        frame="voxel",
    )
    assert mapped["in_bounds"] is True
    with pytest.raises(ToolRefusal):
        tools.map_point(uid, point=None, to_series=target.series.series_uid)


def test_mcp_inline_render_view_inside_open_benchmark_run_records_descriptor(tmp_path):
    """Regression: render_view returns [dict, Image] in inline mode, which crashed _jsonable."""
    import anyio

    from radion.bench.build_phantom import build_phantom_pack
    from radion.bench.service import open_service
    from radion.mcp.server import build_server

    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
        bench_packs_dir=tmp_path / "packs",
        bench_private_dir=tmp_path / "private",
        mcp_toolsets="core,benchmark",
        mcp_image_mode="inline",
        api_key="test-key",
    )
    build_phantom_pack(Path(settings.bench_packs_dir) / "phantom-chest-ct", settings=settings)
    service = open_service(settings)
    server = build_server(service=service)

    task = service.pack("phantom-chest-ct").tasks[0]
    started = anyio.run(
        lambda: server.call_tool(
            "start_task",
            {"task_id": task.id, "agent_label": "inline-vision-agent", "mode": "no_hints"},
        )
    )
    run_id = json.loads(started.content[0].text)["run_id"]

    rendered = anyio.run(
        lambda: server.call_tool(
            "render_view",
            {"study_uid": task.study, "slice_index": 20, "window": "lung"},
        )
    )
    assert not rendered.is_error
    calls = service.ledger.calls(run_id)
    render_calls = [c for c in calls if c.tool == "render_view"]
    assert len(render_calls) == 1
    assert render_calls[0].result is not None
    assert render_calls[0].result["view_id"].startswith("view_")
    service.abandon("default")


def test_external_mcp_session_streams_into_study_ledger_without_polluting_scorecard(
    analysis_run, phantom_dir, tmp_path
):
    import anyio

    from radion.bench.ledger import JsonlLedger
    from radion.mcp.server import build_server

    target = load_target(DirectorySource(phantom_dir))
    evidence = analysis_run.bundle.model_dump(mode="json")
    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
        mcp_allow_writes=True,
    )
    study_ledger = JsonlLedger(tmp_path / "study-ledger")
    session = HarnessSession(
        settings,
        data_class=lambda _uid: "public",
        artifacts=ArtifactStore(analysis_run.artifacts_dir),
        target_loader=lambda _uid: target,
        evidence_loader=lambda _uid: evidence,
    )
    server = build_server(session, study_ledger=study_ledger)
    uid = target.study.study_uid

    view_res = anyio.run(
        lambda: server.call_tool("render_view", {"study_uid": uid, "slice_index": 25, "window": "lung"})
    )
    view_id = json.loads(view_res.content[0].text)["view_id"]

    anyio.run(
        lambda: server.call_tool(
            "propose_finding",
            {
                "study_uid": uid,
                "concept": {"system": "SCT", "code": "786838002", "display": "Nodule of lung"},
                "view_refs": [view_id],
                "text": "Candidate opacity inspected on slice 25.",
            },
        )
    )
    runs = study_ledger.runs_for_study(uid)
    assert len(runs) == 1
    assert runs[0].task_id == ""
    assert len(runs[0].findings) == 1
    assert len(study_ledger.calls(runs[0].run_id)) == 2


# -- End-to-end Reading Room HTTP + Runner + Review + Site Pack + NIfTI ------


@pytest.fixture
def rr_client(monkeypatch, db_url, phantom_dir, tmp_path):
    monkeypatch.setenv("RADION_DATABASE_URL", db_url)
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(phantom_dir.parent))
    monkeypatch.setenv("RADION_BENCH_PACKS_DIR", str(tmp_path / "packs"))
    monkeypatch.setenv("RADION_BENCH_PRIVATE_DIR", str(tmp_path / "bench-private"))
    monkeypatch.setenv("RADION_API_KEY", "rr-secret")
    monkeypatch.delenv("RADION_CONSOLE_PASSWORD", raising=False)
    monkeypatch.setenv("RADION_LLM_MODEL", "")
    reset_settings_cache()
    from radion.api.app import create_app

    with TestClient(create_app()) as c:
        c.headers.update({"X-API-Key": "rr-secret"})
        yield c
    reset_settings_cache()


@pytest.mark.flaky
def test_reading_room_end_to_end_upload_run_sse_correct_and_report(rr_client, phantom_dir):
    # 1. Zip the phantom DICOM directory and upload via POST /api/v1/studies/upload
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        for dcm_path in sorted(phantom_dir.glob("*.dcm")):
            zf.write(dcm_path, arcname=dcm_path.name)
    upload_res = rr_client.post(
        "/api/v1/studies/upload",
        files=[("files", ("phantom.zip", zip_buf.getvalue(), "application/zip"))],
        data={"analyse": "false"},
    )
    assert upload_res.status_code == 200, upload_res.text
    uploaded = upload_res.json()
    study_uid = uploaded["study_uid"]
    assert uploaded["data_class"] == "restricted"

    # Run synchronous pipeline analysis so findings + masks exist
    an_res = rr_client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    assert an_res.status_code == 200, an_res.text

    # 2. Start a built-in runner run (with no LLM configured -> records fallback to scripted)
    run_res = rr_client.post(
        f"/api/v1/studies/{study_uid}/runs",
        json={"agent": "runner", "request": "Full systematic read"},
        params={"sync": True},
    )
    assert run_res.status_code == 200, run_res.text
    run_data = run_res.json()
    run_id = run_data["run_id"]
    assert run_data["status"] == "answered"
    assert run_data["fallback"]  # honestly records fallback when no LLM is configured
    # Issue #18: the scripted answer is labelled as such, not as the model's.
    assert "scripted policy" in (run_data["note"] or "")
    if run_data.get("report"):
        assert run_data["report"]["answered_by"] == "scripted_policy"
    assert len(run_data["findings"]) >= 1

    second_run = rr_client.post(
        f"/api/v1/studies/{study_uid}/runs",
        json={"agent": "scripted", "request": "Check lung parenchyma and pleura"},
        params={"sync": True},
    )
    assert second_run.status_code == 200, second_run.text
    second_run_id = second_run.json()["run_id"]
    compare = rr_client.get(
        f"/api/v1/studies/{study_uid}/runs/compare",
        params=[("run_id", run_id), ("run_id", second_run_id)],
    )
    assert compare.status_code == 200, compare.text
    assert compare.json()["run_ids"] == [run_id, second_run_id]
    assert "tool_difference" in compare.json()
    assert rr_client.get(
        f"/api/v1/studies/{study_uid}/runs/compare",
        params=[("run_id", "missing"), ("run_id", second_run_id)],
    ).status_code == 404
    assert rr_client.get(
        f"/api/v1/studies/{study_uid}/runs/compare", params={"run_id": run_id}
    ).status_code == 422
    assert rr_client.get(
        f"/api/v1/studies/{study_uid}/runs/compare",
        params=[("run_id", run_id), ("run_id", second_run_id), ("run_id", "third")],
    ).status_code == 422

    # 3. SSE endpoint emits recorded steps + findings + done
    sse_res = rr_client.get(f"/api/v1/runs/{run_id}/events")
    assert sse_res.status_code == 200
    assert "event: step" in sse_res.text
    assert "event: done" in sse_res.text

    # 4. Radiologist uses the hand instrument palette on the same study
    dist_res = rr_client.post(
        f"/api/v1/studies/{study_uid}/tools/measure_distance",
        json={"p1": [20, 20, 15], "p2": [34, 20, 15], "frame": "voxel"},
    )
    assert dist_res.status_code == 200, dist_res.text
    manual_meas_id = dist_res.json()["measurement_id"]
    assert manual_meas_id.startswith("meas_")

    # 5. Radiologist corrects the first finding with their manual measurement -> builds site pack
    first_finding = run_data["findings"][0]
    rev_res = rr_client.post(
        f"/api/v1/findings/{first_finding['finding_id']}/review",
        json={
            "run_id": run_id,
            "study_uid": study_uid,
            "action": "correct",
            "measurement_id": manual_meas_id,
            "reviewer": "dr.silva",
            "concept": first_finding["concept"],
            "note": "Outer-to-outer border remeasured on lung window",
        },
    )
    assert rev_res.status_code == 200, rev_res.text
    rev_body = rev_res.json()
    assert rev_body["review"]["reviewer"] == "dr.silva"
    assert rev_body["site_pack"]["pack_id"] == "site-reviewed"
    assert rev_body["site_pack"]["tasks"] >= 1

    # 6. Structured linked report in English and Portuguese (never "normal")
    rep_en = rr_client.get(f"/api/v1/studies/{study_uid}/report?language=en&run_id={run_id}").json()
    assert "dr.silva" in json.dumps(rep_en)
    assert "normal" not in json.dumps(rep_en).lower()

    rep_pt = rr_client.get(f"/api/v1/studies/{study_uid}/report?language=pt&run_id={run_id}").json()
    assert rep_pt["language"] == "pt"
    assert "normal" not in json.dumps(rep_pt).lower()

    save_rep = rr_client.post(
        f"/api/v1/studies/{study_uid}/report",
        json={"language": "pt", "run_id": run_id, "reviewer": "dr.silva"},
    )
    assert save_rep.status_code == 200

    # 7. All Reading Room HTML screens render cleanly with dark reading-room chrome
    for page_path in (
        "/worklist",
        f"/studies/{study_uid}",
        f"/runs/{run_id}/replay",
        "/scorecard",
        "/connect",
    ):
        html_res = rr_client.get(page_path)
        assert html_res.status_code == 200, page_path
        assert 'data-theme="dark"' in html_res.text
        if page_path == f"/studies/{study_uid}":
            assert "Compare selected" in html_res.text
            assert 'id="session-checklist"' in html_res.text


def test_nifti_import_validates_units_and_affine_and_refuses_dicom_export(rr_client):
    vol = np.linspace(-800.0, 200.0, 16 * 16 * 12, dtype=np.float32).reshape((16, 16, 12))

    # Missing spatial units -> refused with explicit reason
    bad_units = _make_nifti1_bytes(vol, spatial_unit_code=0)
    r_bad_u = rr_client.post(
        "/api/v1/studies/import-nifti",
        files={"file": ("bad_units.nii.gz", bad_units, "application/gzip")},
        data={"modality": "CT"},
    )
    assert r_bad_u.status_code == 400
    assert "spatial units" in r_bad_u.json()["detail"]

    # Missing sform and qform -> refused
    bad_aff = _make_nifti1_bytes(vol, sform_code=0)
    r_bad_a = rr_client.post(
        "/api/v1/studies/import-nifti",
        files={"file": ("bad_aff.nii.gz", bad_aff, "application/gzip")},
        data={"modality": "CT"},
    )
    assert r_bad_a.status_code == 400
    assert "sform_code" in r_bad_a.json()["detail"]

    # Valid NIfTI -> imports, renders, measures, and refuses export_annotations
    good = _make_nifti1_bytes(vol, spacing_mm=(1.5, 1.5, 2.5), sform_code=1, spatial_unit_code=2)
    r_ok = rr_client.post(
        "/api/v1/studies/import-nifti",
        files={"file": ("brain.nii.gz", good, "application/gzip")},
        data={"modality": "MR", "description": "Research MR NIfTI"},
    )
    assert r_ok.status_code == 200, r_ok.text
    nifti_uid = r_ok.json()["study_uid"]
    assert r_ok.json()["from_dicom"] is False

    rendered = rr_client.post(
        f"/api/v1/studies/{nifti_uid}/tools/render_view",
        json={"slice_index": 6, "window": "auto"},
    )
    assert rendered.status_code == 200
    assert rendered.json()["view_url"].startswith("/agent/views/")

    measured = rr_client.post(
        f"/api/v1/studies/{nifti_uid}/tools/measure_distance",
        json={"p1": [2, 2, 6], "p2": [12, 2, 6], "frame": "voxel"},
    )
    assert measured.status_code == 200
    assert abs(measured.json()["mm"] - 15.0) < 0.05

    export_refused = rr_client.post(
        f"/api/v1/studies/{nifti_uid}/tools/export_annotations",
        json={},
    )
    assert export_refused.status_code == 422
    assert "did not come from DICOM" in json.dumps(export_refused.json())


def test_enhanced_multiframe_dicom_loads_identically_to_classic_series(phantom_dir, tmp_path):
    """P2 / B6: single-file Enhanced CT with PerFrameFunctionalGroupsSequence."""
    from pydicom import dcmread
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    from radion.dicom.ingest import load_study

    classic_bundle = load_study(DirectorySource(phantom_dir))
    classic_vol = next(iter(classic_bundle.volumes.values()))

    # Build a single-instance Enhanced CT carrying all slices in one PixelData array
    classic_files = sorted(phantom_dir.glob("*.dcm"))
    classic_datasets = [dcmread(p) for p in classic_files]
    classic_datasets.sort(key=lambda d: float(d.ImagePositionPatient[2]))

    sop_uid = generate_uid()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2.1"  # Enhanced CT Image Storage
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    first = classic_datasets[0]
    enh_dir = tmp_path / "enhanced_ct"
    enh_dir.mkdir(parents=True, exist_ok=True)
    ds = FileDataset(str(enh_dir / "enhanced.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = first.StudyInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = first.FrameOfReferenceUID
    ds.Modality = "CT"
    ds.StudyDescription = "Enhanced Multi-frame CT"
    ds.SeriesDescription = "Axial Enhanced CT"
    ds.SeriesNumber = 1
    ds.InstanceNumber = 1
    ds.Rows = first.Rows
    ds.Columns = first.Columns
    ds.NumberOfFrames = len(classic_datasets)
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = first.BitsAllocated
    ds.BitsStored = first.BitsStored
    ds.HighBit = first.HighBit
    ds.PixelRepresentation = first.PixelRepresentation

    orient_item = Dataset()
    orient_item.ImageOrientationPatient = first.ImageOrientationPatient
    measures_item = Dataset()
    measures_item.PixelSpacing = first.PixelSpacing
    measures_item.SliceThickness = getattr(first, "SliceThickness", "2.0")
    pvt_item = Dataset()
    pvt_item.RescaleIntercept = getattr(first, "RescaleIntercept", "-1024")
    pvt_item.RescaleSlope = getattr(first, "RescaleSlope", "1")
    pvt_item.RescaleType = "HU"

    shared_item = Dataset()
    shared_item.PlaneOrientationSequence = Sequence([orient_item])
    shared_item.PixelMeasuresSequence = Sequence([measures_item])
    shared_item.PixelValueTransformationSequence = Sequence([pvt_item])
    ds.SharedFunctionalGroupsSequence = Sequence([shared_item])

    per_frame_items = []
    frames = []
    for slc in classic_datasets:
        pos_item = Dataset()
        pos_item.ImagePositionPatient = slc.ImagePositionPatient
        fg = Dataset()
        fg.PlanePositionSequence = Sequence([pos_item])
        per_frame_items.append(fg)
        frames.append(slc.pixel_array)
    ds.PerFrameFunctionalGroupsSequence = Sequence(per_frame_items)
    ds.PixelData = np.stack(frames, axis=0).tobytes()
    ds.save_as(enh_dir / "enhanced.dcm", enforce_file_format=True)

    enh_bundle = load_study(DirectorySource(enh_dir))
    assert len(enh_bundle.volumes) == 1
    enh_vol = next(iter(enh_bundle.volumes.values()))
    assert enh_vol.shape == classic_vol.shape
    assert np.allclose(enh_vol.array, classic_vol.array)
    assert enh_vol.geometry.origin == classic_vol.geometry.origin
    assert abs(enh_vol.geometry.slice_spacing_mm - classic_vol.geometry.slice_spacing_mm) < 1e-5


def test_codex_review_regressions_url_host_dataclass_reformat_and_series_target(
    store, phantom_dir, tmp_path
):
    """Regression coverage for PR #8 Codex review findings."""
    from radion.agent.runner import _is_local_url

    # 1. Hostname parsing: spoofed subdomains/paths must never pass as local
    assert _is_local_url("http://localhost:11434/v1") is True
    assert _is_local_url("http://127.0.0.1:8000/v1") is True
    assert _is_local_url("http://[::1]:8000/v1") is True
    assert _is_local_url("https://localhost.example.com/v1") is False
    assert _is_local_url("https://example.com/localhost/v1") is False
    assert _is_local_url("ftp://localhost/v1") is False

    # 2. Unclassified studies default to restricted regardless of free-text StudyDescription
    uid = "1.2.826.0.1.3680043.10.3397.999999991"
    store.upsert_study(
        {
            "study_uid": uid,
            "study_date": "20261117",
            "description": "Clinical Chest CT with radion phantom keyword",
            "modality": "CT",
            "body_region": "chest",
            "primary_series_uid": "1.2.3.1",
            "classification": "{}",
            "series": "[]",
        }
    )
    row = store.get_study(uid)
    assert row is not None
    assert row["data_class"] == "restricted"

    # 3. Coronal & sagittal reformats populate patient_point_at and round-trip to marks
    from dataclasses import replace

    target_a = load_target(DirectorySource(phantom_dir))
    geom_b = replace(target_a.geometry, row_spacing_mm=2.5, col_spacing_mm=2.5, slice_spacing_mm=4.0)
    series_b = target_a.series.model_copy(update={"series_uid": "1.2.300.2"})
    target_b = replace(target_a, series=series_b, geometry=geom_b)
    by_series = {target_a.series.series_uid: target_a, "1.2.300.2": target_b}
    study_uid = target_a.study.study_uid

    class _MultiSession(HarnessSession):
        def target(self, s_uid: str, *, series_uid: str | None = None):  # type: ignore[override]
            return by_series[series_uid or target_a.series.series_uid]

    session = _MultiSession(
        Settings(_env_file=None, mcp_allow_writes=True, work_dir=tmp_path / "work2"),
        store=None,
        artifacts=ArtifactStore(tmp_path / "artifacts2"),
        evidence_loader=lambda _u: None,
        data_class=lambda _u: "public",
    )
    tools = HarnessTools(session)

    for plane in ("axial", "coronal", "sagittal"):
        view, _ = tools.render_view(study_uid, plane=plane, window="lung")
        aff = view.patient_point_at
        assert aff is not None
        px_x, px_y = view.width_px * 0.25, view.height_px * 0.6
        o = aff["pixel_origin"]
        cs = aff["column_step_mm"]
        rs = aff["row_step_mm"]
        pt_mm = (
            o["x"] + px_x * cs[0] + px_y * rs[0],
            o["y"] + px_x * cs[1] + px_y * rs[1],
            o["z"] + px_x * cs[2] + px_y * rs[2],
        )
        marked_view, _ = tools.render_view(study_uid, plane=plane, window="lung", marks_mm=(pt_mm,))
        mk_px = marked_view.marks[0]["pixel"]
        assert abs(mk_px["column"] - px_x) < 0.15
        assert abs(mk_px["row"] - px_y) < 0.15

    # 4. Measuring with a secondary-series view_id or series_uid uses that series's geometry
    sec_view, _ = tools.render_view(study_uid, series_uid="1.2.300.2", slice_index=5, window="lung")
    d_sec = tools.measure_distance(
        study_uid, p1=(0.0, 0.0, 5.0), p2=(10.0, 0.0, 5.0), frame="voxel", view_id=sec_view.view_id
    )
    # Secondary series has 2.5 mm col spacing -> 10 voxels = 25.0 mm
    assert abs(d_sec.measurement.mm - 25.0) < 1e-4

    # 5. Site-reviewed private pack resolves uploaded local study via load_task_target
    from radion.bench.runtime import load_task_target
    from radion.bench.site_pack import build_site_pack

    local_study_dir = tmp_path / "work2" / "local_studies" / study_uid
    local_study_dir.mkdir(parents=True, exist_ok=True)
    for idx, dcm in enumerate(sorted(phantom_dir.glob("*.dcm"))):
        (local_study_dir / f"{idx:04d}.dcm").write_bytes(dcm.read_bytes())

    store.save_review(
        run_id="run_site_test",
        study_uid=study_uid,
        finding_id="fnd_site_1",
        action="correct",
        reviewer="dr.silva",
        measurement_id=d_sec.measurement_id,
        measurement={"kind": "distance", "mm": 12.5},
        concept={"code": "427359005", "display": "Nodule of lung"},
    )
    pack_settings = Settings(
        _env_file=None,
        work_dir=tmp_path / "work2",
        bench_packs_dir=tmp_path / "packs2",
        bench_private_dir=tmp_path / "private2",
    )
    site_pack = build_site_pack(store, settings=pack_settings)
    assert site_pack is not None
    loaded_site_target = load_task_target(study_uid, pack_settings, site_pack)
    assert loaded_site_target.study.study_uid == study_uid


def test_nifti_small_intensity_range_preserves_rescale_slope(rr_client):
    """MR NIfTI volumes spanning 0..0.001 must retain scientific-notation RescaleSlope."""
    vol = np.linspace(0.0, 0.001, 16 * 16 * 12, dtype=np.float32).reshape((16, 16, 12))
    raw = _make_nifti1_bytes(vol, spacing_mm=(1.0, 1.0, 2.0), sform_code=1, spatial_unit_code=2)
    res = rr_client.post(
        "/api/v1/studies/import-nifti",
        files={"file": ("adc_map.nii.gz", raw, "application/gzip")},
        data={"modality": "MR", "description": "ADC 0..0.001"},
    )
    assert res.status_code == 200, res.text
    uid = res.json()["study_uid"]

    # Measure spherical ROI near volume center; reconstructed intensities must stay in [0, 0.001]
    d = rr_client.post(
        f"/api/v1/studies/{uid}/tools/measure_distance",
        json={"p1": [8, 8, 6], "p2": [8, 8, 6], "frame": "voxel"},
    ).json()
    roi = rr_client.post(
        f"/api/v1/studies/{uid}/tools/measure_roi",
        json={"center_mm": d["p1_mm"], "radius_mm": 4.0},
    )
    assert roi.status_code == 200, roi.text
    stats = roi.json()
    assert 0.0 <= stats["minimum"] <= 0.0011
    assert 0.0002 <= stats["mean"] <= 0.0008
    assert 0.0003 <= stats["maximum"] <= 0.0011


def test_accept_finding_recovers_original_measurement_and_exports_manual_annotations(rr_client, phantom_dir):
    """Accepting a measured finding persists its measurement into site-reviewed, and export_annotations exports manual calipers."""
    from pathlib import Path

    from pydicom import dcmread

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        for dcm_path in sorted(phantom_dir.glob("*.dcm")):
            zf.write(dcm_path, arcname=dcm_path.name)
    up = rr_client.post(
        "/api/v1/studies/upload",
        files=[("files", ("phantom_accept.zip", zip_buf.getvalue(), "application/zip"))],
        data={"analyse": "false"},
    ).json()
    study_uid = up["study_uid"]

    # Run automated pipeline + scripted agent run
    rr_client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    run_data = rr_client.post(
        f"/api/v1/studies/{study_uid}/runs",
        json={"agent": "scripted", "request": "Full systematic read"},
        params={"sync": True},
    ).json()
    run_id = run_data["run_id"]
    measured_finding = next(f for f in run_data["findings"] if f.get("measurement_ids"))

    # 1. Accept without supplying measurement_id or point_mm -> recovers finding's original measurement + point_mm
    acc_res = rr_client.post(
        f"/api/v1/findings/{measured_finding['finding_id']}/review",
        json={
            "run_id": run_id,
            "study_uid": study_uid,
            "action": "accept",
            "reviewer": "dr.costa",
            "concept": measured_finding["concept"],
        },
    )
    assert acc_res.status_code == 200, acc_res.text
    acc_body = acc_res.json()
    assert acc_body["review"]["measurement_id"] == measured_finding["measurement_ids"][0]
    assert isinstance(acc_body["review"]["measurement"], dict)
    assert isinstance(acc_body["review"]["point_mm"], list) and len(acc_body["review"]["point_mm"]) == 3
    assert acc_body["site_pack"] is not None
    assert acc_body["site_pack"]["tasks"] >= 2  # both measure and locate tasks compiled

    # 2. Reviewer makes a distinct hand caliper measurement (27.0 mm) and exports manual annotations
    caliper = rr_client.post(
        f"/api/v1/studies/{study_uid}/tools/measure_distance",
        json={"p1": [10, 20, 15], "p2": [37, 20, 15], "frame": "voxel"},
    ).json()
    caliper_id = caliper["measurement_id"]
    expected_mm = caliper["mm"]

    exp_res = rr_client.post(
        f"/api/v1/studies/{study_uid}/tools/export_annotations",
        json={"measurement_ids": [caliper_id], "stow": False},
    )
    assert exp_res.status_code == 200, exp_res.text
    exp_body = exp_res.json()
    assert exp_body["sr_instance_uid"]
    assert exp_body["seg_instance_uids"] == []  # only the hand caliper was requested, not the old automated SEGs

    sr_files = list(Path(exp_body["directory"]).glob("sr_*.dcm"))
    assert len(sr_files) == 1
    sr_ds = dcmread(sr_files[0])
    sr_text = str(sr_ds)
    assert caliper_id in sr_text
    assert f"{expected_mm:.1f}" in sr_text

    # 3. Reviewer also segments a seed region and exports both caliper + mask
    seg_seed_mm = measured_finding.get("point_mm") or acc_body["review"]["point_mm"]
    seg_res = rr_client.post(
        f"/api/v1/studies/{study_uid}/tools/segment_region",
        json={"seed_mm": seg_seed_mm, "hu_min": -950.0, "hu_max": 350.0, "max_radius_mm": 12.0},
    )
    assert seg_res.status_code == 200, seg_res.text
    seg_payload = seg_res.json()
    exp_both = rr_client.post(
        f"/api/v1/studies/{study_uid}/tools/export_annotations",
        json={
            "measurement_ids": [caliper_id, seg_payload["measurement_id"]],
            "mask_ids": [seg_payload["mask_id"]],
            "stow": False,
        },
    )
    assert exp_both.status_code == 200, exp_both.text
    both_body = exp_both.json()
    assert len(both_body["seg_instance_uids"]) == 1
    assert both_body["sr_instance_uid"]




def test_study_state_reports_the_bundle_the_page_should_show(rr_client, phantom_dir):
    # The reading room polls this to notice that an analysis landed after the page
    # was rendered. It must answer without the API key (a workstation has none) and
    # it must change exactly when there is something new to show.
    no_key = {"X-API-Key": ""}

    missing = rr_client.get("/ui/studies/1.2.3.4.5/state", headers=no_key)
    assert missing.status_code == 404

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as archive:
        for dicom in sorted(phantom_dir.glob("*.dcm")):
            archive.write(dicom, arcname=dicom.name)
    upload = rr_client.post(
        "/api/v1/studies/upload",
        files=[("files", ("phantom.zip", zip_buf.getvalue(), "application/zip"))],
        data={"analyse": "false"},
    )
    assert upload.status_code == 200, upload.text
    study_uid = upload.json()["study_uid"]

    empty = rr_client.get(f"/ui/studies/{study_uid}/state", headers=no_key)
    assert empty.status_code == 200
    assert set(empty.json()) == {"study_uid", "bundle_id", "evidence_digest", "analyses", "report"}
    assert empty.json()["study_uid"] == study_uid
    # Another test may have analysed the shared phantom already: no bundle, no digest.
    assert (empty.json()["evidence_digest"] is None) == (empty.json()["bundle_id"] is None)

    analysed = rr_client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    assert analysed.status_code == 200, analysed.text
    bundle_id = analysed.json()["bundle_id"]

    after = rr_client.get(f"/ui/studies/{study_uid}/state", headers=no_key)
    assert after.status_code == 200
    assert after.json()["bundle_id"] == bundle_id
    assert after.json()["analyses"] >= 1
    # The page reloads on a new digest too (a result replaced under one bundle
    # id), and what it then signs is the result its draft rendered.
    assert after.json()["evidence_digest"].startswith("sha256:")
    draft = rr_client.get(f"/ui/studies/{study_uid}/report", headers=no_key).json()
    assert draft["result"] == {"bundle_id": bundle_id, "evidence_digest": after.json()["evidence_digest"]}
    page = rr_client.get(f"/studies/{study_uid}", headers=no_key)
    assert page.status_code == 200
    assert "bundle_id: READ_RESULT ? READ_RESULT.bundle_id" in page.text


# ---------------------------------------------------------------------------
# Review gate (issue #15)
# ---------------------------------------------------------------------------


def _read(client, url: str) -> dict:
    """What a signer sends back to say which report they read."""
    draft = client.get(url).json()
    return {**draft["result"], "read_token": draft["read_token"]}


@pytest.mark.integration
@pytest.mark.postgres
def test_report_signing_is_gated_on_a_named_reviewer_and_complete_review(
    rr_client, phantom_dir, db_url
):
    from radion.config import get_settings
    from radion.service import annotations_for

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        for dcm_path in sorted(phantom_dir.glob("*.dcm")):
            zf.write(dcm_path, arcname=dcm_path.name)
    uploaded = rr_client.post(
        "/api/v1/studies/upload",
        files=[("files", ("phantom.zip", zip_buf.getvalue(), "application/zip"))],
        data={"analyse": "false"},
    ).json()
    study_uid = uploaded["study_uid"]
    analysed = rr_client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    assert analysed.status_code == 200, analysed.text
    url = f"/api/v1/studies/{study_uid}/report"
    # The phantom is shared by every test in this module: start from no report
    # and no earlier reviews, so the version and pending counts are this test's.
    from sqlalchemy import text

    from radion.storage.db import Store as _Store

    with _Store(db_url).conn() as connection:
        connection.execute(text("DELETE FROM study_reports WHERE study_uid = :u"), {"u": study_uid})
        connection.execute(text("DELETE FROM finding_reviews WHERE study_uid = :u"), {"u": study_uid})

    # No named reviewer: no signature, and no silent "local-reviewer" default.
    assert rr_client.post(url, json={"sign": True}).status_code == 422
    draft = rr_client.post(url, json={"version": 0})
    assert draft.status_code == 200, draft.text
    assert draft.json()["report"]["status"] == "draft"
    assert draft.json()["report"]["reviewer"] is None
    assert draft.json()["report"]["version"] == 1

    # A second tab still holding version 0 must not overwrite version 1.
    stale = rr_client.post(url, json={"version": 0, "reviewer": "dr.silva"})
    assert stale.status_code == 409
    assert stale.json()["detail"]["version"] == 1

    # Signing names the analysis result the reviewer read, as the draft gives it.
    read = _read(rr_client, url)
    assert read["bundle_id"] and read["evidence_digest"].startswith("sha256:")
    unbound = rr_client.post(url, json={"version": 1, "sign": True, "reviewer": "Ana Silva"})
    assert unbound.status_code == 422 and "result you read" in unbound.text
    # The console's fallback name is nobody's signature.
    placeholder = rr_client.post(url, json={"version": 1, "sign": True, "reviewer": "dr.local", **read})
    assert placeholder.status_code == 422 and "placeholder" in placeholder.text

    # Findings still pending review: signing is refused, the draft is kept.
    pending = rr_client.post(url, json={"version": 1, "sign": True, "reviewer": "Ana Silva", **read})
    assert pending.status_code == 409
    assert "pending review" in pending.text

    # Unsigned: an SR written now is preliminary.
    settings = get_settings()
    assert annotations_for(study_uid, settings)["sr_state"] == "preliminary"

    from radion.storage.db import Store

    evidence = Store(db_url).latest_run(study_uid)["evidence"]
    findings = [f["id"] for f in evidence["findings"] if f.get("presence") == "present"]

    # A review must name a finding this study's analysis (or run) really made.
    invented = rr_client.post(
        "/api/v1/findings/no-such-finding/review",
        json={"run_id": "compiler", "study_uid": study_uid, "action": "accept", "reviewer": "Ana Silva"},
    )
    assert invented.status_code == 404
    unknown_run = rr_client.post(
        f"/api/v1/findings/{findings[0]}/review",
        json={"run_id": "no-such-run", "study_uid": study_uid, "action": "accept", "reviewer": "Ana Silva"},
    )
    assert unknown_run.status_code == 404
    from radion.bench.ledger import PostgresLedger, new_run_id
    from radion.bench.models import BenchRun

    foreign = PostgresLedger(Store(db_url)).create_run(
        BenchRun(
            run_id=new_run_id(),
            study_uid="1.2.826.0.1.3680043.10.3397.999",
            agent_label="scripted",
            findings=({"finding_id": findings[0]},),
        )
    )
    cross = rr_client.post(
        f"/api/v1/findings/{findings[0]}/review",
        json={"run_id": foreign.run_id, "study_uid": study_uid, "action": "accept", "reviewer": "Ana Silva"},
    )
    assert cross.status_code == 422 and "another study" in cross.text
    for finding_id in findings:
        reviewed = rr_client.post(
            f"/api/v1/findings/{finding_id}/review",
            json={"run_id": "compiler", "study_uid": study_uid, "action": "accept", "reviewer": "Ana Silva"},
        )
        assert reviewed.status_code == 200, reviewed.text
    # Earlier tests in this module may have left an agent run that the draft
    # is written from: its findings need a review too.
    draft_run = rr_client.get(url).json()["run_id"]
    if draft_run:
        for finding in PostgresLedger(Store(db_url)).get_run(draft_run).findings:
            reviewed = rr_client.post(
                f"/api/v1/findings/{finding.get('finding_id') or finding.get('id')}/review",
                json={"run_id": draft_run, "study_uid": study_uid, "action": "accept", "reviewer": "Ana Silva"},
            )
            assert reviewed.status_code == 200, reviewed.text
    assert rr_client.get(url).json()["counts"]["pending"] == 0

    # What was read before those reviews is not what would be signed now, and
    # a client that does not say what it read cannot sign.
    unseen = rr_client.post(url, json={"version": 1, "sign": True, "reviewer": "Ana Silva", **read})
    assert unseen.status_code == 409 and "changed since you read it" in unseen.text
    read = _read(rr_client, url)
    untold = {**read, "read_token": None}
    untold = rr_client.post(url, json={"version": 1, "sign": True, "reviewer": "Ana Silva", **untold})
    assert untold.status_code == 422 and "read_token" in untold.text

    # A result other than the one the reviewer read (a re-analysis landed) is not signed.
    stale_read = {**read, "evidence_digest": "sha256:an-older-result"}
    moved = rr_client.post(url, json={"version": 1, "sign": True, "reviewer": "Ana Silva", **stale_read})
    assert moved.status_code == 409
    assert moved.json()["detail"]["code"] == "result_changed"

    signed = rr_client.post(url, json={"version": 1, "sign": True, "reviewer": "Ana Silva", **read})
    assert signed.status_code == 200, signed.text
    body = signed.json()["report"]
    assert body["status"] == "signed"
    assert body["signed_by"] == "Ana Silva"
    assert body["signed_bundle_id"] and body["signed_digest"].startswith("sha256:")
    assert annotations_for(study_uid, settings)["sr_state"] == "final"

    # Editing after signing drops the signature: the signed text is gone.
    edited = rr_client.post(url, json={"version": 2, "reviewer": "Ana Silva", "impression": ["edited"]})
    assert edited.json()["report"]["status"] == "draft"
    assert annotations_for(study_uid, settings)["sr_state"] == "preliminary"


def test_a_run_from_another_study_cannot_feed_this_report():
    from types import SimpleNamespace

    from radion.api.reading_room import build_study_report_draft

    class Ledger:
        def runs_for_study(self, study_uid, limit=10):
            return []

        def get_run(self, run_id):
            return SimpleNamespace(run_id=run_id, study_uid="9.9.9.other", findings=())

        def calls(self, run_id):
            return []

    class Store:
        def get_study(self, uid):
            return {"study_uid": uid, "modality": "CT", "body_region": "chest"}

    with pytest.raises(ValueError, match="another study"):
        build_study_report_draft(
            store=Store(), ledger=Ledger(), study_uid="1.2.3", run_id="run-of-other-study"
        )


def test_a_run_tied_to_no_study_cannot_feed_a_report():
    """A benchmark run has no study uid: its findings belong to nobody's report."""
    from types import SimpleNamespace

    from radion.api.reading_room import build_study_report_draft

    ledger = SimpleNamespace(
        runs_for_study=lambda uid, limit=10: [],
        get_run=lambda run_id: SimpleNamespace(run_id=run_id, study_uid=None, findings=()),
    )
    store = SimpleNamespace(get_study=lambda uid: {"study_uid": uid, "modality": "CT"})
    with pytest.raises(ValueError, match="another study"):
        build_study_report_draft(store=store, ledger=ledger, study_uid="1.2.3", run_id="bench-run")


@pytest.mark.integration
@pytest.mark.postgres
def test_an_agent_run_does_not_block_review_and_signature_of_the_analysis(rr_client, phantom_dir, db_url):
    """The page reviews the analysis's findings beside the agent's, on the result it shows."""
    from sqlalchemy import text

    from radion.bench.ledger import PostgresLedger, new_run_id
    from radion.bench.models import BenchRun
    from radion.storage.db import Store

    study_uid = DirectorySource(phantom_dir).study_uid
    analysed = rr_client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    assert analysed.status_code == 200, analysed.text
    store = Store(db_url)
    with store.conn() as connection:
        for table in ("study_reports", "finding_reviews"):
            connection.execute(text(f"DELETE FROM {table} WHERE study_uid = :u"), {"u": study_uid})
    # The newest agent run proposed nothing: the draft is the analysis's own.
    PostgresLedger(store).create_run(
        BenchRun(run_id=new_run_id(), study_uid=study_uid, agent_label="scripted", findings=())
    )
    url = f"/api/v1/studies/{study_uid}/report"
    read = _read(rr_client, url)
    findings = [
        f["id"] for f in store.latest_run(study_uid)["evidence"]["findings"] if f["presence"] == "present"
    ]

    def review(finding_id, digest):
        return rr_client.post(
            f"/ui/findings/{finding_id}/review",
            json={
                "run_id": "compiler", "study_uid": study_uid, "action": "accept",
                "reviewer": "Ana Silva", "evidence_digest": digest,
            },
        )

    # A click on a page that still shows an older result is not a review of this one.
    assert review(findings[0], "sha256:an-older-result").status_code == 409
    for finding_id in findings:
        assert review(finding_id, read["evidence_digest"]).status_code == 200
    counts = rr_client.get(url).json()["counts"]
    assert (counts["accepted"], counts["pending"]) == (len(findings), 0)

    # A new result under the same finding ids: the accepts do not carry over.
    with store.conn() as connection:
        connection.execute(
            text("UPDATE analysis_runs SET created_at = clock_timestamp() WHERE bundle_id = :b"),
            {"b": read["bundle_id"]},
        )
    assert rr_client.get(url).json()["counts"]["pending"] == len(findings)
    refused = rr_client.post(url, json={"version": 0, "sign": True, "reviewer": "Ana Silva", **read})
    assert refused.status_code == 409 and "pending review" in refused.text

    for finding_id in findings:
        assert review(finding_id, read["evidence_digest"]).status_code == 200
    sign = {"version": 0, "sign": True, "reviewer": "Ana Silva", "impression": []}
    # Ana rejects a finding and reads the report; someone accepts it elsewhere.
    read = _read(rr_client, url)
    assert review(findings[0], read["evidence_digest"]).status_code == 200
    unseen = rr_client.post(url, json={**sign, **read})
    assert unseen.status_code == 409 and "changed since you read it" in unseen.text
    signed = rr_client.post(url, json={**sign, **_read(rr_client, url)})
    assert signed.status_code == 200, signed.text
    # An impression the reviewer cleared is not filled in again with the machine's text.
    assert signed.json()["report"]["impression"] == []
    assert rr_client.get(url).json()["reviewed_after_save"] is False
    # Any later review: the draft says that the signature no longer stands.
    assert review(findings[0], read["evidence_digest"]).status_code == 200
    after = rr_client.get(url).json()
    assert after["reviewed_after_save"] is True
    assert (after["saved"]["status"], after["saved"]["signature_problem"]) == ("void", "reviewed")
    # An open page hears of it, and stops naming the signer.
    shown = rr_client.get(f"/ui/studies/{study_uid}/state").json()["report"]
    assert (shown["version"], shown["status"]) == (1, "void")

    # The page files the analysis's findings under the analysis, agent run or not.
    page = rr_client.get(f"/studies/{study_uid}").text
    assert 'return finding.from_analysis ? "compiler" : activeRun.run_id;' in page
    assert "return agent.concat(analysisFindings());" in page


@pytest.mark.integration
@pytest.mark.postgres
def test_a_signature_covers_what_the_signer_saw_of_an_agent_run(rr_client, phantom_dir, db_url):
    """The page shows an agent run's findings as report text: a review of one elsewhere changes it."""
    from sqlalchemy import text

    from radion.bench.ledger import PostgresLedger, new_run_id
    from radion.bench.models import BenchRun
    from radion.config import get_settings
    from radion.service import annotations_for
    from radion.storage.db import Store

    study_uid = DirectorySource(phantom_dir).study_uid
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in sorted(phantom_dir.glob("*.dcm")):
            archive.write(path, arcname=path.name)
    uploaded = rr_client.post(
        "/api/v1/studies/upload",
        files=[("files", ("phantom.zip", buffer.getvalue(), "application/zip"))],
        data={"analyse": "false"},
    )
    assert uploaded.status_code == 200, uploaded.text
    analysed = rr_client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    assert analysed.status_code == 200, analysed.text
    store = Store(db_url)
    with store.conn() as connection:
        for table in ("study_reports", "finding_reviews"):
            connection.execute(text(f"DELETE FROM {table} WHERE study_uid = :u"), {"u": study_uid})
    embolism = {"finding_id": "af-embolism", "concept": {"display": "Pulmonary embolism"}, "text": "Embolism"}
    run_id = new_run_id()
    PostgresLedger(store).create_run(
        BenchRun(run_id=run_id, study_uid=study_uid, agent_label="scripted", findings=(embolism,))
    )
    url = f"/api/v1/studies/{study_uid}/report"

    def review(finding_id, action, run, reviewer="Ana Silva"):
        answer = rr_client.post(
            f"/ui/findings/{finding_id}/review",
            json={"run_id": run, "study_uid": study_uid, "action": action, "reviewer": reviewer},
        )
        assert answer.status_code == 200, answer.text

    try:
        for finding in store.latest_run(study_uid)["evidence"]["findings"]:
            if finding["presence"] == "present":
                review(finding["id"], "accept", "compiler")
        review("af-embolism", "reject", run_id)
        read = _read(rr_client, url)
        review("af-embolism", "accept", run_id, "Rui Costa")
        sign = {"version": 0, "sign": True, "reviewer": "Ana Silva", "run_id": run_id, "impression": ["Normal"]}
        assert rr_client.post(url, json={**sign, **read}).status_code == 409
        signed = rr_client.post(url, json={**sign, **_read(rr_client, url)})
        assert signed.status_code == 200, signed.text
        assert annotations_for(study_uid, get_settings())["sr_state"] == "final"
        # And after the signature, a review of the agent's finding voids it too.
        review("af-embolism", "reject", run_id, "Rui Costa")
        assert annotations_for(study_uid, get_settings())["sr_state"] == "preliminary"
        assert rr_client.get(url).json()["saved"]["status"] == "void"
    finally:
        with store.conn() as connection:
            for table in ("study_reports", "finding_reviews"):
                connection.execute(text(f"DELETE FROM {table} WHERE study_uid = :u"), {"u": study_uid})


@pytest.mark.integration
@pytest.mark.postgres
def test_a_signature_does_not_cover_images_uploaded_again(rr_client, phantom_dir, db_url, monkeypatch):
    """Same UIDs, other patient or other pixels, or a review while the files are written."""
    import pydicom
    from sqlalchemy import text

    from radion import service
    from radion.config import get_settings
    from radion.storage.db import Store

    study_uid = DirectorySource(phantom_dir).study_uid

    def upload(change=None):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for path in sorted(phantom_dir.glob("*.dcm")):
                dataset = pydicom.dcmread(path)
                if change:
                    change(dataset)
                out = io.BytesIO()
                dataset.save_as(out)
                archive.writestr(path.name, out.getvalue())
        answer = rr_client.post(
            "/api/v1/studies/upload",
            files=[("files", ("phantom.zip", buffer.getvalue(), "application/zip"))],
            data={"analyse": "false"},
        )
        assert answer.status_code == 200, answer.text

    upload()
    analysed = rr_client.post(
        f"/api/v1/studies/{study_uid}/analyse",
        json={"source": "directory", "path": str(phantom_dir)},
        params={"sync": True},
    )
    assert analysed.status_code == 200, analysed.text
    store = Store(db_url)
    with store.conn() as connection:
        for table in ("study_reports", "finding_reviews", "bench_runs"):
            if connection.execute(text("SELECT to_regclass(:t)"), {"t": table}).scalar_one():
                connection.execute(text(f"DELETE FROM {table} WHERE study_uid = :u"), {"u": study_uid})
    present = [f["id"] for f in store.latest_run(study_uid)["evidence"]["findings"] if f["presence"] == "present"]
    for finding_id in present:
        store.save_review(
            run_id="compiler", study_uid=study_uid, finding_id=finding_id, action="accept", reviewer="Ana Silva"
        )
    url = f"/api/v1/studies/{study_uid}/report"

    def other_patient(ds) -> None:
        ds.PatientName = "Other^Person"

    # Another patient's images arrive between reading the report and signing it.
    read = _read(rr_client, url)
    upload(other_patient)
    refused = rr_client.post(url, json={"sign": True, "reviewer": "Ana Silva", **read})
    assert refused.status_code == 409 and "another patient" in refused.text
    upload()
    signed = rr_client.post(url, json={"sign": True, "reviewer": "Ana Silva", **read})
    assert signed.status_code == 200, signed.text
    # The page may print her name over this text, and over no other.
    assert rr_client.get(url).json()["is_saved_text"] is True
    assert rr_client.get(url, params={"language": "pt"}).json()["is_saved_text"] is False

    def export() -> dict:
        return service.annotations_for(study_uid, get_settings())

    assert export()["sr_state"] == "final"

    upload(other_patient)
    other = export()
    assert other["sr_state"] == "preliminary" and "another patient" in other["note"]
    # The FINAL object written before the patient was compared is gone.
    assert len(list(Path(other["directory"]).glob("sr_*.dcm"))) == 1

    def blank(ds) -> None:
        ds.PixelData = b"\0" * len(ds.PixelData)

    def wider(ds) -> None:
        ds.PixelSpacing = [2 * float(v) for v in ds.PixelSpacing]

    for change in (blank, wider):
        upload(change)
        assert "not the ones that were analysed" in export()["note"]

    upload()
    assert export()["sr_state"] == "final"
    # Someone rejects a finding while the files are being written.
    write = service.export_evidence

    def slow(*args, **kwargs):
        result = write(*args, **kwargs)
        if kwargs["release"] is not None:
            store.save_review(
                run_id="compiler", study_uid=study_uid, finding_id=present[0], action="reject", reviewer="Rui Costa"
            )
        return result

    monkeypatch.setattr(service, "export_evidence", slow)
    voided = export()
    assert voided["sr_state"] == "preliminary"
    assert len(list(Path(voided["directory"]).glob("sr_*.dcm"))) == 1

    # The same pixels analysed as another patient's: nobody has reviewed that.
    monkeypatch.setattr(service, "export_evidence", write)
    before = store.latest_run(study_uid)
    upload(other_patient)
    row = {k: before[k] for k in ("bundle_id", "study_uid", "pipeline_version", "evidence", "report", "metrics", "tool_ids", "content_key", "evidence_digest")}
    assert store.save_run(**row, images=before["images"]) == "unchanged"
    persisted = service.analyse_and_persist(
        service._resolve_study_source(study_uid, get_settings()), settings=get_settings(), store=store
    )
    assert persisted.stored == "replaced"
    assert rr_client.get(url).json()["counts"]["pending"] == len(present)
    upload()
    store.save_run(**row, images=before["images"])
