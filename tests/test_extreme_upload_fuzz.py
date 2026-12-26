"""Extreme tests for upload, NIfTI, zip, raster and MCP auth surfaces.

Synthetic data only. These attack the paths an authenticated uploader or a
malicious file can reach: path traversal through a DICOM StudyInstanceUID,
decompression bombs, silently dropped NIfTI dimensions, non-finite voxels
turned into a false-success import, zip entry floods and raster bombs.
"""

from __future__ import annotations

import asyncio
import gzip
import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import pytest
from PIL import Image

from radion.config import Settings
from radion.dicom.import_image import load_raster, write_projection_dicom
from radion.dicom.upload import (
    UploadError,
    _extract_zip_safely,
    ingest_uploaded_files,
    parse_nifti1,
)
from radion.mcp.auth import ApiKeyMiddleware
from radion.security import secrets_match


class _FakeStore:
    def __init__(self) -> None:
        self.studies: list[dict] = []

    def upsert_study(self, data: dict) -> None:
        self.studies.append(data)

    def audit(self, **_kwargs: object) -> None:
        pass


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        work_dir=tmp_path / "work",
        database_url="sqlite://",
        dicomweb_url="http://127.0.0.1:9/dicom-web",
    )


def _dicom_bytes(tmp_path: Path, study_uid: str) -> bytes:
    source = tmp_path / "src.png"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(source)
    out = tmp_path / "wrapped"
    write_projection_dicom(source, out)
    dataset = pydicom.dcmread(next(out.glob("*.dcm")))
    dataset.StudyInstanceUID = study_uid
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=False)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "evil_uid",
    ["../pwned", "../../pwned", "..", ".", "/tmp/radion-abs-pwn", "1.2.3/../../pwned", "a/b"],
)
def test_upload_rejects_study_uid_that_escapes_local_studies(
    tmp_path: Path, evil_uid: str
) -> None:
    # A sentinel where a traversal would land: it must survive untouched, and
    # nothing may be registered as a study.
    sentinel = tmp_path / "pwned"
    sentinel.mkdir()
    (sentinel / "keep.txt").write_text("keep")
    store = _FakeStore()
    with pytest.raises(UploadError):
        ingest_uploaded_files(
            [("x.dcm", _dicom_bytes(tmp_path, evil_uid))],
            settings=_settings(tmp_path),
            store=store,  # type: ignore[arg-type]
        )
    assert (sentinel / "keep.txt").read_text() == "keep"
    assert store.studies == []


def _nifti(
    *,
    ndim: int = 3,
    extra_dims: tuple[int, int, int, int] = (1, 1, 1, 1),
    values: np.ndarray | None = None,
    slope: float = 1.0,
) -> bytes:
    nx, ny, nz = 4, 4, 8
    raw = bytearray(352)
    struct.pack_into("<i", raw, 0, 348)
    struct.pack_into("<8h", raw, 40, ndim, nx, ny, nz, *extra_dims)
    struct.pack_into("<2h", raw, 70, 16, 32)
    struct.pack_into("<8f", raw, 76, 1, 1, 1, 1, 0, 0, 0, 0)
    struct.pack_into("<f", raw, 108, 352.0)
    struct.pack_into("<2f", raw, 112, slope, 0.0)
    raw[123] = 2
    struct.pack_into("<2h", raw, 252, 0, 1)
    struct.pack_into("<4f", raw, 280, 1, 0, 0, 0)
    struct.pack_into("<4f", raw, 296, 0, 1, 0, 0)
    struct.pack_into("<4f", raw, 312, 0, 0, 1, 0)
    raw[344:348] = b"n+1\x00"
    vals = values if values is not None else np.arange(nx * ny * nz, dtype="<f4")
    return bytes(raw) + vals.astype("<f4").tobytes()


def test_nifti_valid_volume_still_parses() -> None:
    array, _affine, _unit = parse_nifti1(_nifti())
    assert array.shape == (8, 4, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ndim": 7, "extra_dims": (1, 100, 1, 1)},
        {"ndim": 3, "extra_dims": (5, 1, 1, 1)},
        {"ndim": 4, "extra_dims": (2, 1, 1, 1)},
        {"ndim": 8, "extra_dims": (1, 1, 1, 9)},
    ],
)
def test_nifti_extra_dimensions_are_not_silently_dropped(kwargs: dict) -> None:
    with pytest.raises(UploadError):
        parse_nifti1(_nifti(**kwargs))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nifti_non_finite_voxels_are_refused(bad: float) -> None:
    values = np.zeros(128, dtype="<f4")
    values[0] = bad
    with pytest.raises(UploadError):
        parse_nifti1(_nifti(values=values))


def test_nifti_gzip_bomb_is_capped_before_full_decompression() -> None:
    bomb = gzip.compress(_nifti() + b"\x00" * (20 * 1024 * 1024), compresslevel=9)
    assert len(bomb) < 100_000
    with pytest.raises(UploadError, match="decompressed|limit"):
        parse_nifti1(bomb, filename="volume.nii.gz", max_decompressed_bytes=1_000_000)


def test_zip_entry_flood_is_refused(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for index in range(50):
            archive.writestr(f"{index}.dcm", b"x")
    with pytest.raises(UploadError, match="entries|limit"):
        _extract_zip_safely(buffer.getvalue(), tmp_path, limit_bytes=10_000_000, max_entries=10)


def test_zip_traversal_names_stay_inside(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../../evil.dcm", b"data")
        archive.writestr("/abs/evil2.dcm", b"data")
    dest = tmp_path / "dest"
    dest.mkdir()
    _extract_zip_safely(buffer.getvalue(), dest, limit_bytes=10_000_000)
    assert not (tmp_path / "evil.dcm").exists()
    assert len(list(dest.iterdir())) == 2


def test_raster_bomb_header_is_refused_before_decode(tmp_path: Path) -> None:
    # A tiny PNG whose header claims an enormous canvas.
    path = tmp_path / "bomb.png"
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(path)
    raw = bytearray(path.read_bytes())
    # IHDR width/height live at bytes 16..24; fix the chunk CRC so the header
    # parses and only the pixel count is the problem.
    import binascii

    struct.pack_into(">II", raw, 16, 12_000, 12_000)
    struct.pack_into(">I", raw, 29, binascii.crc32(bytes(raw[12:29])) & 0xFFFFFFFF)
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="pixels|too large|limit"):
        load_raster(path)


@pytest.mark.parametrize(
    "given,expected",
    [(None, "k"), ("", "k"), ("k", ""), ("k", None), ("kéy", "kéy"), ("kéy", "key")],
)
def test_secrets_match_never_raises(given: object, expected: object) -> None:
    assert secrets_match(given, expected) is (given == expected and bool(given))  # type: ignore[arg-type]


def _mcp_status(headers: list[tuple[bytes, bytes]], expected: str = "s3cret") -> int:
    seen: list[dict] = []

    async def inner(scope: dict, receive: object, send: object) -> None:
        seen.append(scope)

    async def run() -> int:
        messages: list[dict] = []

        async def send(message: dict) -> None:
            messages.append(message)

        scope = {"type": "http", "method": "POST", "headers": headers}
        await ApiKeyMiddleware(inner, expected=expected)(scope, None, send)  # type: ignore[arg-type]
        if seen:
            return 200
        return int(messages[0]["status"])

    return asyncio.run(run())


@pytest.mark.parametrize(
    "headers,want",
    [
        ([(b"x-api-key", b"s3cret")], 200),
        ([(b"authorization", b"Bearer s3cret")], 200),
        ([(b"authorization", b"bearer   s3cret  ")], 200),
        ([(b"x-api-key", b"wrong"), (b"authorization", b"Bearer s3cret")], 401),
        ([(b"x-api-key", b"s3cret\x00")], 401),
        ([(b"authorization", b"Bearer")], 401),
        ([(b"authorization", b"Basic s3cret")], 401),
        ([], 401),
    ],
)
def test_mcp_auth_contract(headers: list[tuple[bytes, bytes]], want: int) -> None:
    assert _mcp_status(headers) == want


def test_mcp_auth_empty_expected_key_fails_closed() -> None:
    assert _mcp_status([(b"x-api-key", b"")], expected="") == 401
    assert _mcp_status([(b"x-api-key", b"anything")], expected="") == 401


def test_concurrent_duplicate_uploads_all_succeed(tmp_path: Path) -> None:
    import threading

    data = _dicom_bytes(tmp_path, "1.2.3.4.5")
    settings = _settings(tmp_path)
    store = _FakeStore()
    results: list[object] = []

    def run() -> None:
        try:
            results.append(
                ingest_uploaded_files(
                    [("x.dcm", data)], settings=settings, store=store  # type: ignore[arg-type]
                )["study_uid"]
            )
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            results.append(exc)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == ["1.2.3.4.5"] * 8
    dest = tmp_path / "work" / "local_studies" / "1.2.3.4.5"
    assert len(list(dest.iterdir())) == 1


def test_upload_stow_failure_is_a_warning_not_false_success(tmp_path: Path) -> None:
    result = ingest_uploaded_files(
        [("x.dcm", _dicom_bytes(tmp_path, "1.2.3.4.6"))],
        settings=_settings(tmp_path),
        store=_FakeStore(),  # type: ignore[arg-type]
    )
    assert any("not stored in the archive" in w for w in result["warnings"])


def test_seeded_nifti_mutation_fuzz_only_raises_upload_error() -> None:
    import random

    rng = random.Random(20261226)
    base = _nifti()
    for _ in range(300):
        raw = bytearray(base)
        for _ in range(rng.randint(1, 12)):
            raw[rng.randrange(len(raw))] = rng.randrange(256)
        try:
            array, affine, _unit = parse_nifti1(bytes(raw))
        except UploadError:
            continue
        assert np.isfinite(array).all()
        assert np.isfinite(affine).all()


def test_seeded_random_upload_fuzz_only_raises_upload_error(tmp_path: Path) -> None:
    import random

    rng = random.Random(7)
    for _ in range(40):
        raw = bytes(rng.randrange(256) for _ in range(rng.randint(0, 4000)))
        with pytest.raises(UploadError):
            ingest_uploaded_files(
                [("x.dcm", raw)], settings=_settings(tmp_path), store=_FakeStore()  # type: ignore[arg-type]
            )
