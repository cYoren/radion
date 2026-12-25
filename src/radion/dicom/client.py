"""DICOMweb client (QIDO-RS / WADO-RS / STOW-RS).

We do not implement a PACS. Production deployments point this at Orthanc (or
any DICOMweb archive); the only other source is a plain directory of files,
which exists so that tests and the demo do not need a running archive.

Everything here is HTTP and bytes. No clinical decisions.
"""

from __future__ import annotations

import io
import logging
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from urllib.parse import quote

import httpx
from pydicom import dcmread
from pydicom.dataset import Dataset

logger = logging.getLogger(__name__)

DICOM_JSON = "application/dicom+json"


class DicomwebError(RuntimeError):
    def __init__(self, status: int, url: str, body: str = "") -> None:
        super().__init__(f"HTTP {status} from {url}: {body[:400]}")
        self.status = status
        self.url = url
        self.body = body


@dataclass(frozen=True)
class QidoSeries:
    study_uid: str
    series_uid: str
    modality: str | None
    series_number: int | None
    description: str | None
    num_instances: int | None

    @classmethod
    def from_json(cls, item: dict) -> QidoSeries:
        # DICOM JSON is ``{tag: {"Value": [..], "vr": ..}}``. Some archives wrap
        # tags in a one-element list; accept both rather than crash on a
        # standards-legal response.
        def text(tag: str) -> str | None:
            entry = item.get(tag)
            if isinstance(entry, list):
                entry = entry[0] if entry else None
            if not isinstance(entry, dict):
                return None
            values = entry.get("Value") or []
            return values[0] if values else None

        def number(tag: str) -> int | None:
            value = text(tag)
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        return cls(
            study_uid=text("0020000D") or "",
            series_uid=text("0020000E") or "",
            modality=text("00080060"),
            series_number=number("00200011"),
            description=text("0008103E"),
            num_instances=number("00201209") or number("00201210"),
        )


class DicomwebClient:
    """Minimal, well-behaved DICOMweb client.

    ``headers`` carries auth (e.g. an Orthanc token). No credentials are logged.
    """

    def __init__(
        self,
        base_url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 120.0,
        verify: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._headers = {"Accept": DICOM_JSON, **(headers or {})}
        self._client = httpx.Client(timeout=timeout, verify=verify, headers=self._headers)

    def __enter__(self) -> DicomwebClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # -- helpers ----------------------------------------------------------
    def _url(self, *parts: str) -> str:
        return self.base_url + "/" + "/".join(quote(p, safe="") for p in parts if p)

    def _check(self, response: httpx.Response) -> httpx.Response:
        if response.status_code >= 400:
            raise DicomwebError(response.status_code, str(response.request.url), response.text)
        return response

    # -- QIDO -------------------------------------------------------------
    def ping(self) -> bool:
        try:
            response = self._client.get(self._url("studies"), params={"limit": 1})
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    def query_series(self, study_uid: str) -> list[QidoSeries]:
        url = self._url("studies", study_uid, "series")
        response = self._check(self._client.get(url, params={"includefield": "all", "limit": 500}))
        return [QidoSeries.from_json(item) for item in _as_list(response.json())]

    def query_instances(self, study_uid: str, series_uid: str) -> list[dict]:
        url = self._url("studies", study_uid, "series", series_uid, "instances")
        response = self._check(self._client.get(url, params={"includefield": "all", "limit": 5000}))
        return _as_list(response.json())

    def query_studies(self, limit: int = 50, *, study_uid: str | None = None) -> list[dict]:
        """QIDO-RS studies; ``study_uid`` filters to that one study."""
        params: dict[str, object] = {"limit": limit}
        if study_uid:
            params["StudyInstanceUID"] = study_uid
        response = self._check(self._client.get(self._url("studies"), params=params))
        return _as_list(response.json())

    # -- WADO -------------------------------------------------------------
    def retrieve_instance(self, study_uid: str, series_uid: str, sop_uid: str) -> Dataset:
        url = self._url("studies", study_uid, "series", series_uid, "instances", sop_uid)
        response = self._check(
            self._client.get(url, headers={**self._headers, "Accept": "multipart/related; type=\"application/dicom\"; transfer-syntax=*"})
        )
        payload = response.content
        if response.headers.get("content-type", "").startswith("multipart/related"):
            payload = _first_multipart_part(payload, response.headers.get("content-type", ""))
        return dcmread(io.BytesIO(payload), force=True)

    def retrieve_rendered(
        self, study_uid: str, series_uid: str, sop_uid: str
    ) -> tuple[bytes, str]:
        """WADO-RS rendered instance, as the archive's own JPEG or PNG."""
        url = self._url("studies", study_uid, "series", series_uid, "instances", sop_uid, "rendered")
        response = self._check(
            self._client.get(url, headers={**self._headers, "Accept": "image/jpeg"})
        )
        media_type = response.headers.get("content-type", "image/jpeg").split(";")[0]
        return response.content, media_type

    def retrieve_series(self, study_uid: str, series_uid: str) -> Iterator[Dataset]:
        url = self._url("studies", study_uid, "series", series_uid)
        with self._client.stream(
            "GET",
            url,
            headers={**self._headers, "Accept": "multipart/related; type=\"application/dicom\"; transfer-syntax=*"},
        ) as response:
            if response.status_code >= 400:
                response.read()
                raise DicomwebError(response.status_code, url, response.text)
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("multipart/related"):
                response.read()
                yield dcmread(io.BytesIO(response.content), force=True)
                return
            boundary = _boundary(content_type)
            buffer = b""
            for chunk in response.iter_bytes():
                buffer += chunk
                while True:
                    part, buffer, done = _split_part(buffer, boundary)
                    if not done:
                        break
                    if part:
                        yield dcmread(io.BytesIO(part), force=True)

    # -- STOW -------------------------------------------------------------
    def store(self, study_uid: str, datasets: Iterable[Dataset]) -> dict:
        boundary = f"radion-{uuid.uuid4().hex}"
        body = bytearray()
        for ds in datasets:
            buffer = io.BytesIO()
            ds.save_as(buffer, enforce_file_format=True)
            body += f"--{boundary}\r\nContent-Type: application/dicom\r\n\r\n".encode()
            body += buffer.getvalue()
            body += b"\r\n"
        body += f"--{boundary}--\r\n".encode()
        url = self._url("studies", study_uid)
        response = self._client.post(
            url,
            content=bytes(body),
            headers={
                **self._headers,
                "Content-Type": f'multipart/related; type="application/dicom"; boundary={boundary}',
                "Accept": DICOM_JSON,
            },
        )
        self._check(response)
        try:
            return response.json()
        except ValueError:
            return {}


def _as_list(payload: object) -> list:
    """DICOM JSON is a list of objects, but archives return a bare object when
    exactly one result matches. Normalise rather than crash on a legal response."""
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        return payload
    return []


# ---------------------------------------------------------------------------
# multipart helpers (kept tiny and tested)
# ---------------------------------------------------------------------------


def _boundary(content_type: str) -> str:
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            return part.split("=", 1)[1].strip().strip('"')
    raise DicomwebError(0, "", f"no multipart boundary in {content_type!r}")


def _parts(payload: bytes, content_type: str) -> list[bytes]:
    boundary = _boundary(content_type).encode()
    chunks = payload.split(b"--" + boundary)
    out: list[bytes] = []
    for chunk in chunks:
        if not chunk or chunk.startswith(b"--"):
            continue
        chunk = chunk.lstrip(b"\r\n")
        if b"\r\n\r\n" not in chunk:
            continue
        header, body = chunk.split(b"\r\n\r\n", 1)
        if b"application/dicom" not in header and b"application/octet-stream" not in header:
            continue
        out.append(body.rstrip(b"\r\n"))
    return out


def _first_multipart_part(payload: bytes, content_type: str) -> bytes:
    parts = _parts(payload, content_type)
    if not parts:
        raise DicomwebError(0, "", "multipart response contained no DICOM parts")
    return parts[0]


def _split_part(buffer: bytes, boundary: str) -> tuple[bytes | None, bytes, bool]:
    """Incrementally split a multipart stream. Returns (part, remainder, consumed)."""
    delim = b"--" + boundary.encode()
    start = buffer.find(delim)
    if start < 0:
        return None, buffer, False
    next_start = buffer.find(delim, start + len(delim))
    if next_start < 0:
        return None, buffer, False
    segment = buffer[start + len(delim) : next_start]
    remainder = buffer[next_start:]
    if segment.startswith(b"--"):
        return None, remainder, False
    segment = segment.lstrip(b"\r\n")
    if b"\r\n\r\n" not in segment:
        return None, buffer, False
    _, body = segment.split(b"\r\n\r\n", 1)
    return body.rstrip(b"\r\n"), remainder, True
