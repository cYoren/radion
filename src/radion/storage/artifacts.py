"""Content-addressed artifact store for masks and derived volumes.

Artifacts are addressed by the SHA-256 of their array bytes, so:

* the same mask computed twice is stored once,
* an observation can cite an artifact id that is verifiable,
* nothing can be silently mutated after the fact.

Layout: ``<root>/<aa>/<bb>/<sha256>.<ext>``. Writes are atomic (temp file +
rename) so a crashed worker cannot leave a half-written mask that later looks
authentic.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radion.platform import fs as platform_fs


class ArtifactError(RuntimeError):
    pass


@dataclass(frozen=True)
class ArtifactRef:
    artifact_id: str
    path: Path
    size_bytes: int
    kind: str
    shape: tuple[int, ...] | None = None
    dtype: str | None = None


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- paths ------------------------------------------------------------
    def _path(self, artifact_id: str, ext: str) -> Path:
        digest = artifact_id.split(":", 1)[-1]
        if len(digest) < 8:
            raise ArtifactError(f"artifact id {artifact_id!r} is too short to be a digest")
        return self.root / digest[:2] / digest[2:4] / f"{digest}.{ext}"

    def _write_atomic(self, path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
        tmp.write_bytes(payload)
        # Retried on Windows, where a viewer or the indexer can hold the
        # destination open and plain os.replace raises PermissionError.
        platform_fs.atomic_replace(tmp, path)

    # -- arrays -----------------------------------------------------------
    def save_array(self, array: np.ndarray, *, kind: str) -> ArtifactRef:
        if array.dtype == object:
            raise ArtifactError("refusing to store object arrays")
        contiguous = np.ascontiguousarray(array)
        digest = hashlib.sha256(contiguous.tobytes()).hexdigest()
        artifact_id = f"sha256:{digest}"
        path = self._path(artifact_id, "npy.npz")

        if not path.exists():
            buffer = io.BytesIO()
            np.savez_compressed(buffer, array=contiguous)
            self._write_atomic(path, buffer.getvalue())

        return ArtifactRef(
            artifact_id=artifact_id,
            path=path,
            size_bytes=path.stat().st_size,
            kind=kind,
            shape=tuple(int(v) for v in contiguous.shape),
            dtype=str(contiguous.dtype),
        )

    def load_array(self, artifact_id: str) -> np.ndarray:
        path = self._path(artifact_id, "npy.npz")
        if not path.exists():
            raise ArtifactError(f"artifact {artifact_id} not found at {path}")
        with np.load(path) as payload:
            return payload["array"]

    # -- json -------------------------------------------------------------
    def save_json(self, payload: dict | list, *, kind: str) -> ArtifactRef:
        text = json.dumps(payload, sort_keys=True, indent=2, default=str).encode()
        digest = hashlib.sha256(text).hexdigest()
        artifact_id = f"sha256:{digest}"
        path = self._path(artifact_id, "json")
        if not path.exists():
            self._write_atomic(path, text)
        return ArtifactRef(artifact_id=artifact_id, path=path, size_bytes=len(text), kind=kind)

    def load_json(self, artifact_id: str) -> dict | list:
        path = self._path(artifact_id, "json")
        if not path.exists():
            raise ArtifactError(f"artifact {artifact_id} not found at {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    # -- accounting -------------------------------------------------------
    def usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def verify(self, artifact_id: str, ext: str = "npy.npz") -> bool:
        path = self._path(artifact_id, ext)
        if not path.exists():
            return False
        expected = artifact_id.split(":", 1)[-1]
        if ext == "json":
            return hashlib.sha256(path.read_bytes()).hexdigest() == expected
        with np.load(path) as payload:
            return hashlib.sha256(np.ascontiguousarray(payload["array"]).tobytes()).hexdigest() == expected
