"""Resolve a benchmark study to pixels, without opening the private root.

During a benchmark run the study is a DICOM series inside the pack: public data,
so it may be rendered to any agent (ADR 0014). Task packs ship either the DICOM
files themselves or a fetch pointer (``url`` + ``sha256``), and a pooled cache
keeps the download out of one task's budget.

Nothing here can reach the truth: the private directory is a separate root, its
path is never derived from a task field, and the cache is keyed by study ref.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from radion.config import Settings, get_settings
from radion.dicom.ingest import DirectorySource, load_study
from radion.harness.target import HarnessError, HarnessTarget, load_target
from radion.pipeline.orchestrator import build_study_context

from .pack import Pack


class StudyMissing(RuntimeError):
    """The pack study is not on disk and cannot be fetched."""


def cache_root(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return Path(settings.work_dir) / "bench-studies"


def _is_private_pack(pack: Pack, settings: Settings) -> bool:
    try:
        Path(pack.root).resolve().relative_to(Path(settings.bench_private_dir).resolve())
        return True
    except ValueError:
        return False


def _local_study_dir(pack: Pack, study: str, settings: Settings) -> Path | None:
    """Resolve a private site-pack study pointer to ``work_dir/local_studies/<uid>``."""
    if not _is_private_pack(pack, settings):
        return None
    local = Path(settings.work_dir) / "local_studies" / study
    if local.is_dir() and any(local.rglob("*.dcm")):
        return local
    source_meta = local / "source.json"
    if source_meta.is_file():
        meta = json.loads(source_meta.read_text(encoding="utf-8"))
        if meta.get("kind") == "directory" and meta.get("path"):
            ext = Path(str(meta["path"]))
            if ext.is_dir() and any(ext.rglob("*.dcm")):
                return ext
    return None


def study_dir(pack: Pack, study: str, settings: Settings | None = None) -> Path:
    """Where a pack study's DICOM files live: in the pack, or in the cache."""
    resolved_settings = settings or get_settings()
    shipped = Path(pack.root) / "studies" / study
    if shipped.is_dir() and any(shipped.rglob("*.dcm")):
        return shipped
    pointer = Path(pack.root) / "studies" / f"{study}.json"
    if pointer.is_file():
        pointer_data = json.loads(pointer.read_text(encoding="utf-8"))
        if pointer_data.get("local_study_uid"):
            local_dir = _local_study_dir(pack, str(pointer_data["local_study_uid"]), resolved_settings)
            if local_dir is not None:
                return local_dir
            raise StudyMissing(
                f"private pack {pack.id} study {study} has no local DICOM files under {resolved_settings.work_dir}/local_studies"
            )
        return _materialise(pack, study, pointer_data, resolved_settings)
    raise StudyMissing(
        f"pack {pack.id} has neither studies/{study}/ nor studies/{study}.json"
    )


def _materialise(pack: Pack, study: str, pointer: dict, settings: Settings | None) -> Path:
    """Download and unpack a fetch pointer exactly once per cache key."""
    settings = settings or get_settings()
    checksum = str(pointer.get("sha256") or "")
    url = str(pointer.get("url") or "")
    if not url or len(checksum) != 64:
        raise StudyMissing(f"{study}.json needs url and a 64-character sha256")
    target = cache_root(settings) / f"{pack.id}-{study}-{checksum[:16]}"
    marker = target / ".ready"
    if marker.is_file():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "download"
        _download(url, archive, checksum)
        staging = Path(temp) / "unpacked"
        staging.mkdir()
        _unpack(archive, staging)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(staging, target)
    (target / ".ready").write_text(checksum + "\n", encoding="utf-8")
    return target


def _download(url: str, destination: Path, checksum: str) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as handle:  # noqa: S310
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            handle.write(chunk)
    if digest.hexdigest() != checksum:
        destination.unlink(missing_ok=True)
        raise StudyMissing(
            f"{url} hashed to {digest.hexdigest()[:16]}, the pack expects {checksum[:16]}"
        )


def _unpack(archive: Path, into: Path) -> None:
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as payload:
            payload.extractall(into)
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as payload:
            payload.extractall(into, filter="data")  # no path traversal, no device files
        return
    raise StudyMissing(f"{archive.name} is neither a zip nor a tar archive")


def load_task_target(
    study: str, settings: Settings | None, pack: Pack, *, series_uid: str | None = None
) -> HarnessTarget:
    """Load one pack study the same way the harness loads any study."""
    resolved_settings = settings or get_settings()
    pointer = Path(pack.root) / "studies" / f"{study}.json"
    if pointer.is_file() and _is_private_pack(pack, resolved_settings):
        pointer_data = json.loads(pointer.read_text(encoding="utf-8"))
        local_uid = str(pointer_data.get("local_study_uid") or "")
        if local_uid:
            local_dir = _local_study_dir(pack, local_uid, resolved_settings)
            if local_dir is not None:
                return load_target(DirectorySource(local_dir), series_uid=series_uid)
            nifti_meta = Path(resolved_settings.work_dir) / "local_studies" / local_uid / "source.json"
            if nifti_meta.is_file():
                meta = json.loads(nifti_meta.read_text(encoding="utf-8"))
                if meta.get("kind") == "nifti" and meta.get("path"):
                    from radion.dicom.upload import load_nifti_study_bundle

                    bundle = load_nifti_study_bundle(
                        Path(str(meta["path"])),
                        study_uid=local_uid,
                        series_uid=str(meta.get("series_uid") or f"{local_uid}.1"),
                        modality=str(meta.get("modality") or "MR"),
                        description=str(meta.get("description") or "NIfTI volume"),
                    )
                    chosen_series = series_uid or bundle.study.primary_series_uid or bundle.study.series[0].series_uid
                    if chosen_series not in bundle.volumes:
                        raise StudyMissing(
                            f"pack {pack.id} study {study}: series {chosen_series!r} not found"
                        )
                    vol = bundle.volumes[chosen_series]
                    s_meta = next(
                        (s for s in bundle.study.series if s.series_uid == chosen_series),
                        None,
                    )
                    if s_meta is None:
                        raise StudyMissing(
                            f"pack {pack.id} study {study}: series metadata for {chosen_series!r} not found"
                        )
                    return HarnessTarget(
                        study=bundle.study,
                        series=s_meta,
                        volume=vol,
                        projection_image=None,
                    )
            if resolved_settings.mcp_allow_restricted:
                from radion.dicom.ingest import open_source

                return load_target(
                    open_source("dicomweb", study_uid=local_uid, settings=resolved_settings),
                    series_uid=series_uid,
                )
    root = study_dir(pack, study, resolved_settings)
    try:
        return load_target(DirectorySource(root), series_uid=series_uid)
    except HarnessError:
        raise
    except Exception as exc:  # noqa: BLE001 - ingest failures become one clear error
        raise StudyMissing(f"pack {pack.id} study {study}: {exc}") from exc


def study_context(study: str, settings: Settings | None, pack: Pack):
    """Classification and series metadata for a pack study, without a full run."""
    root = study_dir(pack, study, settings)
    return build_study_context(load_study(DirectorySource(root)))


def study_digest(study: str, settings: Settings | None, pack: Pack) -> str:
    """A content digest over the study's DICOM bytes, for the task pack record."""
    root = study_dir(pack, study, settings)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


__all__ = [
    "StudyMissing",
    "cache_root",
    "load_task_target",
    "study_context",
    "study_digest",
    "study_dir",
]
