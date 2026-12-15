"""Batch import: a watched ``inbox/`` folder.

A radiologist copying fifty exams off a workstation should not click fifty
times, and an agent builder dropping a cohort should not write a script. This
watches one folder (``Settings.inbox_dir``) and hands everything in it to the
same importer the drop zone uses, so a study that arrives by copy is analysed
exactly like a study that arrives by upload.

Decisions worth knowing, because they are the ones that bite:

1. **Exams are grouped by ``StudyInstanceUID``, not by folder shape.** "One
   folder per exam" and "one folder per series" are both common, and a DICOM
   folder may hold several exams. Reading the header of every file and grouping
   on the study the file declares handles all three shapes without asking the
   user to arrange folders. The cost is one header read per file on top of the
   import itself, which is small next to decoding the pixels.
2. **An entry is imported once nothing inside it has changed for
   ``inbox_settle_s``.** A copy in progress looks exactly like a corrupt exam,
   and worse: importing half a study registers it, and the second half then
   looks like a duplicate and is never merged. A copy that preserves mtimes
   (``rsync -a``) can defeat the settle window; a re-drop then shows up
   as a duplicate rather than as a silently incomplete study, and
   ``RADION_INBOX_SETTLE_S=0`` turns the wait off.
3. **A study already registered is not imported again.** A study is analysed
   once when it arrives, and re-analysis is an
   explicit action. Re-dropping the same exam therefore creates neither a
   second study nor a second job. NIfTI has no DICOM uid to compare, so it is
   identified by the SHA-256 of the volume, recorded in the study description.
4. **Imported entries move to ``inbox/imported``; rejected ones stay put.** An
   entry that imported every exam it held is finished with, so it leaves the
   folder. An entry that failed (or partly failed) stays where the user put it,
   with the reason logged, counted and audited, so nothing disappears. The
   already-imported exams inside it are recognised as duplicates on the next
   scan, so a retry costs nothing.
5. **The watcher runs alongside the worker.** One thread, one ``threading.Event`` for
   shutdown, one Postgres connection, an exception in a scan logged and
   retried instead of killing the worker.

On a desktop install the inbox and the ingest directory resolve to the same
folder by default; the watcher takes ownership of what is dropped there.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import shutil
import threading
import time
import uuid
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pydicom import dcmread
from sqlalchemy import text

from radion.config import Settings
from radion.dicom.upload import (
    UploadError,
    _extract_zip_safely,
    import_nifti_volume,
    ingest_uploaded_files,
)
from radion.service import enqueue_analysis
from radion.storage.db import Store

logger = logging.getLogger(__name__)

IMPORTED_DIR_NAME = "imported"
NIFTI_SUFFIXES = (".nii", ".nii.gz")
# A NIfTI file states no modality; DICOM does. Reading one from a plain-text
# sidecar keeps the assumption visible in the folder, and CT is the honest
# default for the volumes that reach a radiology inbox this way.
MODALITY_FILE = "modality.txt"
DEFAULT_NIFTI_MODALITY = "CT"


class InboxError(RuntimeError):
    """An inbox entry that cannot be imported, carrying the reason for the log."""


@dataclass(frozen=True)
class Exam:
    """One study's worth of files, ready to import."""

    kind: str  # "dicom" | "nifti"
    files: tuple[Path, ...]
    study_uid: str | None = None  # DICOM only; a NIfTI import mints a new uid
    modality: str | None = None  # NIfTI only

    @property
    def label(self) -> str:
        if self.study_uid:
            return self.study_uid
        return self.files[0].name if self.files else "?"


@dataclass
class InboxOutcome:
    entries_seen: int = 0
    studies_imported: list[str] = field(default_factory=list)
    jobs_queued: list[str] = field(default_factory=list)
    already_known: list[str] = field(default_factory=list)
    moved: list[str] = field(default_factory=list)
    settling: list[str] = field(default_factory=list)
    # (entry name, reason): the entry is still in the inbox, untouched.
    rejected: list[tuple[str, str]] = field(default_factory=list)
    ignored_files: list[str] = field(default_factory=list)

    @property
    def changed_something(self) -> bool:
        return bool(self.studies_imported or self.moved)


def _nifti_payload(raw: bytes) -> bytes:
    """The NIfTI volume itself, whether the file is gzipped or plain.

    A .nii.gz is a gzip container around a fixed header plus voxels; two copies
    of the same volume can differ in the container (gzip writes an mtime and a
    re-compression changes the stream) and must still be the same study. A file
    that claims to be gzip but will not decompress is left to the importer to
    reject with its own reason, so hashing falls back to the raw bytes rather
    than raising here.
    """
    if raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw)
        except OSError:
            return raw
    return raw


def _is_nifti(path: Path) -> bool:
    return path.name.lower().endswith(NIFTI_SUFFIXES)


def _is_zip(path: Path) -> bool:
    return path.name.lower().endswith(".zip")


def _ignorable(path: Path) -> bool:
    """Files that are not exams and must not make an entry look corrupt."""
    name = path.name.lower()
    return (
        path.name.startswith(".")
        or name in ("thumbs.db", "desktop.ini", MODALITY_FILE)
        or name.endswith((".txt", ".md", ".json", ".pdf"))
    )


def _read_study_uid(path: Path) -> str | None:
    """The StudyInstanceUID a file declares, or ``None`` if it declares none.

    Header only (``stop_before_pixels``): grouping fifty exams must not decode
    fifty exams' pixels before the import decodes them anyway.
    """
    try:
        header = dcmread(
            path, stop_before_pixels=True, specific_tags=["StudyInstanceUID"], force=True
        )
    except Exception:  # noqa: BLE001 - not a DICOM file is the answer, not an error
        return None
    uid = getattr(header, "StudyInstanceUID", None)
    return str(uid) if uid else None


def _newest_mtime(entry: Path) -> float:
    if entry.is_file():
        return entry.stat().st_mtime
    newest = entry.stat().st_mtime
    for path in entry.rglob("*"):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:  # a file that vanished mid-walk is not a new one
            continue
    return newest


def _reason(exc: BaseException) -> str:
    return str(exc).strip() or type(exc).__name__


class InboxWatcher:
    def __init__(
        self,
        store: Store,
        settings: Settings,
        *,
        settle_s: float | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.settle_s = float(settings.inbox_settle_s if settle_s is None else settle_s)
        # A broken entry is re-scanned every interval; the log and the audit log
        # should say it once, not 240 times an hour. Keyed by name, signature.
        self._reported: dict[str, str] = {}

    @property
    def inbox_dir(self) -> Path:
        return Path(self.settings.inbox_dir)

    # -- one scan ---------------------------------------------------------
    def scan_once(self) -> InboxOutcome:
        outcome = InboxOutcome()
        root = self.inbox_dir
        root.mkdir(parents=True, exist_ok=True)

        for entry in self._entries(root):
            outcome.entries_seen += 1
            if self._still_settling(entry):
                outcome.settling.append(entry.name)
                continue
            try:
                self._scan_entry(entry, outcome)
            except (InboxError, UploadError, OSError) as exc:
                reason = _reason(exc)
                outcome.rejected.append((entry.name, reason))
                self._report_once(entry, reason)
                continue
            target = self._move_to_imported(entry)
            outcome.moved.append(str(target))
            self._reported.pop(entry.name, None)

        return outcome

    def run_forever(self, stop: threading.Event, *, idle_s: float | None = None) -> None:
        interval = self.settings.inbox_scan_interval_s if idle_s is None else idle_s
        logger.info("inbox watcher started (every %.0fs, %s)", interval, self.inbox_dir)
        while not stop.is_set():
            try:
                outcome = self.scan_once()
                if outcome.studies_imported:
                    logger.info(
                        "inbox: %d new study/studies (%d job(s) queued)",
                        len(outcome.studies_imported),
                        len(outcome.jobs_queued),
                    )
                if outcome.rejected:
                    logger.info(
                        "inbox: %d entry/entries could not be imported and stay in place",
                        len(outcome.rejected),
                    )
            except Exception as exc:  # noqa: BLE001 - a bad folder must not kill the worker
                logger.warning("inbox scan failed: %s", exc)
                stop.wait(max(interval, 5.0))
                continue
            stop.wait(interval)
        logger.info("inbox watcher stopped")

    # -- entries ----------------------------------------------------------
    def _entries(self, root: Path) -> list[Path]:
        out = []
        for path in sorted(root.iterdir()):
            if path.name == IMPORTED_DIR_NAME or path.name.startswith("."):
                continue
            out.append(path)
        return out

    def _still_settling(self, entry: Path) -> bool:
        if self.settle_s <= 0:
            return False
        return (time.time() - _newest_mtime(entry)) < self.settle_s

    def _scan_entry(self, entry: Path, outcome: InboxOutcome) -> None:
        """Import every exam in one entry, or raise with the reason it cannot."""
        if entry.is_dir():
            self._import_dir(entry, outcome)
            return
        if _is_zip(entry):
            staging = self._stage_zip(entry)
            try:
                self._import_dir(staging, outcome)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            return
        if _is_nifti(entry):
            self._import_exam(self._nifti_exam(entry, entry.parent), outcome)
            return
        uid = _read_study_uid(entry)
        if uid is None:
            raise InboxError(
                f"{entry.name} is not a DICOM file, a .zip archive or a NIfTI volume"
            )
        self._import_exam(Exam(kind="dicom", files=(entry,), study_uid=uid), outcome)

    def _import_dir(self, root: Path, outcome: InboxOutcome) -> None:
        exams = self._plan_dir(root, outcome)
        for exam in exams:
            try:
                self._import_exam(exam, outcome)
            except (InboxError, UploadError, OSError) as exc:
                raise InboxError(f"{exam.label}: {_reason(exc)}") from exc

    def _plan_dir(self, root: Path, outcome: InboxOutcome) -> list[Exam]:
        """Group a folder's files into exams: one per StudyInstanceUID, plus NIfTI."""
        exams: list[Exam] = []
        by_study: dict[str, list[Path]] = defaultdict(list)
        unreadable: list[Path] = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            if _ignorable(path):
                continue
            if _is_nifti(path):
                exams.append(self._nifti_exam(path, root))
                continue
            uid = _read_study_uid(path)
            if uid is None:
                unreadable.append(path)
                continue
            by_study[uid].append(path)

        for path in unreadable:
            outcome.ignored_files.append(path.name)
        if unreadable:
            logger.debug(
                "%s: ignored %d file(s) that declare no StudyInstanceUID: %s",
                root,
                len(unreadable),
                [p.name for p in unreadable[:3]],
            )

        for uid, paths in sorted(by_study.items()):
            exams.append(Exam(kind="dicom", files=tuple(paths), study_uid=uid))
        if not exams:
            raise InboxError(self._nothing_to_import(root, unreadable))
        return exams

    def _nothing_to_import(self, root: Path, unreadable: list[Path]) -> str:
        if unreadable:
            return f"no DICOM study or NIfTI volume in {root.name} (unreadable: {unreadable[0].name})"
        return f"no DICOM study or NIfTI volume in {root.name}"

    def _stage_zip(self, entry: Path) -> Path:
        """Unpack a zip into a scratch folder, reusing the upload path's checks."""
        staging = Path(self.settings.work_dir) / "inbox_staging" / f"zip_{uuid.uuid4().hex[:12]}"
        staging.mkdir(parents=True, exist_ok=True)
        try:
            raw = entry.read_bytes()
            if len(raw) > self.settings.upload_max_bytes:
                raise InboxError(
                    f"{entry.name} is {len(raw)} bytes, over the "
                    f"{self.settings.upload_max_bytes} byte import limit"
                )
            _extract_zip_safely(raw, staging, limit_bytes=self.settings.upload_max_bytes)
        except zipfile.BadZipFile as exc:  # reached through a truncated archive
            shutil.rmtree(staging, ignore_errors=True)
            raise InboxError(f"invalid zip archive: {exc}") from exc
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return staging

    def _nifti_exam(self, path: Path, folder: Path) -> Exam:
        return Exam(kind="nifti", files=(path,), modality=self._nifti_modality(folder))

    def _nifti_modality(self, folder: Path) -> str:
        declared = folder / MODALITY_FILE
        if declared.is_file():
            try:
                return declared.read_text(encoding="utf-8").strip().upper()
            except OSError as exc:
                raise InboxError(f"cannot read {declared.name}: {exc}") from exc
        logger.info(
            "%s states no modality (%s); importing as %s",
            folder.name,
            MODALITY_FILE,
            DEFAULT_NIFTI_MODALITY,
        )
        return DEFAULT_NIFTI_MODALITY

    # -- one exam ---------------------------------------------------------
    def _import_exam(self, exam: Exam, outcome: InboxOutcome) -> None:
        if exam.kind == "nifti":
            self._import_nifti(exam, outcome)
        else:
            self._import_dicom(exam, outcome)

    def _import_dicom(self, exam: Exam, outcome: InboxOutcome) -> None:
        if exam.study_uid and self.store.get_study(exam.study_uid) is not None:
            # Registering it again would replace the working copy and, once the
            # first job has finished, queue a second one. Both are wrong.
            outcome.already_known.append(exam.study_uid)
            logger.info("inbox: study %s is already registered; skipped", exam.study_uid)
            return

        files = [(path.name, path.read_bytes()) for path in exam.files]
        result = ingest_uploaded_files(
            files,
            settings=self.settings,
            store=self.store,
            analyse_async=True,
        )
        study_uid = str(result.get("study_uid") or exam.study_uid or "")
        outcome.studies_imported.append(study_uid)
        job_id = result.get("queued_job_id")
        if job_id:
            outcome.jobs_queued.append(str(job_id))
        self.store.audit(
            action="inbox_import",
            study_uid=study_uid,
            detail={"kind": "dicom", "files": len(files), "job_id": job_id},
        )
        logger.info(
            "inbox: imported study %s (%d file(s)%s)",
            study_uid,
            len(files),
            f", job {job_id} queued" if job_id else ", already queued",
        )

    def _import_nifti(self, exam: Exam, outcome: InboxOutcome) -> None:
        path = exam.files[0]
        raw = path.read_bytes()
        if len(raw) > self.settings.upload_max_bytes:
            raise InboxError(
                f"{path.name} is {len(raw)} bytes, over the "
                f"{self.settings.upload_max_bytes} byte import limit"
            )
        # A NIfTI volume carries no identity of its own, so its bytes are it.
        # Hash the *decompressed* payload, never the container: a .nii.gz copied
        # twice can differ byte for byte (gzip stamps an mtime into the header,
        # and any re-compression changes the stream) while being the same volume,
        # and hashing the container would import it again as a second study.
        digest = hashlib.sha256(_nifti_payload(raw)).hexdigest()
        tag = f"[sha256:{digest[:12]}]"
        existing = self._study_for_tag(tag)
        if existing:
            outcome.already_known.append(existing)
            logger.info("inbox: NIfTI %s is already registered as %s", path.name, existing)
            return

        modality = (exam.modality or DEFAULT_NIFTI_MODALITY).upper()
        result = import_nifti_volume(
            raw,
            modality=modality,
            filename=path.name,
            description=f"Inbox NIfTI {path.name} {tag}",
            settings=self.settings,
            store=self.store,
        )
        study_uid = str(result["study_uid"])
        # import_nifti_volume registers the study; the job is this caller's.
        job_id = enqueue_analysis(store=self.store, study_uid=study_uid, kind="study", value=study_uid)
        outcome.studies_imported.append(study_uid)
        if job_id:
            outcome.jobs_queued.append(str(job_id))
        self.store.audit(
            action="inbox_import",
            study_uid=study_uid,
            detail={"kind": "nifti", "file": path.name, "modality": modality, "job_id": job_id},
        )
        logger.info(
            "inbox: imported NIfTI %s as study %s (%s%s)",
            path.name,
            study_uid,
            modality,
            f", job {job_id} queued" if job_id else ", already queued",
        )

    def _study_for_tag(self, tag: str) -> str | None:
        with self.store.conn() as connection:
            row = connection.execute(
                text("SELECT study_uid FROM studies WHERE description LIKE :needle LIMIT 1"),
                {"needle": f"%{tag}%"},
            ).first()
        return str(row[0]) if row else None

    # -- bookkeeping ------------------------------------------------------
    def _move_to_imported(self, entry: Path) -> Path:
        imported = self.inbox_dir / IMPORTED_DIR_NAME
        imported.mkdir(parents=True, exist_ok=True)
        target = imported / entry.name
        if target.exists():
            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            target = imported / f"{entry.stem}-{stamp}{entry.suffix}"
        shutil.move(str(entry), str(target))
        logger.info("inbox: %s -> %s", entry.name, target)
        return target

    def _report_once(self, entry: Path, reason: str) -> None:
        signature = f"{_newest_mtime(entry):.0f}|{reason}"
        if self._reported.get(entry.name) == signature:
            logger.debug("inbox entry %s still rejected: %s", entry.name, reason)
            return
        self._reported[entry.name] = signature
        logger.warning(
            "inbox entry %s was not imported: %s (left in place)", entry.name, reason
        )
        self.store.audit(
            action="inbox_rejected",
            detail={"entry": entry.name, "reason": reason},
            success=False,
        )


__all__ = ["Exam", "InboxError", "InboxOutcome", "InboxWatcher"]
