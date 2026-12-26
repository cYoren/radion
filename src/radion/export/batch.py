"""Batch export of findings: one CSV row per finding, or one JSON document.

A radiologist's day ends with a list, not a study: everything read this week, a
tumour-board shortlist, a colleague's second read. The evidence exists one
bundle at a time, which is right for the graph and useless for a spreadsheet,
so this module flattens a set of studies into rows.

Decisions worth naming (they are the reason the file is small):

* **The finding is the row.** One finding is one statement a radiologist acts
  on, so the row count equals the finding count and matches what the worklist
  promised. Measurement columns describe the finding's *first* measurement —
  the one every exporter and the TID 1500 SR cite first — and ``measurements``
  carries all of them as ``value unit`` pairs, so a bidimensional lesion keeps
  both axes without inventing a second row.
* **Units are copied, never converted.** A radiologist's spreadsheet must agree
  with the instrument that produced the number, so ``Quantity.unit`` goes out
  exactly as the tool wrote it: ``mm``, ``mm3``, ``a.u.``, ``[hnsf'U]`` for HU,
  ``1`` for a ratio. Nothing is prettified and nothing is rescaled: a
  conversion would silently change the evidence.
* **The order is fixed.** Studies by uid, then slice, then concept, then
  finding id, so two exports of the same data are byte-identical and a diff
  between two weeks means something.
* **A study without an analysis is counted, not dropped.** "I exported 50 and
  48 had results" is information; a silent 48 is not.
* **Review state travels with every row.** A machine finding nobody has read
  says ``unreviewed``; one a reviewer rejected is left out (and counted), and
  ``report_status`` says whether a named reviewer signed this exact result. A
  spreadsheet must never make an unread finding look like a released one.
* **Cells cannot become formulas.** Text that a spreadsheet would execute
  (leading ``=``, ``+``, ``-``, ``@``, tab or CR) is prefixed with ``'``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: Column order of the CSV. It is also the field order of a JSON finding, so a
#: reader learns one vocabulary for both formats.
FINDING_COLUMNS: tuple[str, ...] = (
    "study_uid",
    "study_description",
    "modality",
    "body_region",
    "run_id",
    "tool_run_id",
    "finding_id",
    "concept_system",
    "concept_code",
    "concept_display",
    "finding_text",
    "presence",
    "status",
    "evidence_grade",
    "grade_rationale",
    "confidence",
    "confidence_kind",
    "measurement_kind",
    "measurement_concept_code",
    "measurement_region",
    "measurement_count",
    "measurements",
    "value",
    "unit",
    "slice_index",
    "review_status",
    "reviewer",
    "report_status",
)

#: Said once in every JSON export, and implied by ``review_status`` per row.
DISCLAIMER = (
    "Machine-generated research output. Rows marked unreviewed have not been read by a "
    "radiologist; only report_status 'signed' means a named reviewer signed this exact result."
)


class BatchExportError(RuntimeError):
    """A batch export was asked for something it cannot honestly produce."""


@dataclass(frozen=True)
class StudyExport:
    """One study as the exporter sees it: catalog metadata plus its last run.

    ``evidence`` is the stored bundle as JSON (``Store.latest_run()["evidence"]``)
    or ``None`` when the study was catalogued but never analysed.
    """

    study_uid: str
    description: str | None = None
    modality: str | None = None
    body_region: str | None = None
    evidence: dict | None = None
    #: finding id -> newest review row (``action``, ``reviewer``).
    reviews: dict[str, dict] = field(default_factory=dict)
    #: ``signed`` when a named reviewer signed this exact bundle, else ``unsigned``.
    report_status: str = "unsigned"

    @property
    def has_analysis(self) -> bool:
        # An analysis with zero findings is still an analysis; only "never ran"
        # is None.
        return self.evidence is not None

    @property
    def findings(self) -> list[dict]:
        return _findings(self.evidence)


# ---------------------------------------------------------------------------
# Selection: which studies
# ---------------------------------------------------------------------------


def collect_studies(
    store: Any,
    *,
    uids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[StudyExport]:
    """Resolve the studies to export, newest-worklist order or an explicit list.

    ``store`` is a :class:`radion.storage.db.Store` (any object with
    ``get_study``, ``get_run``, ``latest_run``, ``list_worklist`` works, which is
    what lets the tests run without Postgres).

    Explicit uids are sorted, so ``--uids`` and ``--uids-file`` describe the same
    export whatever order they were typed in. A uid the catalog does not know is
    an error: exporting 49 of 50 silently is the failure mode to avoid.
    """
    if uids:
        wanted = sorted({uid.strip() for uid in uids if uid and uid.strip()})
        if not wanted:
            raise BatchExportError("no study uids given")
        studies: list[StudyExport] = []
        missing: list[str] = []
        for study_uid in wanted:
            row = store.get_study(study_uid)
            if row is None:
                missing.append(study_uid)
                continue
            run = store.latest_run(study_uid) or {}
            studies.append(_study_export(row, run, store))
        if missing:
            raise BatchExportError("unknown study uid(s): " + ", ".join(missing))
        return studies

    if limit is None:
        raise BatchExportError("give study uids or a worklist limit")
    if limit <= 0:
        raise BatchExportError("limit must be a positive number of studies")
    studies = []
    for row in store.list_worklist(limit=limit):
        # A worklist row already names its latest run, so an unanalysed study
        # costs no second query.
        bundle_id = row.get("bundle_id")
        run = (store.get_run(bundle_id) or {}) if bundle_id else {}
        studies.append(_study_export(row, run, store))
    return studies


def _study_export(row: dict, run: dict, store: Any = None) -> StudyExport:
    study_uid = str(row.get("study_uid") or "")
    evidence = run.get("evidence")
    # The report before the reviews: a review and a new signature that both land
    # in between must not lend that signature to the reviews exported here.
    get_report = getattr(store, "get_study_report", None)
    report = (get_report(study_uid) if get_report is not None and study_uid else None) or {}
    all_reviews = _reviews(store, study_uid)
    from radion.storage.db import reviews_of_result

    reviews: dict[str, dict] = {}
    # A review of an earlier result under the same finding id is not a review of this one.
    for review in reviews_of_result(all_reviews, run):  # newest first
        finding_id = str(review.get("finding_id") or "")
        if finding_id:
            reviews.setdefault(finding_id, review)
    return StudyExport(
        study_uid=study_uid,
        description=_text(row.get("description")),
        modality=_text(row.get("modality")),
        body_region=_text(row.get("body_region")),
        evidence=evidence,
        reviews=reviews,
        report_status=_report_status(
            report, evidence, run.get("evidence_digest"), all_reviews, stored_at=run.get("created_at")
        ),
    )


def _reviews(store: Any, study_uid: str) -> list[dict]:
    """The study's reviews, newest first (none if the store keeps none)."""
    list_reviews = getattr(store, "list_reviews", None)
    if list_reviews is None or not study_uid:
        return []
    return list(list_reviews(study_uid=study_uid, limit=10_000) or ())


def _report_status(
    report: dict,
    evidence: dict | None,
    stored_digest: str | None = None,
    reviews: Sequence[dict] = (),
    stored_at: Any = None,
) -> str:
    """ "signed" only where the DICOM release gate would also count the signature."""
    if not evidence or report.get("status") != "signed":
        return "unsigned"
    # Same bundle id is not enough: a re-analysis can replace the stored result
    # under that id, and the signature covers only the digest that was read.
    # The digest is the one of the evidence exported here; a stored digest that
    # disagrees with it means the row was changed under its recorded digest.
    from radion.domain.evidence import EvidenceBundle
    from radion.storage.db import signature_problem

    try:
        computed = EvidenceBundle.model_validate(evidence).evidence_digest
    except Exception:  # noqa: BLE001 - fall back to the digest recorded with the run
        computed = None
    digest = computed or stored_digest
    if not digest or (stored_digest and digest != stored_digest):
        return "unsigned"
    problem = signature_problem(
        report,
        bundle_id=evidence.get("bundle_id"),
        evidence_digest=digest,
        stored_at=stored_at,
        reviews=list(reviews),
    )
    return "unsigned" if problem else "signed"


def finding_records(studies: Iterable[StudyExport]) -> list[dict]:
    """Flatten every finding in every study into one record per finding.

    Ordered by (study uid, slice, concept code, finding id). A finding with no
    measurement keeps its row with empty measurement columns: the statement
    exists even when nothing was measured, and hiding it would lose evidence.
    """
    records: list[dict] = []
    for study in sorted(studies, key=lambda s: s.study_uid):
        evidence = study.evidence or {}
        observations = {
            str(obs.get("id")): obs
            for obs in evidence.get("observations") or ()
            if isinstance(obs, dict) and obs.get("id")
        }
        for finding in _findings(evidence):
            review = study.reviews.get(str(finding.get("id") or ""))
            if review and review.get("action") == "reject":
                continue  # a reviewer said this finding is wrong
            records.append(_finding_record(study, evidence, finding, observations, review))
    records.sort(key=_sort_key)
    return records


def rejected_count(studies: Iterable[StudyExport]) -> int:
    return sum(
        1
        for study in studies
        for finding in study.findings
        if (study.reviews.get(str(finding.get("id") or "")) or {}).get("action") == "reject"
    )


_REVIEW_STATUS = {"accept": "accepted", "correct": "corrected"}


def _findings(evidence: dict | None) -> list[dict]:
    return [f for f in ((evidence or {}).get("findings") or ()) if isinstance(f, dict)]


def _finding_record(
    study: StudyExport,
    evidence: dict,
    finding: dict,
    observations: dict[str, dict],
    review: dict | None = None,
) -> dict:
    concept = _mapping(finding.get("concept"))
    confidence = _mapping(finding.get("consensus_confidence"))
    measurements = [m for m in finding.get("measurements") or () if isinstance(m, dict)]
    primary = measurements[0] if measurements else {}
    quantity = _mapping(primary.get("quantity"))
    measurement_concept = _mapping(primary.get("concept"))
    measurement_kind = measurement_concept.get("display")
    measurements_text = "; ".join(_measurement_text(m) for m in measurements)
    if (review or {}).get("action") == "correct":
        # The analysis's own numbers are what the reviewer said was wrong: a row
        # marked "corrected" carries the reviewer's measurement or none.
        from radion.api.reading_room import _format_measurement_summary

        theirs = _mapping((review or {}).get("measurement"))
        quantity = _reviewer_quantity(theirs)
        measurement_concept = {}
        measurement_kind = theirs.get("kind")
        measurements = [theirs] if theirs else []
        measurements_text = _format_measurement_summary(theirs) if theirs else ""

    observation_id = finding.get("primary_observation_id")
    if observation_id is None:
        ids = finding.get("observation_ids") or ()
        observation_id = ids[0] if ids else None
    observation = observations.get(str(observation_id)) if observation_id else None

    record = {
        "study_uid": study.study_uid,
        "study_description": study.description,
        "modality": study.modality,
        "body_region": study.body_region,
        "run_id": evidence.get("bundle_id"),
        "tool_run_id": (observation or {}).get("tool_run_id"),
        "finding_id": finding.get("id"),
        "concept_system": concept.get("system"),
        "concept_code": concept.get("code"),
        "concept_display": concept.get("display"),
        "finding_text": finding.get("summary"),
        "presence": finding.get("presence"),
        "status": finding.get("status"),
        "evidence_grade": finding.get("grade"),
        "grade_rationale": finding.get("grade_rationale"),
        "confidence": confidence.get("value"),
        "confidence_kind": confidence.get("kind"),
        "measurement_kind": measurement_kind,
        "measurement_concept_code": measurement_concept.get("code"),
        "measurement_region": primary.get("region"),
        "measurement_count": len(measurements),
        "measurements": measurements_text,
        "value": quantity.get("value"),
        "unit": quantity.get("unit"),
        "slice_index": _slice_index(observation),
        "review_status": _REVIEW_STATUS.get(str((review or {}).get("action")), "unreviewed"),
        "reviewer": (review or {}).get("reviewer"),
        "report_status": study.report_status,
    }
    # Every column must exist even when the evidence has nothing to say, so the
    # CSV writer never has to guess and a spreadsheet never sees a shifted row.
    return {column: record.get(column) for column in FINDING_COLUMNS}


def _sort_key(record: dict) -> tuple:
    slice_index = record.get("slice_index")
    return (
        str(record.get("study_uid") or ""),
        (1, 0) if slice_index is None else (0, int(slice_index)),
        str(record.get("concept_code") or ""),
        str(record.get("finding_id") or ""),
    )


def _measurement_text(measurement: dict) -> str:
    quantity = _mapping(measurement.get("quantity"))
    text = _cell(quantity.get("value"))
    unit = quantity.get("unit")
    if unit:
        text = f"{text} {unit}".strip()
    region = measurement.get("region")
    return f"{text} ({region})" if region else text


def _reviewer_quantity(measurement: dict) -> dict:
    """The one number of a reviewer's hand measurement, with its unit ({} if it has none)."""
    if isinstance(measurement.get("mean"), int | float):
        # A region or a histogram also has a volume: the density is the answer.
        unit = measurement.get("unit") or "HU"
        return {"value": measurement["mean"], "unit": "[hnsf'U]" if unit == "HU" else unit}
    for key, unit in (
        ("long_mm", "mm"),
        ("mm", "mm"),
        ("volume_mm3", "mm3"),
        ("area_mm2", "mm2"),
        ("degrees", "deg"),
        ("value", measurement.get("unit")),
    ):
        if measurement.get(key) is not None:
            return {"value": measurement[key], "unit": unit}
    return {}


def _slice_index(observation: dict | None) -> int | None:
    """The 0-based slice the evidence came from, when the bundle recorded one."""
    geometry = _mapping((observation or {}).get("geometry"))
    voxel = _mapping(geometry.get("voxel"))
    k = voxel.get("k")
    if isinstance(k, bool) or not isinstance(k, (int, float)):
        return None
    return int(k)


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


# ---------------------------------------------------------------------------
# Formats
# ---------------------------------------------------------------------------


def build_payload(
    studies: Iterable[StudyExport],
    *,
    filters: dict | None = None,
    generated_at: datetime | None = None,
) -> dict:
    """The JSON document: what was asked for, what exists, and the counts."""
    ordered = sorted(studies, key=lambda s: s.study_uid)
    records = finding_records(ordered)
    return {
        "generated_at": (generated_at or datetime.now(UTC)).isoformat(),
        "disclaimer": DISCLAIMER,
        "filters": dict(filters or {}),
        "studies": [
            {
                "study_uid": study.study_uid,
                "study_description": study.description,
                "modality": study.modality,
                "body_region": study.body_region,
                "run_id": (study.evidence or {}).get("bundle_id"),
                "has_analysis": study.has_analysis,
                "findings": len(study.findings),
                "report_status": study.report_status,
            }
            for study in ordered
        ],
        "findings": records,
        "counts": {
            "studies": len(ordered),
            "studies_without_analysis": sum(1 for study in ordered if not study.has_analysis),
            "findings": len(records),
            "rejected_excluded": rejected_count(ordered),
        },
    }


def write_csv(
    records: Iterable[dict],
    path: str | Path,
    *,
    bom: bool = False,
    columns: Sequence[str] = FINDING_COLUMNS,
) -> Path:
    """Write the records as RFC 4180 CSV, header once.

    ``bom`` writes a UTF-8 byte order mark. Excel on Windows reads a BOM-less
    UTF-8 file as Latin-1 and mangles accented names, which is exactly the
    "opened in a spreadsheet" failure this export exists to avoid; the flag is
    off by default because it breaks naive ``csv`` readers that do not strip it.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(columns),
            extrasaction="raise",
            lineterminator="\r\n",  # RFC 4180
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for record in records:
            writer.writerow({column: _cell(record.get(column)) for column in columns})
    return target


def write_json(payload: dict, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return target


def _cell(value: Any) -> str:
    """A CSV cell: empty for missing, otherwise the value as written.

    Floats use Python's shortest round-trip repr, so 1.234 stays 1.234 and no
    measurement is rounded by the exporter.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and value[:1] in _FORMULA_PREFIXES:
        # Excel, LibreOffice and Sheets run a cell that starts like this as a
        # formula; a finding text or study description must stay text.
        return "'" + value
    return str(value)


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def resolve_format(path: str | Path, fmt: str | None) -> str:
    """``--format`` wins; otherwise the extension decides."""
    if fmt:
        if fmt not in ("csv", "json"):
            raise BatchExportError(f"unknown format {fmt!r}; use csv or json")
        return fmt
    suffix = Path(path).suffix.lower().lstrip(".")
    if suffix in ("csv", "json"):
        return suffix
    raise BatchExportError(
        f"cannot tell the format from {Path(path).name!r}; use .csv or .json, or pass --format"
    )


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------


def export_batch(
    out: str | Path,
    *,
    store: Any,
    uids: Sequence[str] | None = None,
    limit: int | None = None,
    fmt: str | None = None,
    bom: bool = False,
    generated_at: datetime | None = None,
) -> dict:
    """Select, flatten and write. Returns a summary for the CLI to print."""
    target = Path(out)
    resolved = resolve_format(target, fmt)
    studies = collect_studies(store, uids=uids, limit=limit)
    records = finding_records(studies)
    filters = {
        "study_uids": sorted({uid.strip() for uid in uids if uid and uid.strip()}) if uids else [],
        "limit": None if uids else limit,
    }

    if resolved == "csv":
        write_csv(records, target, bom=bom)
    else:
        write_json(
            build_payload(studies, filters=filters, generated_at=generated_at),
            target,
        )

    return {
        "path": str(target),
        "format": resolved,
        "studies": len(studies),
        "studies_without_analysis": sum(1 for study in studies if not study.has_analysis),
        "findings": len(records),
        "rejected_excluded": rejected_count(studies),
    }


__all__ = [
    "FINDING_COLUMNS",
    "BatchExportError",
    "StudyExport",
    "build_payload",
    "collect_studies",
    "export_batch",
    "finding_records",
    "resolve_format",
    "write_csv",
    "write_json",
]
