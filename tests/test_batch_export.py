"""Batch export: one CSV row per finding, and the JSON document beside it.

These tests run without Postgres: the exporter talks to the store through four
methods, so a fake store proves the flattening, the ordering and the units. The
one database-backed test at the end checks that ``collect_studies`` reads a real
worklist the way the CLI does; it skips cleanly when no test database is up.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from radion.export.batch import (
    FINDING_COLUMNS,
    BatchExportError,
    StudyExport,
    build_payload,
    collect_studies,
    export_batch,
    finding_records,
    resolve_format,
    write_csv,
)

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _evidence(
    study_uid: str,
    *,
    findings: list[dict] | None = None,
    observations: list[dict] | None = None,
) -> dict:
    return {
        "bundle_id": f"bnd-{study_uid}",
        "pipeline_version": "test",
        "findings": findings or [],
        "observations": observations or [],
    }


def _finding(
    study_uid: str,
    *,
    code: str,
    display: str,
    text: str,
    value: float,
    unit: str,
    slice_index: int | None = 0,
    grade: str = "B",
    confidence: float | None = 0.82,
) -> tuple[dict, dict]:
    """A finding plus the observation that localises it on a slice."""
    finding_id = f"fnd-{study_uid}-{code}"
    observation_id = f"obs-{study_uid}-{code}"
    observation = {
        "id": observation_id,
        "study_uid": study_uid,
        "tool_run_id": f"run-{study_uid}",
        "tool_id": "radion.test",
        "geometry": (
            {"frame_of_reference_uid": "1.2.3", "voxel": {"i": 10, "j": 20, "k": slice_index}}
            if slice_index is not None
            else {"frame_of_reference_uid": "1.2.3"}
        ),
    }
    finding = {
        "id": finding_id,
        "study_uid": study_uid,
        "concept": {"system": "SCT", "code": code, "display": display},
        "presence": "present",
        "status": "supported",
        "observation_ids": [observation_id],
        "primary_observation_id": observation_id,
        "grade": grade,
        "grade_rationale": "one quantitative tool with pixel-level geometry",
        "consensus_confidence": (
            {"value": confidence, "kind": "heuristic"} if confidence is not None else {"kind": "n/a"}
        ),
        "summary": text,
        "measurements": [
            {
                "concept": {"system": "SCT", "code": "410668003", "display": "Length"},
                "quantity": {"value": value, "unit": unit},
            }
        ],
    }
    return finding, observation


class FakeStore:
    """The four store methods the exporter uses, over in-memory rows."""

    def __init__(self, studies: list[dict], runs: dict[str, dict]) -> None:
        self.studies = {str(row["study_uid"]): row for row in studies}
        self.runs = runs

    def get_study(self, study_uid: str) -> dict | None:
        return self.studies.get(study_uid)

    def get_run(self, bundle_id: str) -> dict | None:
        return next((r for r in self.runs.values() if r["bundle_id"] == bundle_id), None)

    def latest_run(self, study_uid: str) -> dict | None:
        return self.runs.get(study_uid)

    def list_worklist(self, limit: int = 100) -> list[dict]:
        rows = []
        for study_uid in sorted(self.studies):
            run = self.runs.get(study_uid)
            rows.append({**self.studies[study_uid], "bundle_id": run["bundle_id"] if run else None})
        return rows[:limit]


def _fifty_studies() -> tuple[list[dict], dict[str, dict]]:
    """50 studies, two findings each: one CT attenuation in HU, one MR signal."""
    studies: list[dict] = []
    runs: dict[str, dict] = {}
    for index in range(50):
        study_uid = f"1.2.840.99999.{index:04d}"
        studies.append(
            {
                "study_uid": study_uid,
                "description": f"Tórax {index:02d} — tomografia com contraste",
                "modality": "CT",
                "body_region": "chest",
                "data_class": "restricted",
            }
        )
        attenuation, obs_a = _finding(
            study_uid,
            code="112181",
            display="Mean Attenuation Coefficient",
            text="Nódulo sólido no lobo superior direito",
            value=-34.5,
            unit="[hnsf'U]",
            slice_index=index % 7,
        )
        signal, obs_b = _finding(
            study_uid,
            code="112182",
            display="Signal intensity",
            text="Área de sinal alterado, comparar com exame prévio",
            value=1.234,
            unit="a.u.",
            slice_index=None,
        )
        runs[study_uid] = {
            "bundle_id": f"bnd-{study_uid}",
            "study_uid": study_uid,
            "evidence": _evidence(study_uid, findings=[signal, attenuation], observations=[obs_b, obs_a]),
        }
    return studies, runs


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def test_fifty_studies_give_one_csv_row_per_finding(tmp_path: Path):
    studies, runs = _fifty_studies()
    store = FakeStore(studies, runs)
    out = tmp_path / "findings.csv"

    summary = export_batch(out, store=store, limit=50)

    assert summary == {
        "path": str(out),
        "format": "csv",
        "studies": 50,
        "studies_without_analysis": 0,
        "findings": 100,
        "rejected_excluded": 0,
    }

    with out.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    # Header once, with the documented columns in the documented order.
    assert reader.fieldnames == list(FINDING_COLUMNS)
    assert out.read_text(encoding="utf-8").count("study_uid,") == 1
    # One row per finding, and every study is represented.
    assert len(rows) == 100
    assert len({row["study_uid"] for row in rows}) == 50
    assert sum(len(run["evidence"]["findings"]) for run in runs.values()) == len(rows)

    first = next(row for row in rows if row["concept_code"] == "112181")
    assert first["study_description"].startswith("Tórax")
    assert first["modality"] == "CT"
    assert first["body_region"] == "chest"
    assert first["concept_display"] == "Mean Attenuation Coefficient"
    assert first["evidence_grade"] == "B"
    assert first["confidence"] == "0.82"
    assert first["confidence_kind"] == "heuristic"
    assert first["measurement_kind"] == "Length"
    assert first["value"] == "-34.5"
    assert first["slice_index"] == "0"
    assert first["run_id"] == f"bnd-{first['study_uid']}"
    assert first["tool_run_id"] == f"run-{first['study_uid']}"


def test_row_count_equals_finding_count_including_findings_without_measurement():
    findings = []
    observations = []
    for index in range(5):
        finding, observation = _finding(
            "1.2.3",
            code=f"code{index}",
            display="Finding",
            text=f"finding {index}",
            value=index,
            unit="mm",
            slice_index=index,
        )
        findings.append(finding)
        observations.append(observation)
    # A statement with nothing measured keeps its row.
    findings.append(
        {
            "id": "fnd-unmeasured",
            "study_uid": "1.2.3",
            "concept": {"system": "SCT", "code": "zzz", "display": "Emphysema"},
            "presence": "present",
            "status": "single_source",
            "observation_ids": [],
            "grade": "D",
            "summary": "Emphysema, no measurement",
            "measurements": [],
        }
    )
    study = StudyExport(
        study_uid="1.2.3",
        description="chest",
        modality="CT",
        body_region="chest",
        evidence=_evidence("1.2.3", findings=findings, observations=observations),
    )

    records = finding_records([study])

    assert len(records) == len(findings) == 6
    unmeasured = next(record for record in records if record["finding_id"] == "fnd-unmeasured")
    assert unmeasured["value"] is None
    assert unmeasured["unit"] is None
    assert unmeasured["measurement_count"] == 0
    assert unmeasured["finding_text"] == "Emphysema, no measurement"


def test_ordering_is_stable_and_independent_of_input_order(tmp_path: Path):
    studies, runs = _fifty_studies()
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    reversed_uids = [study["study_uid"] for study in reversed(studies)]

    export_batch(first, store=FakeStore(studies, runs), limit=50)
    export_batch(second, store=FakeStore(studies, runs), uids=reversed_uids)

    assert first.read_bytes() == second.read_bytes()

    with first.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    order = [
        (
            row["study_uid"],
            # A finding with no slice recorded sorts last, not first.
            10**9 if row["slice_index"] == "" else int(row["slice_index"]),
            row["concept_code"],
        )
        for row in rows
    ]
    assert order == sorted(order)


def test_units_survive_the_round_trip_verbatim(tmp_path: Path):
    """No conversion, no prettifying: what the instrument said is what lands."""
    cases = [
        ("112181", "Mean Attenuation Coefficient", -34.5, "[hnsf'U]"),
        ("112182", "Signal intensity", 1.234, "a.u."),
        ("410668003", "Length", 12.0, "mm"),
        ("118565006", "Volume", 842.0, "mm3"),
        ("radion.ratio", "Ratio", 0.75, "1"),
    ]
    findings = []
    observations = []
    for code, display, value, unit in cases:
        finding, observation = _finding(
            "1.2.3", code=code, display=display, text=display, value=value, unit=unit, slice_index=0
        )
        findings.append(finding)
        observations.append(observation)
    study = StudyExport(
        study_uid="1.2.3",
        description="probe",
        modality="MR",
        body_region="chest",
        evidence=_evidence("1.2.3", findings=findings, observations=observations),
    )
    out = tmp_path / "units.csv"

    write_csv(finding_records([study]), out)
    with out.open(newline="", encoding="utf-8") as handle:
        rows = {row["concept_code"]: row for row in csv.DictReader(handle)}

    for code, _display, value, unit in cases:
        assert rows[code]["unit"] == unit, code
        assert rows[code]["value"] == str(value), code

    # And the same strings in the JSON document, not a "converted" number.
    payload = build_payload([study])
    json_units = {finding["concept_code"]: finding["unit"] for finding in payload["findings"]}
    assert json_units == {code: unit for code, _d, _v, unit in cases}


def test_rfc4180_quoting_and_utf8_bom(tmp_path: Path):
    text = 'Lesão "em alvo", com vírgula\ne quebra de linha'
    finding, observation = _finding(
        "1.2.3", code="112181", display="Finding", text=text, value=1.0, unit="mm"
    )
    study = {
        "study_uid": "1.2.3",
        "description": "Tomografia de tórax",
        "modality": "CT",
        "body_region": "chest",
    }
    evidence = _evidence("1.2.3", findings=[finding], observations=[observation])
    store = FakeStore([study], {"1.2.3": {"bundle_id": "bnd-1.2.3", "evidence": evidence}})
    plain = tmp_path / "plain.csv"
    with_bom = tmp_path / "bom.csv"

    export_batch(plain, store=store, limit=10)
    export_batch(with_bom, store=store, limit=10, bom=True)

    assert not plain.read_bytes().startswith(b"\xef\xbb\xbf")
    assert with_bom.read_bytes().startswith(b"\xef\xbb\xbf")
    # RFC 4180: CRLF line endings, quoted fields with the embedded newline.
    assert b"\r\n" in with_bom.read_bytes()
    assert b'"Les\xc3\xa3o ""em alvo"", com v\xc3\xadrgula\ne quebra de linha"' in with_bom.read_bytes()

    for path in (plain, with_bom):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            row = next(csv.DictReader(handle))
        assert row["finding_text"] == text
        assert row["study_description"] == "Tomografia de tórax"


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def test_json_counts_a_study_without_analysis(tmp_path: Path):
    studies, runs = _fifty_studies()
    # One catalogued study that was never analysed: counted, no finding row.
    studies.append(
        {
            "study_uid": "1.2.840.99999.unanalysed",
            "description": "waiting for the queue",
            "modality": "CT",
            "body_region": "chest",
        }
    )
    out = tmp_path / "findings.json"

    summary = export_batch(out, store=FakeStore(studies, runs), limit=100)

    assert summary["studies"] == 51
    assert summary["studies_without_analysis"] == 1
    assert summary["findings"] == 100

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert set(payload) == {
        "generated_at",
        "disclaimer",
        "filters",
        "studies",
        "findings",
        "counts",
    }
    assert payload["counts"] == {
        "studies": 51,
        "studies_without_analysis": 1,
        "findings": 100,
        "rejected_excluded": 0,
    }
    assert payload["filters"] == {"study_uids": [], "limit": 100}
    assert len(payload["studies"]) == 51
    assert len(payload["findings"]) == 100

    missing = next(s for s in payload["studies"] if s["study_uid"].endswith("unanalysed"))
    assert missing["has_analysis"] is False
    assert missing["findings"] == 0
    assert missing["run_id"] is None
    assert all(f["study_uid"] != missing["study_uid"] for f in payload["findings"])

    # The JSON finding carries native numbers, not spreadsheet strings.
    finding = payload["findings"][0]
    assert isinstance(finding["value"], float)
    assert set(finding) == set(FINDING_COLUMNS)


def test_json_filters_record_an_explicit_uid_list(tmp_path: Path):
    studies, runs = _fifty_studies()
    uids = [study["study_uid"] for study in studies[:3]]
    out = tmp_path / "three.json"

    export_batch(out, store=FakeStore(studies, runs), uids=uids)

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["filters"] == {"study_uids": sorted(uids), "limit": None}
    assert payload["counts"]["studies"] == 3
    assert payload["counts"]["findings"] == 6


# ---------------------------------------------------------------------------
# Selection and errors
# ---------------------------------------------------------------------------


def test_unknown_uid_is_an_error_not_a_silent_gap():
    studies, runs = _fifty_studies()
    store = FakeStore(studies, runs)

    with pytest.raises(BatchExportError, match="unknown study uid"):
        collect_studies(store, uids=[studies[0]["study_uid"], "1.2.3.4.5.nope"])


def test_explicit_uids_and_worklist_limit_disagree_only_in_selection():
    studies, runs = _fifty_studies()
    store = FakeStore(studies, runs)

    from_uids = collect_studies(store, uids=[studies[7]["study_uid"]])
    from_worklist = collect_studies(store, limit=50)

    assert [study.study_uid for study in from_uids] == [studies[7]["study_uid"]]
    assert len(from_worklist) == 50


def test_format_comes_from_the_extension_or_the_flag(tmp_path: Path):
    assert resolve_format("findings.csv", None) == "csv"
    assert resolve_format("findings.JSON", None) == "json"
    assert resolve_format("findings.txt", "csv") == "csv"
    with pytest.raises(BatchExportError, match="cannot tell the format"):
        resolve_format("findings.txt", None)
    with pytest.raises(BatchExportError, match="unknown format"):
        resolve_format("findings.csv", "xlsx")


def test_limit_without_uids_is_required_and_positive():
    studies, runs = _fifty_studies()
    store = FakeStore(studies, runs)
    with pytest.raises(BatchExportError, match="worklist limit"):
        collect_studies(store)
    with pytest.raises(BatchExportError, match="positive"):
        collect_studies(store, limit=0)


def test_cli_export_writes_the_csv(tmp_path: Path, monkeypatch):
    """End to end through argparse and the store the CLI builds."""
    from radion import cli

    studies, runs = _fifty_studies()
    store = FakeStore(studies, runs)
    monkeypatch.setattr("radion.storage.db.Store", lambda url: store)
    monkeypatch.setenv("RADION_DATABASE_URL", "postgresql+psycopg://unused/unused")
    from radion.config import reset_settings_cache

    reset_settings_cache()

    out = tmp_path / "cli.csv"
    code = cli.main(["export", "--out", str(out), "--limit", "50", "--bom"])

    assert code == 0
    with out.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 100


# ---------------------------------------------------------------------------
# The real store (skips without a test database)
# ---------------------------------------------------------------------------


def test_collect_studies_reads_a_real_worklist(store):
    """The DB path: catalog row -> latest run -> evidence -> CSV."""
    from datetime import UTC, datetime

    study_uid = "1.2.826.0.1.3680043.10.3397.999.batch"
    store.upsert_study(
        {
            "study_uid": study_uid,
            "study_date": datetime(2026, 11, 22, tzinfo=UTC),
            "description": "batch export test",
            "modality": "CT",
            "body_region": "chest",
            "primary_series_uid": None,
            "classification": "{}",
            "series": "[]",
        }
    )
    finding, observation = _finding(
        study_uid,
        code="112181",
        display="Mean Attenuation Coefficient",
        text="Nódulo calcificado",
        value=310.0,
        unit="[hnsf'U]",
        slice_index=3,
    )
    evidence = _evidence(study_uid, findings=[finding], observations=[observation])
    bundle_id = evidence["bundle_id"]
    store.save_run(
        bundle_id=bundle_id,
        study_uid=study_uid,
        pipeline_version="test",
        evidence=evidence,
        report=None,
        metrics={},
        tool_ids=["radion.test"],
        content_key=bundle_id,
    )
    store.touch_study_analyzed(study_uid)

    selected = collect_studies(store, uids=[study_uid])

    assert [study.study_uid for study in selected] == [study_uid]
    assert selected[0].has_analysis
    record = finding_records(selected)[0]
    assert record["run_id"] == bundle_id
    assert record["unit"] == "[hnsf'U]"
    assert record["value"] == 310.0
    assert record["slice_index"] == 3

    from_worklist = {study.study_uid: study for study in collect_studies(store, limit=200)}
    assert from_worklist[study_uid].has_analysis


# ---------------------------------------------------------------------------
# Review gate (issue #15): review state travels with every row
# ---------------------------------------------------------------------------


class ReviewedStore(FakeStore):
    """FakeStore plus finding reviews and a study report."""

    def __init__(self, studies, runs, reviews, report=None) -> None:
        super().__init__(studies, runs)
        self.reviews = reviews
        self.report = report

    def list_reviews(self, *, study_uid=None, run_id=None, limit=200):
        return [r for r in self.reviews if r["study_uid"] == study_uid][:limit]

    def get_study_report(self, study_uid):
        return self.report


def _one_study_two_findings():
    study_uid = "1.2.840.99999.7777"
    a, oa = _finding(study_uid, code="111", display="Nodule", text="nodule", value=6.0, unit="mm")
    b, ob = _finding(study_uid, code="222", display="Mass", text="mass", value=30.0, unit="mm")
    studies = [{"study_uid": study_uid, "description": "chest", "modality": "CT", "body_region": "chest"}]
    runs = {study_uid: {"bundle_id": f"bnd-{study_uid}", "evidence": _evidence(study_uid, findings=[a, b], observations=[oa, ob])}}
    return study_uid, a, b, studies, runs


def test_rejected_finding_is_left_out_and_unreviewed_is_marked(tmp_path: Path):
    study_uid, accepted, rejected, studies, runs = _one_study_two_findings()
    reviews = [
        {"study_uid": study_uid, "finding_id": rejected["id"], "action": "reject", "reviewer": "Ana Lima"},
        {"study_uid": study_uid, "finding_id": accepted["id"], "action": "accept", "reviewer": "Ana Lima"},
    ]
    store = ReviewedStore(studies, runs, reviews)
    records = finding_records(collect_studies(store, uids=[study_uid]))
    assert [r["finding_id"] for r in records] == [accepted["id"]]
    assert records[0]["review_status"] == "accepted"
    assert records[0]["reviewer"] == "Ana Lima"
    assert records[0]["report_status"] == "unsigned"

    summary = export_batch(tmp_path / "out.json", store=store, uids=[study_uid])
    assert summary["findings"] == 1
    assert summary["rejected_excluded"] == 1

    # Nobody reviewed anything: every row says so.
    plain = finding_records(collect_studies(ReviewedStore(studies, runs, []), uids=[study_uid]))
    assert {r["review_status"] for r in plain} == {"unreviewed"}


def test_a_corrected_row_carries_the_reviewers_measurement_never_the_machines(tmp_path: Path):
    study_uid, nodule, mass, studies, runs = _one_study_two_findings()
    reviews = [
        {"study_uid": study_uid, "finding_id": nodule["id"], "action": "correct", "reviewer": "Ana Lima",
         "measurement": {"kind": "bidimensional", "long_mm": 9.5, "short_mm": 4.0}},
        {"study_uid": study_uid, "finding_id": mass["id"], "action": "correct", "reviewer": "Ana Lima",
         "measurement_id": "m-1", "measurement": None},
    ]
    rows = finding_records(collect_studies(ReviewedStore(studies, runs, reviews), uids=[study_uid]))
    by_id = {r["finding_id"]: r for r in rows}
    corrected = by_id[nodule["id"]]
    assert corrected["review_status"] == "corrected"
    assert (corrected["value"], corrected["unit"]) == (9.5, "mm")
    assert corrected["measurements"] == "9.5 × 4.0 mm"
    # The reviewer's measurement could not be read back: no number is better than the wrong one.
    unknown = by_id[mass["id"]]
    assert (unknown["value"], unknown["unit"], unknown["measurements"]) == (None, None, "")


def test_a_corrected_density_is_exported_as_a_density_not_as_the_regions_volume():
    study_uid, nodule, _, studies, runs = _one_study_two_findings()
    reviews = [
        {"study_uid": study_uid, "finding_id": nodule["id"], "action": "correct", "reviewer": "Ana Lima",
         "measurement": {"kind": "roi", "mean": -612.0, "volume_mm3": 523.6, "unit": "HU"}},
    ]
    rows = finding_records(collect_studies(ReviewedStore(studies, runs, reviews), uids=[study_uid]))
    row = next(r for r in rows if r["finding_id"] == nodule["id"])
    assert (row["value"], row["unit"], row["measurements"]) == (-612.0, "[hnsf'U]", "mean -612.0 HU")


def test_report_status_is_signed_only_for_the_signed_bundle():
    study_uid, _, _, studies, runs = _one_study_two_findings()
    runs[study_uid]["evidence_digest"] = "sha256:read"
    signed = {
        "status": "signed",
        "signed_by": "Ana Lima",
        "signed_bundle_id": f"bnd-{study_uid}",
        "signed_digest": "sha256:read",
    }
    stale = {**signed, "signed_bundle_id": "bnd-some-older-result"}
    rows = finding_records(collect_studies(ReviewedStore(studies, runs, [], signed), uids=[study_uid]))
    assert {r["report_status"] for r in rows} == {"signed"}
    rows = finding_records(collect_studies(ReviewedStore(studies, runs, [], stale), uids=[study_uid]))
    assert {r["report_status"] for r in rows} == {"unsigned"}
    # Same bundle id, but the stored result was replaced after signing.
    replaced = {**signed, "signed_digest": "sha256:what-was-read-before"}
    rows = finding_records(collect_studies(ReviewedStore(studies, runs, [], replaced), uids=[study_uid]))
    assert {r["report_status"] for r in rows} == {"unsigned"}
    # A console placeholder signed it: nobody did.
    nobody = {**signed, "signed_by": "dr.local"}
    rows = finding_records(collect_studies(ReviewedStore(studies, runs, [], nobody), uids=[study_uid]))
    assert {r["report_status"] for r in rows} == {"unsigned"}


def test_csv_cells_cannot_become_formulas(tmp_path: Path):
    study_uid = "1.2.840.99999.8888"
    evil, obs = _finding(
        study_uid, code="333", display="=HYPERLINK(\"http://x\")", text="+cmd|' /C calc'!A0",
        value=-12.5, unit="mm",
    )
    studies = [{"study_uid": study_uid, "description": "@SUM(A1:A2)", "modality": "CT", "body_region": "chest"}]
    runs = {study_uid: {"bundle_id": "b", "evidence": _evidence(study_uid, findings=[evil], observations=[obs])}}
    out = write_csv(finding_records(collect_studies(FakeStore(studies, runs), uids=[study_uid])), tmp_path / "x.csv")
    row = next(csv.DictReader(out.open(encoding="utf-8")))
    assert row["concept_display"].startswith("'=")
    assert row["finding_text"].startswith("'+")
    assert row["study_description"].startswith("'@")
    # A number stays a number: only text is neutralised.
    assert row["value"] == "-12.5"
