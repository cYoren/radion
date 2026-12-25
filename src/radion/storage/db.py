"""Postgres schema, queue and repository.

Storage decisions (see ADR 0007):

* **One immutable JSONB document per analysis run.** The evidence bundle is the
  unit of record: it is written once, never mutated, and queried with JSONB
  operators. Normalising fourteen evidence tables would buy joins nobody runs
  and would risk the bundle and its tables disagreeing.
* **A small catalog table** so listing studies does not mean scanning bundles.
* **The job queue is a table**, using ``FOR UPDATE SKIP LOCKED`` with an
  idempotency index. No Redis, no broker, no second system to operate.
* **An append-only audit log** for access and actions.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

metadata = MetaData()

# The worklist's bulk batch records live in ``system_state`` under this prefix.
_BULK_BATCH_PREFIX = "bulk_batch:"


def _bulk_batch_key(batch_id: str) -> str:
    return f"{_BULK_BATCH_PREFIX}{batch_id}"

studies = Table(
    "studies",
    metadata,
    Column("study_uid", String(128), primary_key=True),
    Column("study_date", DateTime(timezone=True)),
    Column("description", Text),
    Column("modality", String(16)),
    Column("body_region", String(32)),
    Column("primary_series_uid", String(128)),
    Column("classification", JSONB),
    Column("series", JSONB),
    Column("first_seen_at", DateTime(timezone=True), server_default=func.now()),
    Column("last_analyzed_at", DateTime(timezone=True)),
)

analysis_runs = Table(
    "analysis_runs",
    metadata,
    Column("bundle_id", String(64), primary_key=True),
    Column("study_uid", String(128), index=True, nullable=False),
    Column("pipeline_version", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("evidence", JSONB, nullable=False),
    Column("report", JSONB),
    Column("metrics", JSONB),
    Column("tool_ids", JSONB),
    # Denormalised for "does this study already have a run with these tools?"
    Column("content_key", String(96), index=True),
    Column("evidence_digest", String(80)),
)

jobs = Table(
    "jobs",
    metadata,
    Column("id", PGUUID(as_uuid=False), primary_key=True),
    Column("kind", String(32), nullable=False),
    Column("study_uid", String(128), nullable=False),
    Column("payload", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("status", String(16), nullable=False, server_default=text("'pending'")),
    Column("attempts", Integer, nullable=False, server_default=text("0")),
    Column("max_attempts", Integer, nullable=False, server_default=text("3")),
    Column("idempotency_key", String(160), nullable=False),
    Column("available_at", DateTime(timezone=True), server_default=func.now()),
    Column("locked_at", DateTime(timezone=True)),
    Column("locked_by", String(64)),
    Column("last_error", Text),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), server_default=func.now()),
)

audit_log = Table(
    "audit_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("at", DateTime(timezone=True), server_default=func.now(), index=True),
    Column("actor", String(128)),
    Column("action", String(64), nullable=False),
    Column("study_uid", String(128), index=True),
    Column("detail", JSONB),
    Column("success", Boolean, server_default=text("true")),
)


DDL = [
    """CREATE TABLE IF NOT EXISTS system_state (
        key VARCHAR(64) PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TIMESTAMPTZ DEFAULT now()
    )""",
    """CREATE TABLE IF NOT EXISTS studies (
        study_uid VARCHAR(128) PRIMARY KEY,
        study_date TIMESTAMPTZ,
        description TEXT,
        modality VARCHAR(16),
        body_region VARCHAR(32),
        primary_series_uid VARCHAR(128),
        classification JSONB,
        series JSONB,
        data_class VARCHAR(24) NOT NULL DEFAULT 'restricted',
        from_dicom BOOLEAN NOT NULL DEFAULT true,
        deidentified_by VARCHAR(128),
        deidentified_at TIMESTAMPTZ,
        first_seen_at TIMESTAMPTZ DEFAULT now(),
        last_analyzed_at TIMESTAMPTZ
    )""",
    "ALTER TABLE studies ADD COLUMN IF NOT EXISTS data_class VARCHAR(24) NOT NULL DEFAULT 'restricted'",
    "ALTER TABLE studies ADD COLUMN IF NOT EXISTS from_dicom BOOLEAN NOT NULL DEFAULT true",
    "ALTER TABLE studies ADD COLUMN IF NOT EXISTS deidentified_by VARCHAR(128)",
    "ALTER TABLE studies ADD COLUMN IF NOT EXISTS deidentified_at TIMESTAMPTZ",
    """CREATE TABLE IF NOT EXISTS analysis_runs (
        bundle_id VARCHAR(64) PRIMARY KEY,
        study_uid VARCHAR(128) NOT NULL,
        pipeline_version VARCHAR(64) NOT NULL,
        created_at TIMESTAMPTZ DEFAULT now(),
        evidence JSONB NOT NULL,
        report JSONB,
        metrics JSONB,
        tool_ids JSONB,
        content_key VARCHAR(96)
    )""",
    "CREATE INDEX IF NOT EXISTS ix_runs_study ON analysis_runs (study_uid, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_runs_content_key ON analysis_runs (content_key)",
    "CREATE INDEX IF NOT EXISTS ix_runs_evidence_gin ON analysis_runs USING GIN (evidence jsonb_path_ops)",
    """CREATE TABLE IF NOT EXISTS jobs (
        id UUID PRIMARY KEY,
        kind VARCHAR(32) NOT NULL,
        study_uid VARCHAR(128) NOT NULL,
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        status VARCHAR(16) NOT NULL DEFAULT 'pending',
        attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        idempotency_key VARCHAR(160) NOT NULL,
        available_at TIMESTAMPTZ DEFAULT now(),
        locked_at TIMESTAMPTZ,
        locked_by VARCHAR(64),
        last_error TEXT,
        created_at TIMESTAMPTZ DEFAULT now(),
        updated_at TIMESTAMPTZ DEFAULT now()
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS ux_jobs_active
       ON jobs (idempotency_key)
       WHERE status IN ('pending', 'running')""",
    "CREATE INDEX IF NOT EXISTS ix_jobs_poll ON jobs (status, available_at)",
    # A worklist batch reads every job of up to 500 studies in one query; without
    # this it is one sequential scan per page of rows.
    "CREATE INDEX IF NOT EXISTS ix_jobs_study ON jobs (study_uid, created_at DESC)",
    """CREATE TABLE IF NOT EXISTS audit_log (
        id SERIAL PRIMARY KEY,
        at TIMESTAMPTZ DEFAULT now(),
        actor VARCHAR(128),
        action VARCHAR(64) NOT NULL,
        study_uid VARCHAR(128),
        detail JSONB,
        success BOOLEAN DEFAULT true
    )""",
    "CREATE INDEX IF NOT EXISTS ix_audit_at ON audit_log (at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_audit_study ON audit_log (study_uid)",
    """CREATE TABLE IF NOT EXISTS finding_reviews (
        id SERIAL PRIMARY KEY,
        run_id VARCHAR(64) NOT NULL,
        study_uid VARCHAR(128) NOT NULL,
        finding_id VARCHAR(128) NOT NULL,
        action VARCHAR(16) NOT NULL,
        measurement_id VARCHAR(96),
        measurement JSONB,
        concept JSONB,
        point_mm JSONB,
        reviewer VARCHAR(128) NOT NULL,
        note TEXT,
        at TIMESTAMPTZ DEFAULT now(),
        UNIQUE (run_id, finding_id)
    )""",
    "CREATE INDEX IF NOT EXISTS ix_reviews_study ON finding_reviews (study_uid, at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_reviews_run ON finding_reviews (run_id)",
    """CREATE TABLE IF NOT EXISTS study_reports (
        study_uid VARCHAR(128) PRIMARY KEY,
        run_id VARCHAR(64),
        exam_type VARCHAR(64) NOT NULL DEFAULT 'chest_ct',
        language VARCHAR(16) NOT NULL DEFAULT 'en',
        sections JSONB NOT NULL,
        impression JSONB NOT NULL,
        links JSONB NOT NULL DEFAULT '{}'::jsonb,
        reviewer VARCHAR(128),
        updated_at TIMESTAMPTZ DEFAULT now()
    )""",
    # Result versioning: the bundle id names the computation, the digest names
    # what it produced. A sign-off binds to both (see save_study_report).
    "ALTER TABLE analysis_runs ADD COLUMN IF NOT EXISTS evidence_digest VARCHAR(80)",
    # Review gate: a report is a draft until a named reviewer signs one exact
    # result version; every save bumps the version so a stale tab conflicts.
    "ALTER TABLE study_reports ADD COLUMN IF NOT EXISTS status VARCHAR(16) NOT NULL DEFAULT 'draft'",
    "ALTER TABLE study_reports ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1",
    "ALTER TABLE study_reports ADD COLUMN IF NOT EXISTS signed_by VARCHAR(128)",
    "ALTER TABLE study_reports ADD COLUMN IF NOT EXISTS signed_at TIMESTAMPTZ",
    "ALTER TABLE study_reports ADD COLUMN IF NOT EXISTS signed_bundle_id VARCHAR(64)",
    "ALTER TABLE study_reports ADD COLUMN IF NOT EXISTS signed_digest VARCHAR(80)",
]


#: Advisory lock id held while the schema is migrated ("radion" in ASCII).
MIGRATE_LOCK_KEY = 0x7261_6469_6F6E

#: Names a console fills in when nobody typed one. A signature is a named
#: person's act, so none of these can sign a report or verify an SR.
PLACEHOLDER_REVIEWERS = frozenset(
    {
        "local-reviewer",
        "local reviewer",
        "dr.local",
        "dr. local",
        "dr local",
        "reviewer",
        "local",
        "unknown",
        "anonymous",
        "anon",
        "user",
        "admin",
        "test",
        "n/a",
        "none",
        "null",
    }
)


#: Titles that may precede a name ("Dra. Ana Souza") but are not one alone.
_SIGNER_TITLES = frozenset({"dr", "dra", "dr(a)", "doctor", "doutor", "doutora", "prof", "profa"})


def signing_name_problem(name: str | None) -> str | None:
    """Why ``name`` cannot sign a report, or ``None`` if it can.

    Real names pass however they are written (accents, a single name, hyphens,
    apostrophes, a title in front); empty strings, console placeholders such as
    "dr.local" (also behind a title: "Dr. Reviewer"), a bare title and strings
    with no letters do not.
    """
    cleaned = " ".join(str(name or "").split())
    if not cleaned:
        return "signing a report needs a named reviewer"
    placeholder = (
        f"{cleaned!r} is a placeholder, not a reviewer's name; type your own name in the "
        "reviewer box before signing"
    )
    if cleaned.casefold() in PLACEHOLDER_REVIEWERS:
        return placeholder
    if not any(ch.isalpha() for ch in cleaned):
        return f"{cleaned!r} is not a reviewer's name"
    words = cleaned.split(" ")
    while words and words[0].casefold().rstrip(".") in _SIGNER_TITLES:
        words = words[1:]
    if not words:
        return f"{cleaned!r} is a title, not a reviewer's name"
    if " ".join(words).casefold() in PLACEHOLDER_REVIEWERS:
        return placeholder
    return None


class ReportConflict(RuntimeError):
    """A report save was based on a version that is no longer current."""

    def __init__(self, current_version: int) -> None:
        super().__init__(
            f"the report changed since you opened it (now version {current_version}); "
            "reload it before saving"
        )
        self.current_version = current_version


class Store:
    def __init__(self, database_url: str) -> None:
        self.engine: Engine = create_engine(database_url, pool_pre_ping=True, pool_size=5, max_overflow=5)

    # -- lifecycle --------------------------------------------------------
    def migrate(self, *, lock_wait_s: float = 300.0) -> None:
        """Create or upgrade the schema.

        Waits at most ``lock_wait_s`` for any one lock (the migration lock or a
        table another session holds), then raises: a stuck peer must make start
        fail with a reason, not hang the console with no word.
        """
        from sqlalchemy.exc import OperationalError

        try:
            with self.conn() as connection:
                connection.execute(
                    text("SELECT set_config('lock_timeout', :ms, true)"),
                    {"ms": f"{max(1, int(lock_wait_s * 1000))}ms"},
                )
                # The app, the worker and the desktop shell all migrate at start and
                # may start together: serialise them, so two CREATE ... IF NOT EXISTS
                # on a fresh database cannot both pass the check and one fail. The
                # lock is transaction-scoped: commit or rollback always releases it.
                connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATE_LOCK_KEY})
                for statement in DDL:
                    connection.execute(text(statement))
        except OperationalError as exc:
            if getattr(exc.orig, "sqlstate", None) != "55P03":  # lock_not_available
                raise
            raise RuntimeError(
                f"database schema migration waited more than {lock_wait_s:.0f}s for a lock; "
                "another Radion process may be stuck migrating, or a session is holding a table. "
                "Stop the other process (or end that session) and start again."
            ) from exc

    @contextmanager
    def conn(self) -> Iterator[Any]:
        with self.engine.begin() as connection:
            yield connection

    def healthy(self) -> bool:
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception:  # noqa: BLE001
            return False

    # -- studies ----------------------------------------------------------
    def upsert_study(self, payload: dict) -> None:
        explicit_class = payload.get("data_class")
        params = {
            **payload,
            "data_class": explicit_class or "restricted",
            "explicit_data_class": explicit_class,
            "from_dicom": payload.get("from_dicom", True),
        }
        statement = text(
            """
            INSERT INTO studies (study_uid, study_date, description, modality, body_region,
                                 primary_series_uid, classification, series, data_class, from_dicom)
            VALUES (:study_uid, :study_date, :description, :modality, :body_region,
                    :primary_series_uid, CAST(:classification AS jsonb), CAST(:series AS jsonb),
                    :data_class, :from_dicom)
            ON CONFLICT (study_uid) DO UPDATE SET
                study_date = EXCLUDED.study_date,
                description = EXCLUDED.description,
                modality = EXCLUDED.modality,
                body_region = EXCLUDED.body_region,
                primary_series_uid = EXCLUDED.primary_series_uid,
                classification = EXCLUDED.classification,
                series = EXCLUDED.series,
                data_class = COALESCE(:explicit_data_class, studies.data_class),
                from_dicom = EXCLUDED.from_dicom
            """
        )
        with self.conn() as connection:
            connection.execute(statement, params)

    def set_study_data_class(
        self,
        study_uid: str,
        *,
        data_class: str | None = None,
        deidentified_by: str | None = None,
    ) -> None:
        with self.conn() as connection:
            if data_class is not None:
                connection.execute(
                    text("UPDATE studies SET data_class = :dc WHERE study_uid = :uid"),
                    {"dc": data_class, "uid": study_uid},
                )
            if deidentified_by is not None:
                connection.execute(
                    text(
                        """UPDATE studies
                           SET deidentified_by = :actor, deidentified_at = now()
                           WHERE study_uid = :uid"""
                    ),
                    {"actor": deidentified_by, "uid": study_uid},
                )

    def list_studies(self, limit: int = 50) -> list[dict]:
        with self.conn() as connection:
            rows = connection.execute(
                text(
                    """SELECT study_uid, study_date, description, modality, body_region,
                              data_class, from_dicom, deidentified_by, deidentified_at,
                              last_analyzed_at,
                              (SELECT count(*) FROM analysis_runs r WHERE r.study_uid = s.study_uid) AS run_count
                       FROM studies s ORDER BY COALESCE(last_analyzed_at, first_seen_at) DESC LIMIT :limit"""
                ),
                {"limit": limit},
            ).mappings()
            return [dict(row) for row in rows]

    def list_worklist(self, limit: int = 100) -> list[dict]:
        """Studies with their latest analysis and any failed tool runs, newest first."""
        with self.conn() as connection:
            rows = connection.execute(
                text(
                    """SELECT s.study_uid, s.study_date, s.description, s.modality,
                              s.body_region, s.data_class, s.from_dicom,
                              s.deidentified_by, s.deidentified_at, s.last_analyzed_at,
                              r.bundle_id, r.created_at AS run_created_at,
                              COALESCE((
                                  SELECT jsonb_agg(DISTINCT run ->> 'tool_id' ORDER BY run ->> 'tool_id')
                                  FROM jsonb_array_elements(r.evidence -> 'runs') AS run
                                  WHERE run ->> 'status' IN ('failed', 'timeout')
                              ), '[]'::jsonb) AS failed_tools
                       FROM studies s
                       LEFT JOIN LATERAL (
                           SELECT bundle_id, created_at, evidence
                           FROM analysis_runs r
                           WHERE r.study_uid = s.study_uid
                           ORDER BY r.created_at DESC LIMIT 1
                       ) r ON TRUE
                       ORDER BY COALESCE(s.last_analyzed_at, s.first_seen_at) DESC, s.study_uid
                       LIMIT :limit"""
                ),
                {"limit": limit},
            ).mappings()
            return [dict(row) for row in rows]

    def get_study(self, study_uid: str) -> dict | None:
        with self.conn() as connection:
            row = connection.execute(
                text("SELECT * FROM studies WHERE study_uid = :uid"), {"uid": study_uid}
            ).mappings().first()
            return dict(row) if row else None

    def study_labels(self, study_uids: list[str]) -> dict[str, str]:
        with self.conn() as connection:
            rows = connection.execute(
                text("SELECT study_uid, description FROM studies WHERE study_uid = ANY(:uids)"),
                {"uids": study_uids},
            )
            return {uid: description or uid for uid, description in rows}

    def matching_study_uids(self, query: str) -> list[str]:
        with self.conn() as connection:
            return list(connection.execute(
                text("SELECT study_uid FROM studies WHERE strpos(lower(description), lower(:query)) > 0"),
                {"query": query},
            ).scalars())

    def existing_study_uids(self, study_uids: list[str]) -> set[str]:
        """Which of these uids the worklist actually has.

        A bulk action must report the uids it does not know about, one line per
        item, without asking the database 500 times to find out.
        """
        if not study_uids:
            return set()
        with self.conn() as connection:
            rows = connection.execute(
                text("SELECT study_uid FROM studies WHERE study_uid = ANY(:uids)"),
                {"uids": list(study_uids)},
            ).all()
            return {str(row[0]) for row in rows}

    def touch_study_analyzed(self, study_uid: str) -> None:
        with self.conn() as connection:
            connection.execute(
                text("UPDATE studies SET last_analyzed_at = now() WHERE study_uid = :uid"),
                {"uid": study_uid},
            )

    # -- runs -------------------------------------------------------------
    def save_run(
        self,
        *,
        bundle_id: str,
        study_uid: str,
        pipeline_version: str,
        evidence: dict,
        report: dict | None,
        metrics: dict,
        tool_ids: list[str],
        content_key: str,
        evidence_digest: str | None = None,
    ) -> str:
        """Store a run; return ``inserted``, ``unchanged`` or ``replaced``.

        The same bundle id with the same digest is the same result and is left
        alone. The same id with a *different* digest means the stored bundle is
        stale (a non-deterministic tool, or a key that did not capture an
        input): the new result replaces it, so what is stored is what was just
        exported, and any sign-off on the old digest stops matching.
        """
        with self.conn() as connection:
            row = connection.execute(
                text(
                    """
                    INSERT INTO analysis_runs
                        (bundle_id, study_uid, pipeline_version, evidence, report, metrics,
                         tool_ids, content_key, evidence_digest)
                    VALUES
                        (:bundle_id, :study_uid, :pipeline_version,
                         CAST(:evidence AS jsonb), CAST(:report AS jsonb), CAST(:metrics AS jsonb),
                         CAST(:tool_ids AS jsonb), :content_key, :evidence_digest)
                    ON CONFLICT (bundle_id) DO UPDATE SET
                        evidence = EXCLUDED.evidence,
                        report = EXCLUDED.report,
                        metrics = EXCLUDED.metrics,
                        tool_ids = EXCLUDED.tool_ids,
                        pipeline_version = EXCLUDED.pipeline_version,
                        evidence_digest = EXCLUDED.evidence_digest,
                        created_at = now()
                    WHERE EXCLUDED.evidence_digest IS NOT NULL
                      AND analysis_runs.evidence_digest IS DISTINCT FROM EXCLUDED.evidence_digest
                    RETURNING (xmax = 0) AS inserted
                    """
                ),
                {
                    "bundle_id": bundle_id,
                    "study_uid": study_uid,
                    "pipeline_version": pipeline_version,
                    "evidence": json.dumps(evidence),
                    "report": json.dumps(report) if report is not None else None,
                    "metrics": json.dumps(metrics),
                    "tool_ids": json.dumps(tool_ids),
                    "content_key": content_key,
                    "evidence_digest": evidence_digest,
                },
            ).first()
        if row is None:
            return "unchanged"
        return "inserted" if row[0] else "replaced"

    def get_run(self, bundle_id: str) -> dict | None:
        with self.conn() as connection:
            row = connection.execute(
                text("SELECT * FROM analysis_runs WHERE bundle_id = :id"), {"id": bundle_id}
            ).mappings().first()
            return dict(row) if row else None

    def latest_run(self, study_uid: str) -> dict | None:
        with self.conn() as connection:
            row = connection.execute(
                text(
                    """SELECT * FROM analysis_runs WHERE study_uid = :uid
                       ORDER BY created_at DESC LIMIT 1"""
                ),
                {"uid": study_uid},
            ).mappings().first()
            return dict(row) if row else None

    def find_run_by_content_key(self, content_key: str) -> dict | None:
        with self.conn() as connection:
            row = connection.execute(
                text(
                    """SELECT * FROM analysis_runs WHERE content_key = :key
                       ORDER BY created_at DESC LIMIT 1"""
                ),
                {"key": content_key},
            ).mappings().first()
            return dict(row) if row else None

    def list_runs(self, study_uid: str, limit: int = 20) -> list[dict]:
        with self.conn() as connection:
            rows = connection.execute(
                text(
                    """SELECT bundle_id, study_uid, pipeline_version, created_at, tool_ids, metrics
                       FROM analysis_runs WHERE study_uid = :uid
                       ORDER BY created_at DESC LIMIT :limit"""
                ),
                {"uid": study_uid, "limit": limit},
            ).mappings()
            return [dict(row) for row in rows]

    # -- worklist bulk batches --------------------------------------------
    def get_state(self, key: str) -> str | None:
        with self.conn() as connection:
            row = connection.execute(
                text("SELECT value FROM system_state WHERE key = :key"), {"key": key}
            ).first()
            return str(row[0]) if row else None

    def save_bulk_batch(self, batch_id: str, payload: dict, *, keep: int = 200) -> None:
        """Remember a bulk action's selection so the page can poll it by id.

        This answers a progress poll, it is not an audit trail (the audit log
        is): only the most recent ``keep`` batches are retained.
        """
        with self.conn() as connection:
            connection.execute(
                text(
                    """INSERT INTO system_state (key, value) VALUES (:key, :value)
                       ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()"""
                ),
                {"key": _bulk_batch_key(batch_id), "value": json.dumps(payload)},
            )
            connection.execute(
                text(
                    """DELETE FROM system_state WHERE key IN (
                           SELECT key FROM system_state WHERE key LIKE 'bulk_batch:%'
                           ORDER BY updated_at DESC OFFSET :keep)"""
                ),
                {"keep": keep},
            )

    def get_bulk_batch(self, batch_id: str) -> dict | None:
        raw = self.get_state(_bulk_batch_key(batch_id))
        return json.loads(raw) if raw else None

    # -- audit ------------------------------------------------------------
    def audit(
        self,
        *,
        action: str,
        actor: str | None = None,
        study_uid: str | None = None,
        detail: dict | None = None,
        success: bool = True,
    ) -> None:
        with self.conn() as connection:
            connection.execute(
                text(
                    """INSERT INTO audit_log (actor, action, study_uid, detail, success)
                       VALUES (:actor, :action, :study_uid, CAST(:detail AS jsonb), :success)"""
                ),
                {
                    "actor": actor,
                    "action": action,
                    "study_uid": study_uid,
                    "detail": json.dumps(detail or {}),
                    "success": success,
                },
            )

    def recent_audit(self, limit: int = 100) -> list[dict]:
        with self.conn() as connection:
            rows = connection.execute(
                text("SELECT * FROM audit_log ORDER BY at DESC LIMIT :limit"), {"limit": limit}
            ).mappings()
            return [dict(row) for row in rows]

    # -- reviews and reading-room reports ---------------------------------
    def save_review(
        self,
        *,
        run_id: str,
        study_uid: str,
        finding_id: str,
        action: str,
        reviewer: str,
        measurement_id: str | None = None,
        measurement: dict | None = None,
        concept: dict | None = None,
        point_mm: list[float] | tuple[float, ...] | None = None,
        note: str | None = None,
    ) -> dict:
        if action not in ("accept", "correct", "reject"):
            raise ValueError(f"invalid review action {action!r}")
        if not reviewer.strip():
            raise ValueError("reviewer is required")
        with self.conn() as connection:
            row = connection.execute(
                text(
                    """
                    INSERT INTO finding_reviews (run_id, study_uid, finding_id, action,
                        measurement_id, measurement, concept, point_mm, reviewer, note, at)
                    VALUES (:run_id, :study_uid, :finding_id, :action, :measurement_id,
                        CAST(:measurement AS jsonb), CAST(:concept AS jsonb),
                        CAST(:point_mm AS jsonb), :reviewer, :note, now())
                    ON CONFLICT (run_id, finding_id) DO UPDATE SET
                        action = EXCLUDED.action,
                        measurement_id = EXCLUDED.measurement_id,
                        measurement = EXCLUDED.measurement,
                        concept = COALESCE(EXCLUDED.concept, finding_reviews.concept),
                        point_mm = COALESCE(EXCLUDED.point_mm, finding_reviews.point_mm),
                        reviewer = EXCLUDED.reviewer,
                        note = EXCLUDED.note,
                        at = now()
                    RETURNING *
                    """
                ),
                {
                    "run_id": run_id,
                    "study_uid": study_uid,
                    "finding_id": finding_id,
                    "action": action,
                    "measurement_id": measurement_id,
                    "measurement": json.dumps(measurement) if measurement is not None else None,
                    "concept": json.dumps(concept) if concept is not None else None,
                    "point_mm": json.dumps(list(point_mm)) if point_mm is not None else None,
                    "reviewer": reviewer.strip(),
                    "note": note,
                },
            ).mappings().first()
            if not row:
                return {}
            out = dict(row)
            if hasattr(out.get("at"), "isoformat"):
                out["at"] = out["at"].isoformat()
            return out

    def list_reviews(
        self,
        *,
        study_uid: str | None = None,
        run_id: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        clauses = []
        params: dict[str, Any] = {"limit": limit}
        if study_uid:
            clauses.append("study_uid = :study_uid")
            params["study_uid"] = study_uid
        if run_id:
            clauses.append("run_id = :run_id")
            params["run_id"] = run_id
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self.conn() as connection:
            rows = connection.execute(
                text(f"SELECT * FROM finding_reviews {where} ORDER BY at DESC LIMIT :limit"),
                params,
            ).mappings()
            items: list[dict] = []
            for row in rows:
                d = dict(row)
                if hasattr(d.get("at"), "isoformat"):
                    d["at"] = d["at"].isoformat()
                items.append(d)
            return items

    def save_study_report(
        self,
        *,
        study_uid: str,
        run_id: str | None,
        exam_type: str,
        language: str,
        sections: list[dict],
        impression: list[str],
        links: dict | None = None,
        reviewer: str | None = None,
        expected_version: int | None = None,
        sign: bool = False,
        signed_bundle_id: str | None = None,
        signed_digest: str | None = None,
    ) -> dict:
        """Save a report as a draft, or sign it.

        ``expected_version`` is the version the editor loaded; if the stored
        report has moved on, :class:`ReportConflict` is raised instead of one
        reviewer silently overwriting another. Every save bumps the version.
        Signing needs a named reviewer and the exact result (bundle id and
        evidence digest) the reviewer read; a draft save clears any earlier
        signature, because the signed text is no longer the stored text.
        """
        if sign:
            problem = signing_name_problem(reviewer)
            if problem:
                raise ValueError(problem)
            if not signed_bundle_id or not signed_digest:
                raise ValueError("signing a report needs the exact result version that was read")
        with self.conn() as connection:
            current = connection.execute(
                text("SELECT version FROM study_reports WHERE study_uid = :uid FOR UPDATE"),
                {"uid": study_uid},
            ).first()
            if expected_version is not None:
                have = int(current[0]) if current is not None else 0
                if have != int(expected_version):
                    raise ReportConflict(have)
            row = connection.execute(
                text(
                    """
                    INSERT INTO study_reports
                        (study_uid, run_id, exam_type, language, sections, impression, links,
                         reviewer, updated_at, status, version, signed_by, signed_at,
                         signed_bundle_id, signed_digest)
                    VALUES
                        (:study_uid, :run_id, :exam_type, :language,
                         CAST(:sections AS jsonb), CAST(:impression AS jsonb),
                         CAST(:links AS jsonb), :reviewer, now(), :status, 1,
                         :signed_by, CASE WHEN :sign THEN now() END,
                         :signed_bundle_id, :signed_digest)
                    ON CONFLICT (study_uid) DO UPDATE SET
                        run_id = EXCLUDED.run_id,
                        exam_type = EXCLUDED.exam_type,
                        language = EXCLUDED.language,
                        sections = EXCLUDED.sections,
                        impression = EXCLUDED.impression,
                        links = EXCLUDED.links,
                        reviewer = EXCLUDED.reviewer,
                        status = EXCLUDED.status,
                        version = study_reports.version + 1,
                        signed_by = EXCLUDED.signed_by,
                        signed_at = EXCLUDED.signed_at,
                        signed_bundle_id = EXCLUDED.signed_bundle_id,
                        signed_digest = EXCLUDED.signed_digest,
                        updated_at = now()
                    RETURNING *
                    """
                ),
                {
                    "study_uid": study_uid,
                    "run_id": run_id,
                    "exam_type": exam_type,
                    "language": language,
                    "sections": json.dumps(sections),
                    "impression": json.dumps(impression),
                    "links": json.dumps(links or {}),
                    "reviewer": (reviewer or "").strip() or None,
                    "status": "signed" if sign else "draft",
                    "sign": sign,
                    "signed_by": (reviewer or "").strip() if sign else None,
                    "signed_bundle_id": signed_bundle_id if sign else None,
                    "signed_digest": signed_digest if sign else None,
                },
            ).mappings().first()
            if not row:
                return {}
            out = dict(row)
            for key in ("updated_at", "signed_at"):
                if hasattr(out.get(key), "isoformat"):
                    out[key] = out[key].isoformat()
            return out

    def get_study_report(self, study_uid: str) -> dict | None:
        with self.conn() as connection:
            row = connection.execute(
                text("SELECT * FROM study_reports WHERE study_uid = :uid"),
                {"uid": study_uid},
            ).mappings().first()
            if not row:
                return None
            out = dict(row)
            for key in ("updated_at", "signed_at"):
                if hasattr(out.get(key), "isoformat"):
                    out[key] = out[key].isoformat()
            return out


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------


class JobQueue:
    """Durable, idempotent job queue on Postgres.

    Claims use ``FOR UPDATE SKIP LOCKED`` so several workers can share the table
    without a broker. Locks older than ``visibility_timeout`` are reclaimed: a
    worker that dies mid-job must not strand a study forever.
    """

    def __init__(self, store: Store, worker_id: str | None = None) -> None:
        self.store = store
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"

    def enqueue(
        self,
        *,
        kind: str,
        study_uid: str,
        payload: dict | None = None,
        idempotency_key: str | None = None,
        max_attempts: int = 3,
        delay_s: float = 0.0,
    ) -> str | None:
        """Return the job id, or ``None`` if an equivalent job is already active."""
        job_id = str(uuid.uuid4())
        key = idempotency_key or f"{kind}:{study_uid}"
        available = datetime.now(UTC) + timedelta(seconds=delay_s)
        with self.store.conn() as connection:
            # One statement, so two concurrent enqueues of the same key cannot
            # both pass a "does it exist" check and have the loser raise on the
            # partial unique index: the loser gets "already queued" (None).
            inserted = connection.execute(
                text(
                    """INSERT INTO jobs (id, kind, study_uid, payload, idempotency_key,
                                         max_attempts, available_at)
                       VALUES (:id, :kind, :study_uid, CAST(:payload AS jsonb), :key,
                               :max_attempts, :available_at)
                       ON CONFLICT (idempotency_key) WHERE status IN ('pending', 'running')
                       DO NOTHING
                       RETURNING id"""
                ),
                {
                    "id": job_id,
                    "kind": kind,
                    "study_uid": study_uid,
                    "payload": json.dumps(payload or {}),
                    "key": key,
                    "max_attempts": max_attempts,
                    "available_at": available,
                },
            ).first()
        if inserted is None:
            return None
        return job_id

    def claim(self, visibility_timeout_s: float = 900.0) -> dict | None:
        """Claim one job, atomically.

        Stale locks are requeued *first*: a worker that died mid-job must not
        strand a study, and reclaiming after a failed claim would never happen.
        """
        with self.store.conn() as connection:
            # A lease that ran out on the job's last attempt fails the job: a
            # study that kills or hangs its worker every time must not be
            # reclaimed and re-run for ever.
            connection.execute(
                text(
                    """UPDATE jobs
                       SET status = CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'pending' END,
                           last_error = CASE WHEN attempts >= max_attempts
                               THEN 'lease expired on the last attempt: the worker died or hung'
                               ELSE last_error END,
                           locked_by = NULL, available_at = now(), updated_at = now()
                       WHERE status = 'running'
                         AND locked_at < now() - make_interval(secs => :timeout)"""
                ),
                {"timeout": visibility_timeout_s},
            )
            row = connection.execute(
                text(
                    """UPDATE jobs
                       SET status = 'running', locked_at = now(), locked_by = :worker,
                           attempts = attempts + 1, updated_at = now()
                       WHERE id = (
                         SELECT id FROM jobs
                         WHERE status = 'pending' AND available_at <= now()
                         ORDER BY available_at
                         FOR UPDATE SKIP LOCKED
                         LIMIT 1
                       )
                       RETURNING *"""
                ),
                {"worker": self.worker_id},
            ).mappings().first()
            if row is None:
                return None
            job = dict(row)
            # psycopg returns UUID objects; the rest of the system treats ids as
            # strings, so normalise at the boundary rather than everywhere.
            job["id"] = str(job["id"])
            return job

    # A job's terminal verbs are compare-and-set on the lease: the row must still
    # be ``running`` and still be held by this worker. A worker whose lock was
    # reclaimed after the visibility timeout (it stalled, the job was requeued
    # and maybe finished elsewhere) gets ``False`` back instead of overwriting
    # the newer state. ``partial`` is a terminal outcome for an analysis that
    # was persisted but did not fully succeed (a tool, the export or the STOW
    # failed); ``last_error`` says what.
    TERMINAL_OUTCOMES = ("done", "partial", "failed")

    def complete(self, job_id: str, *, outcome: str = "done", note: str | None = None) -> bool:
        """Close a job this worker holds. Returns ``False`` if the lease was lost."""
        if outcome not in self.TERMINAL_OUTCOMES:
            raise ValueError(f"invalid job outcome {outcome!r}")
        with self.store.conn() as connection:
            row = connection.execute(
                text(
                    """UPDATE jobs SET status = :outcome, last_error = :note,
                                      locked_by = NULL, updated_at = now()
                       WHERE id = :id AND status = 'running' AND locked_by = :worker
                       RETURNING id"""
                ),
                {
                    "id": job_id,
                    "outcome": outcome,
                    "note": note[:4000] if note else None,
                    "worker": self.worker_id,
                },
            ).first()
        return row is not None

    def renew(self, job_id: str) -> bool:
        """Extend this worker's lease on a running job. ``False``: the lease is gone."""
        with self.store.conn() as connection:
            row = connection.execute(
                text(
                    """UPDATE jobs SET locked_at = now(), updated_at = now()
                       WHERE id = :id AND status = 'running' AND locked_by = :worker
                       RETURNING id"""
                ),
                {"id": job_id, "worker": self.worker_id},
            ).first()
        return row is not None

    def fail(self, job_id: str, error: str, *, retry_delay_s: float = 30.0) -> str:
        """Mark failed; retry with backoff if attempts remain. Returns final status.

        ``lease_lost`` means another worker (or a reclaim) owns the job now and
        nothing was written.
        """
        with self.store.conn() as connection:
            row = connection.execute(
                text(
                    """SELECT attempts, max_attempts FROM jobs
                       WHERE id = :id AND status = 'running' AND locked_by = :worker
                       FOR UPDATE"""
                ),
                {"id": job_id, "worker": self.worker_id},
            ).first()
            if row is None:
                exists = connection.execute(
                    text("SELECT 1 FROM jobs WHERE id = :id"), {"id": job_id}
                ).first()
                return "lease_lost" if exists else "missing"
            attempts, max_attempts = row
            if attempts >= max_attempts:
                connection.execute(
                    text(
                        """UPDATE jobs SET status = 'failed', last_error = :error,
                                          locked_by = NULL, updated_at = now()
                           WHERE id = :id"""
                    ),
                    {"id": job_id, "error": error[:4000]},
                )
                return "failed"
            connection.execute(
                text(
                    """UPDATE jobs SET status = 'pending', last_error = :error,
                                      available_at = now() + make_interval(secs => :delay),
                                      locked_by = NULL, updated_at = now()
                       WHERE id = :id"""
                ),
                {"id": job_id, "error": error[:4000], "delay": retry_delay_s * attempts},
            )
            return "retrying"

    def cancel(self, job_id: str) -> bool:
        """Cancel a job that has not finished. A done or failed job is left alone."""
        with self.store.conn() as connection:
            row = connection.execute(
                text(
                    """UPDATE jobs SET status = 'cancelled', locked_by = NULL, updated_at = now()
                       WHERE id = :id AND status IN ('pending', 'running')
                       RETURNING id"""
                ),
                {"id": job_id},
            ).first()
        return row is not None

    # -- worklist bulk verbs ----------------------------------------------
    def jobs_for_studies(
        self, study_uids: list[str], *, kind: str = "analyse"
    ) -> dict[str, list[dict]]:
        """Every job of this kind for these studies, newest first, grouped by study.

        One query for a whole batch: a 500-row page must not issue 500 round
        trips just to draw a progress bar.
        """
        if not study_uids:
            return {}
        with self.store.conn() as connection:
            rows = connection.execute(
                text(
                    """SELECT id, study_uid, status, attempts, max_attempts,
                              last_error, created_at, updated_at
                       FROM jobs
                       WHERE kind = :kind AND study_uid = ANY(:uids)
                       ORDER BY study_uid, created_at DESC"""
                ),
                {"kind": kind, "uids": list(study_uids)},
            ).mappings()
            grouped: dict[str, list[dict]] = {}
            for row in rows:
                job = dict(row)
                job["id"] = str(job["id"])
                grouped.setdefault(job["study_uid"], []).append(job)
            return grouped

    def supersede_pending(
        self,
        *,
        kind: str,
        study_uid: str,
        payload: dict | None = None,
        idempotency_key: str | None = None,
        max_attempts: int = 3,
    ) -> dict:
        """Replace a *pending* job with a fresh one; leave a running job alone.

        ``enqueue`` promises "never two active jobs for one key", which is right
        for ordinary analysis and wrong for a deliberate re-run. This is the
        explicit second verb: the pending job is marked ``superseded`` so it
        stops tripping the active-job index, and a new job takes its place. A
        running job is returned untouched - cancelling it mid-flight throws away
        the analysis and still leaves the study unread.
        """
        key = idempotency_key or f"{kind}:{study_uid}"
        job_id = str(uuid.uuid4())
        with self.store.conn() as connection:
            current = (
                connection.execute(
                    text(
                        """SELECT id, status FROM jobs
                           WHERE idempotency_key = :key AND status IN ('pending', 'running')
                           FOR UPDATE"""
                    ),
                    {"key": key},
                )
                .mappings()
                .first()
            )
            if current is not None and current["status"] == "running":
                return {"outcome": "running", "job_id": str(current["id"]), "superseded": None}
            superseded = None
            if current is not None:
                connection.execute(
                    text(
                        """UPDATE jobs SET status = 'superseded', locked_by = NULL,
                                          updated_at = now()
                           WHERE id = :id"""
                    ),
                    {"id": current["id"]},
                )
                superseded = str(current["id"])
            inserted = connection.execute(
                text(
                    """INSERT INTO jobs (id, kind, study_uid, payload, idempotency_key, max_attempts)
                       VALUES (:id, :kind, :study_uid, CAST(:payload AS jsonb), :key, :max_attempts)
                       ON CONFLICT (idempotency_key) WHERE status IN ('pending', 'running')
                       DO NOTHING
                       RETURNING id"""
                ),
                {
                    "id": job_id,
                    "kind": kind,
                    "study_uid": study_uid,
                    "payload": json.dumps(payload or {}),
                    "key": key,
                    "max_attempts": max_attempts,
                },
            ).first()
        if inserted is None:
            # Another request queued this key between our select and our insert.
            return {"outcome": "already_queued", "job_id": None, "superseded": superseded}
        return {"outcome": "queued", "job_id": str(inserted[0]), "superseded": superseded}

    def retry_failed(self, *, study_uid: str, kind: str = "analyse") -> dict:
        """Put this study's failed job back on the queue with its attempts reset.

        The row is reused rather than duplicated: the queue keeps the record of
        what failed and why, and the study keeps one job at a time.
        """
        with self.store.conn() as connection:
            failed = (
                connection.execute(
                    text(
                        """SELECT id, idempotency_key FROM jobs
                           WHERE kind = :kind AND study_uid = :uid AND status = 'failed'
                           ORDER BY updated_at DESC LIMIT 1
                           FOR UPDATE"""
                    ),
                    {"kind": kind, "uid": study_uid},
                )
                .mappings()
                .first()
            )
            if failed is None:
                return {"outcome": "nothing_to_retry", "job_id": None}
            active = connection.execute(
                text(
                    """SELECT id FROM jobs WHERE idempotency_key = :key
                       AND status IN ('pending', 'running') LIMIT 1"""
                ),
                {"key": failed["idempotency_key"]},
            ).first()
            if active is not None:
                return {"outcome": "already_queued", "job_id": str(active[0])}
            try:
                connection.execute(
                    text(
                        """UPDATE jobs SET status = 'pending', attempts = 0, available_at = now(),
                                          locked_at = NULL, locked_by = NULL, updated_at = now()
                           WHERE id = :id"""
                    ),
                    {"id": failed["id"]},
                )
            except IntegrityError:
                # Lost a race with another retry for the same key.
                return {"outcome": "already_queued", "job_id": None}
        return {"outcome": "requeued", "job_id": str(failed["id"])}

    def cancel_pending_for_study(self, *, study_uid: str, kind: str = "analyse") -> dict:
        """Cancel this study's pending jobs; a running one is reported, not killed.

        Killing a claimed job would leave a worker writing results for a study
        the user believes stopped, so ``cancel`` means "do not start" and says
        how many were already in flight.
        """
        with self.store.conn() as connection:
            cancelled = connection.execute(
                text(
                    """UPDATE jobs SET status = 'cancelled', updated_at = now()
                       WHERE kind = :kind AND study_uid = :uid AND status = 'pending'
                       RETURNING id"""
                ),
                {"kind": kind, "uid": study_uid},
            ).all()
            running = connection.execute(
                text(
                    """SELECT id FROM jobs WHERE kind = :kind AND study_uid = :uid
                       AND status = 'running'"""
                ),
                {"kind": kind, "uid": study_uid},
            ).all()
        if cancelled:
            return {
                "outcome": "cancelled",
                "cancelled": len(cancelled),
                "running": len(running),
                "job_id": str(cancelled[0][0]),
            }
        if running:
            return {
                "outcome": "running",
                "cancelled": 0,
                "running": len(running),
                "job_id": str(running[0][0]),
            }
        return {"outcome": "nothing_to_cancel", "cancelled": 0, "running": 0, "job_id": None}

    def stats(self) -> dict[str, int]:
        with self.store.conn() as connection:
            rows = connection.execute(
                text("SELECT status, count(*) AS n FROM jobs GROUP BY status")
            ).all()
            return {str(status): int(count) for status, count in rows}
