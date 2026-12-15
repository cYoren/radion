"""The run ledger: every call inside a run, stored so a score can be replayed.

Two backends, one schema (``docs/BENCH-SPEC.md`` section 3):

* **JSONL** under the run directory — the CLI, the tests, and any deployment
  without a database;
* **Postgres**, next to the existing tables, when a database URL is configured.

A score names the ledger entry it came from, and ``replay`` re-executes the
recorded calls and compares the result digests. That is what makes a published
number auditable rather than asserted.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Protocol

from radion.config import Settings, get_settings

from .models import BenchCall, BenchRun, digest_of, utcnow


class LedgerError(RuntimeError):
    pass


class Ledger(Protocol):
    """What the scorer and the MCP tools need from a ledger."""

    def create_run(self, run: BenchRun) -> BenchRun: ...
    def save_run(self, run: BenchRun) -> None: ...
    def get_run(self, run_id: str) -> BenchRun | None: ...
    def open_run(self, session_key: str) -> BenchRun | None: ...
    def bind_session(self, session_key: str, run_id: str) -> None: ...
    def release_session(self, session_key: str) -> None: ...
    def append_call(self, call: BenchCall) -> None: ...
    def calls(self, run_id: str) -> list[BenchCall]: ...
    def calls_since(self, run_id: str, cursor: int = 0) -> list[BenchCall]: ...
    def request_cancel(self, run_id: str) -> bool: ...
    def cancel_requested(self, run_id: str) -> bool: ...
    def recover_open_runs(self) -> int: ...
    def claim_interrupted_checkpoint(self, run_id: str, seq: int) -> BenchRun | None: ...
    def checkpoint_claimed(self, run_id: str, seq: int) -> bool: ...
    def runs(self, *, pack_id: str | None = None) -> list[BenchRun]: ...
    def runs_for_study(self, study_uid: str, *, limit: int = 30) -> list[BenchRun]: ...
    def recent_runs(self, *, limit: int = 50) -> list[BenchRun]: ...
    def workspace_runs(self, *, history_limit: int = 50) -> list[BenchRun]: ...
    def search_workspace_runs(self, query: str, study_uids: list[str], *, limit: int = 20) -> list[BenchRun]: ...
    def first_answered(self, task_id: str, agent_label: str) -> BenchRun | None: ...
    def repeats(self, task_id: str, agent_label: str) -> int: ...


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex[:16]}"


class JsonlLedger:
    """The file ledger. One directory per run, append-only calls."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, str] = {}
        self._control_lock = threading.Lock()

    def _control_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "control.json"

    # -- paths ------------------------------------------------------------
    def run_dir(self, run_id: str) -> Path:
        # run ids are generated here, but never trust a string into a path.
        if not run_id.replace("_", "").isalnum():
            raise LedgerError(f"bad run id {run_id!r}")
        return self.root / run_id

    def _run_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "run.json"

    def _calls_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "calls.jsonl"

    # -- runs -------------------------------------------------------------
    def create_run(self, run: BenchRun) -> BenchRun:
        directory = self.run_dir(run.run_id)
        directory.mkdir(parents=True, exist_ok=True)
        self.save_run(run)
        return run

    def save_run(self, run: BenchRun) -> None:
        path = self._run_file(run.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Readers must never see a partially written run during catch-up.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as handle:
            temp = Path(handle.name)
            json.dump(run.model_dump(mode="json"), handle, indent=2, sort_keys=True)
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def get_run(self, run_id: str) -> BenchRun | None:
        path = self._run_file(run_id)
        if not path.is_file():
            return None
        return BenchRun.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def runs(self, *, pack_id: str | None = None) -> list[BenchRun]:
        found: list[BenchRun] = []
        for path in sorted(self.root.glob("run_*/run.json")):
            run = BenchRun.model_validate(json.loads(path.read_text(encoding="utf-8")))
            if pack_id and run.pack_id != pack_id:
                continue
            found.append(run)
        found.sort(key=lambda r: r.started_at)
        return found

    def runs_for_study(self, study_uid: str, *, limit: int = 30) -> list[BenchRun]:
        found = [run for run in self.runs() if run.study_uid == study_uid]
        found.sort(key=lambda r: r.started_at, reverse=True)
        return found[:limit]

    def recent_runs(self, *, limit: int = 50) -> list[BenchRun]:
        found = self.runs()
        found.sort(key=lambda r: r.started_at, reverse=True)
        return found[:limit]

    def workspace_runs(self, *, history_limit: int = 50) -> list[BenchRun]:
        from radion.agent.runner import pending_checkpoint

        runs = [run for run in self.runs() if run.study_uid and not run.pack_id]
        runs.sort(key=lambda run: (run.started_at, run.run_id), reverse=True)
        recent = [run for run in runs if run.status != "open"][:history_limit]
        recent_ids = {run.run_id for run in recent}
        return [
            run for run in runs
            if run.run_id in recent_ids or run.status == "open" or pending_checkpoint(self, run)
        ]

    def search_workspace_runs(self, query: str, study_uids: list[str], *, limit: int = 20) -> list[BenchRun]:
        needle = query.lower()
        matching = set(study_uids)
        results = [
            run for run in self.runs()
            if run.study_uid and not run.pack_id and (
                run.study_uid in matching or any(
                    needle in field.lower() for field in (run.run_id, run.study_uid, run.agent_label, run.request or "")
                )
            )
        ]
        results.sort(key=lambda run: (run.started_at, run.run_id), reverse=True)
        return results[:limit]

    def first_answered(self, task_id: str, agent_label: str) -> BenchRun | None:
        for run in self.runs():
            if run.task_id == task_id and run.agent_label == agent_label and run.status == "answered":
                return run
        return None

    def repeats(self, task_id: str, agent_label: str) -> int:
        answered = [
            run
            for run in self.runs()
            if run.task_id == task_id
            and run.agent_label == agent_label
            and run.status == "answered"
        ]
        return max(0, len(answered) - 1)

    # -- sessions ---------------------------------------------------------
    def bind_session(self, session_key: str, run_id: str) -> None:
        self._sessions[session_key] = run_id

    def open_run(self, session_key: str) -> BenchRun | None:
        run_id = self._sessions.get(session_key)
        if not run_id:
            return None
        run = self.get_run(run_id)
        if run is None or run.status != "open":
            self._sessions.pop(session_key, None)
            return None
        return run

    def release_session(self, session_key: str) -> None:
        self._sessions.pop(session_key, None)

    # -- calls ------------------------------------------------------------
    def append_call(self, call: BenchCall) -> None:
        path = self._calls_file(call.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if any(existing.seq == call.seq for existing in self.calls(call.run_id)):
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(call.to_json() + "\n")

    def calls(self, run_id: str) -> list[BenchCall]:
        path = self._calls_file(run_id)
        if not path.is_file():
            return []
        return [
            BenchCall.model_validate(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def calls_since(self, run_id: str, cursor: int = 0) -> list[BenchCall]:
        return [call for call in self.calls(run_id) if call.seq > cursor]

    def request_cancel(self, run_id: str) -> bool:
        run = self.get_run(run_id)
        if run is None or run.status != "open":
            return False
        self._control_file(run_id).write_text('{"cancel": true}\n', encoding="utf-8")
        return True

    def cancel_requested(self, run_id: str) -> bool:
        path = self._control_file(run_id)
        return path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("cancel") is True

    def recover_open_runs(self) -> int:
        recovered = 0
        for run in self.runs():
            if run.status == "open":
                self.save_run(run.with_status("interrupted", "service restarted before the session closed"))
                recovered += 1
        return recovered

    def claim_interrupted_checkpoint(self, run_id: str, seq: int) -> BenchRun | None:
        with self._control_lock:
            run = self.get_run(run_id)
            if run is None or run.status != "interrupted" or self.cancel_requested(run_id):
                return None
            calls = self.calls(run_id)
            if not calls or calls[-1].seq != seq or calls[-1].error_code != "permission_pending":
                return None
            try:
                (self.run_dir(run_id) / f"approval-{seq}.claimed").touch(exist_ok=False)
            except FileExistsError:
                return None
            opened = run.model_copy(update={"status": "open", "closed_at": None, "note": None})
            self.save_run(opened)
            return opened

    def checkpoint_claimed(self, run_id: str, seq: int) -> bool:
        return (self.run_dir(run_id) / f"approval-{seq}.claimed").exists()


RUN_DDL = [
    """CREATE TABLE IF NOT EXISTS bench_runs (
        run_id VARCHAR(64) PRIMARY KEY,
        task_id VARCHAR(160) NOT NULL DEFAULT '',
        pack_id VARCHAR(64) NOT NULL DEFAULT '',
        pack_digest VARCHAR(64) NOT NULL DEFAULT '',
        study_uid VARCHAR(128),
        request TEXT,
        protocol VARCHAR(120),
        agent_label VARCHAR(120) NOT NULL,
        client VARCHAR(120),
        client_version VARCHAR(64),
        mode VARCHAR(16) NOT NULL,
        status VARCHAR(24) NOT NULL,
        started_at TIMESTAMPTZ NOT NULL,
        closed_at TIMESTAMPTZ,
        answer JSONB,
        score JSONB,
        cost JSONB,
        findings JSONB,
        report JSONB,
        fallback TEXT,
        repeat INTEGER NOT NULL DEFAULT 0,
        note TEXT
    )""",
    "ALTER TABLE bench_runs ADD COLUMN IF NOT EXISTS study_uid VARCHAR(128)",
    "ALTER TABLE bench_runs ADD COLUMN IF NOT EXISTS request TEXT",
    "ALTER TABLE bench_runs ADD COLUMN IF NOT EXISTS protocol VARCHAR(120)",
    "ALTER TABLE bench_runs ADD COLUMN IF NOT EXISTS findings JSONB",
    "ALTER TABLE bench_runs ADD COLUMN IF NOT EXISTS report JSONB",
    "ALTER TABLE bench_runs ADD COLUMN IF NOT EXISTS fallback TEXT",
    "CREATE INDEX IF NOT EXISTS ix_bench_runs_task ON bench_runs (task_id, agent_label, status)",
    "CREATE INDEX IF NOT EXISTS ix_bench_runs_pack ON bench_runs (pack_id, started_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_bench_runs_study ON bench_runs (study_uid, started_at DESC)",
    """CREATE TABLE IF NOT EXISTS bench_calls (
        run_id VARCHAR(64) NOT NULL,
        seq INTEGER NOT NULL,
        tool VARCHAR(64) NOT NULL,
        args_digest VARCHAR(64) NOT NULL,
        args JSONB,
        result_digest VARCHAR(64),
        result JSONB,
        artifacts JSONB,
        images INTEGER NOT NULL DEFAULT 0,
        ms DOUBLE PRECISION NOT NULL DEFAULT 0,
        error_code VARCHAR(64),
        at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (run_id, seq)
    )""",
    "CREATE INDEX IF NOT EXISTS ix_bench_calls_run ON bench_calls (run_id, seq)",
    """CREATE TABLE IF NOT EXISTS bench_run_controls (
        run_id VARCHAR(64) PRIMARY KEY,
        cancel_requested BOOLEAN NOT NULL DEFAULT false,
        updated_at TIMESTAMPTZ DEFAULT now()
    )""",
    "ALTER TABLE bench_run_controls ADD COLUMN IF NOT EXISTS checkpoint_seq INTEGER NOT NULL DEFAULT 0",
]


class PostgresLedger:
    """The same schema in Postgres. Used by the server when a DB is configured."""

    def __init__(self, store) -> None:  # noqa: ANN001 - Store, imported lazily
        self.store = store
        self._sessions: dict[str, str] = {}
        with self.store.conn() as connection:
            from sqlalchemy import text

            for statement in RUN_DDL:
                connection.execute(text(statement))

    def create_run(self, run: BenchRun) -> BenchRun:
        self.save_run(run)
        return run

    def save_run(self, run: BenchRun) -> None:
        from sqlalchemy import text

        with self.store.conn() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO bench_runs (run_id, task_id, pack_id, pack_digest, study_uid,
                        request, protocol, agent_label, client, client_version, mode, status,
                        started_at, closed_at, answer, score, cost, findings, report, fallback,
                        "repeat", note)
                    VALUES (:run_id, :task_id, :pack_id, :pack_digest, :study_uid, :request,
                        :protocol, :agent_label, :client, :client_version, :mode, :status,
                        :started_at,
                        :closed_at, CAST(:answer AS jsonb), CAST(:score AS jsonb),
                        CAST(:cost AS jsonb), CAST(:findings AS jsonb), CAST(:report AS jsonb),
                        :fallback, :repeat, :note)
                    ON CONFLICT (run_id) DO UPDATE SET
                        study_uid = COALESCE(EXCLUDED.study_uid, bench_runs.study_uid),
                        request = COALESCE(EXCLUDED.request, bench_runs.request),
                        protocol = COALESCE(EXCLUDED.protocol, bench_runs.protocol),
                        status = EXCLUDED.status, closed_at = EXCLUDED.closed_at,
                        answer = EXCLUDED.answer, score = EXCLUDED.score,
                        cost = EXCLUDED.cost, findings = EXCLUDED.findings,
                        report = EXCLUDED.report, fallback = EXCLUDED.fallback,
                        mode = EXCLUDED.mode,
                        client = EXCLUDED.client, client_version = EXCLUDED.client_version,
                        note = EXCLUDED.note
                    """
                ),
                {
                    "run_id": run.run_id,
                    "task_id": run.task_id,
                    "pack_id": run.pack_id,
                    "pack_digest": run.pack_digest,
                    "study_uid": run.study_uid,
                    "request": run.request,
                    "protocol": run.protocol,
                    "agent_label": run.agent_label,
                    "client": run.client,
                    "client_version": run.client_version,
                    "mode": run.mode,
                    "status": run.status,
                    "started_at": run.started_at,
                    "closed_at": run.closed_at,
                    "answer": json.dumps(run.answer) if run.answer is not None else None,
                    "score": json.dumps(run.score) if run.score is not None else None,
                    "cost": json.dumps(run.cost or {}),
                    "findings": json.dumps(list(run.findings)),
                    "report": json.dumps(run.report) if run.report is not None else None,
                    "fallback": run.fallback,
                    "repeat": run.repeat,
                    "note": run.note,
                },
            )

    def _row_to_run(self, row) -> BenchRun:  # noqa: ANN001
        payload = dict(row)
        payload["findings"] = tuple(payload.get("findings") or ())
        payload["cost"] = dict(payload.get("cost") or {})
        return BenchRun.model_validate(payload)

    def get_run(self, run_id: str) -> BenchRun | None:
        from sqlalchemy import text

        with self.store.conn() as connection:
            row = connection.execute(
                text("SELECT * FROM bench_runs WHERE run_id = :id"), {"id": run_id}
            ).mappings().first()
            return self._row_to_run(row) if row else None

    def runs(self, *, pack_id: str | None = None) -> list[BenchRun]:
        from sqlalchemy import text

        with self.store.conn() as connection:
            if pack_id:
                rows = connection.execute(
                    text(
                        "SELECT * FROM bench_runs WHERE pack_id = :pack ORDER BY started_at"
                    ),
                    {"pack": pack_id},
                ).mappings()
            else:
                rows = connection.execute(
                    text("SELECT * FROM bench_runs ORDER BY started_at")
                ).mappings()
            return [self._row_to_run(row) for row in rows]

    def runs_for_study(self, study_uid: str, *, limit: int = 30) -> list[BenchRun]:
        from sqlalchemy import text

        with self.store.conn() as connection:
            rows = connection.execute(
                text(
                    "SELECT * FROM bench_runs WHERE study_uid = :uid ORDER BY started_at DESC LIMIT :limit"
                ),
                {"uid": study_uid, "limit": limit},
            ).mappings()
            return [self._row_to_run(row) for row in rows]

    def recent_runs(self, *, limit: int = 50) -> list[BenchRun]:
        from sqlalchemy import text

        with self.store.conn() as connection:
            rows = connection.execute(
                text("SELECT * FROM bench_runs ORDER BY started_at DESC LIMIT :limit"),
                {"limit": limit},
            ).mappings()
            return [self._row_to_run(row) for row in rows]

    def workspace_runs(self, *, history_limit: int = 50) -> list[BenchRun]:
        from sqlalchemy import text

        with self.store.conn() as connection:
            rows = connection.execute(
                text("""
                    WITH history AS (
                        SELECT run_id FROM bench_runs
                        WHERE study_uid IS NOT NULL AND pack_id = '' AND status != 'open'
                        ORDER BY started_at DESC, run_id DESC LIMIT :limit
                    )
                    SELECT r.* FROM bench_runs r
                    WHERE r.study_uid IS NOT NULL AND r.pack_id = '' AND (
                        r.status = 'open' OR r.run_id IN (SELECT run_id FROM history) OR (
                            r.status = 'interrupted' AND EXISTS (
                                SELECT 1 FROM (
                                    SELECT seq, error_code, result FROM bench_calls
                                    WHERE run_id = r.run_id ORDER BY seq DESC LIMIT 1
                                ) AS last_call
                                LEFT JOIN bench_run_controls c ON c.run_id = r.run_id
                                WHERE last_call.error_code = 'permission_pending'
                                  AND last_call.result->>'checkpoint_id' = 'approval-' || last_call.seq
                                  AND NOT COALESCE(c.cancel_requested, false)
                                  AND COALESCE(c.checkpoint_seq, 0) < last_call.seq
                            )
                        )
                    ) ORDER BY r.started_at DESC, r.run_id DESC
                """),
                {"limit": history_limit},
            ).mappings()
            return [self._row_to_run(row) for row in rows]

    def search_workspace_runs(self, query: str, study_uids: list[str], *, limit: int = 20) -> list[BenchRun]:
        from sqlalchemy import text

        with self.store.conn() as connection:
            rows = connection.execute(
                text("""
                    SELECT * FROM bench_runs WHERE study_uid IS NOT NULL AND pack_id = '' AND (
                        study_uid = ANY(:uids) OR strpos(lower(study_uid), lower(:query)) > 0
                        OR strpos(lower(run_id), lower(:query)) > 0
                        OR strpos(lower(agent_label), lower(:query)) > 0
                        OR strpos(lower(request), lower(:query)) > 0
                    ) ORDER BY started_at DESC, run_id DESC LIMIT :limit
                """),
                {"query": query, "uids": study_uids, "limit": limit},
            ).mappings()
            return [self._row_to_run(row) for row in rows]

    def first_answered(self, task_id: str, agent_label: str) -> BenchRun | None:
        from sqlalchemy import text

        with self.store.conn() as connection:
            row = connection.execute(
                text(
                    """SELECT * FROM bench_runs
                       WHERE task_id = :task AND agent_label = :agent AND status = 'answered'
                       ORDER BY started_at LIMIT 1"""
                ),
                {"task": task_id, "agent": agent_label},
            ).mappings().first()
            return self._row_to_run(row) if row else None

    def repeats(self, task_id: str, agent_label: str) -> int:
        from sqlalchemy import text

        with self.store.conn() as connection:
            row = connection.execute(
                text(
                    """SELECT count(*) FROM bench_runs
                       WHERE task_id = :task AND agent_label = :agent AND status = 'answered'"""
                ),
                {"task": task_id, "agent": agent_label},
            ).first()
            return max(0, int(row[0]) - 1) if row else 0

    def bind_session(self, session_key: str, run_id: str) -> None:
        self._sessions[session_key] = run_id

    def open_run(self, session_key: str) -> BenchRun | None:
        run_id = self._sessions.get(session_key)
        if not run_id:
            return None
        run = self.get_run(run_id)
        if run is None or run.status != "open":
            self._sessions.pop(session_key, None)
            return None
        return run

    def release_session(self, session_key: str) -> None:
        self._sessions.pop(session_key, None)

    def append_call(self, call: BenchCall) -> None:
        from sqlalchemy import text

        with self.store.conn() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO bench_calls (run_id, seq, tool, args_digest, args,
                        result_digest, result, artifacts, images, ms, error_code, at)
                    VALUES (:run_id, :seq, :tool, :args_digest, CAST(:args AS jsonb),
                        :result_digest, CAST(:result AS jsonb), CAST(:artifacts AS jsonb),
                        :images, :ms, :error_code, :at)
                    ON CONFLICT (run_id, seq) DO NOTHING
                    """
                ),
                {
                    "run_id": call.run_id,
                    "seq": call.seq,
                    "tool": call.tool,
                    "args_digest": call.args_digest,
                    "args": json.dumps(call.args or {}),
                    "result_digest": call.result_digest,
                    "result": json.dumps(call.result) if call.result is not None else None,
                    "artifacts": json.dumps(list(call.artifacts)),
                    "images": call.images,
                    "ms": call.ms,
                    "error_code": call.error_code,
                    "at": call.at,
                },
            )

    def request_cancel(self, run_id: str) -> bool:
        from sqlalchemy import text

        with self.store.conn() as connection:
            result = connection.execute(
                text("SELECT status FROM bench_runs WHERE run_id = :id"), {"id": run_id}
            ).first()
            if result is None or result[0] != "open":
                return False
            connection.execute(
                text(
                    """INSERT INTO bench_run_controls (run_id, cancel_requested)
                       VALUES (:id, true)
                       ON CONFLICT (run_id) DO UPDATE SET cancel_requested = true, updated_at = now()"""
                ),
                {"id": run_id},
            )
            return True

    def cancel_requested(self, run_id: str) -> bool:
        from sqlalchemy import text

        with self.store.conn() as connection:
            row = connection.execute(
                text("SELECT cancel_requested FROM bench_run_controls WHERE run_id = :id"),
                {"id": run_id},
            ).first()
            return bool(row and row[0])

    def recover_open_runs(self) -> int:
        from sqlalchemy import text

        with self.store.conn() as connection:
            result = connection.execute(
                text(
                    """UPDATE bench_runs SET status = 'interrupted', closed_at = now(),
                       note = COALESCE(note, 'service restarted before the session closed')
                       WHERE status = 'open'"""
                )
            )
            return int(result.rowcount or 0)

    def claim_interrupted_checkpoint(self, run_id: str, seq: int) -> BenchRun | None:
        from sqlalchemy import text

        with self.store.conn() as connection:
            row = connection.execute(
                text("""SELECT * FROM bench_runs WHERE run_id = :id AND status = 'interrupted'
                        FOR UPDATE"""),
                {"id": run_id},
            ).mappings().first()
            if not row:
                return None
            last = connection.execute(
                text("SELECT seq, error_code FROM bench_calls WHERE run_id = :id ORDER BY seq DESC LIMIT 1"),
                {"id": run_id},
            ).first()
            if not last or last.seq != seq or last.error_code != "permission_pending":
                return None
            claimed = connection.execute(
                text("""INSERT INTO bench_run_controls (run_id, checkpoint_seq) VALUES (:id, :seq)
                        ON CONFLICT (run_id) DO UPDATE SET checkpoint_seq = EXCLUDED.checkpoint_seq
                        WHERE bench_run_controls.checkpoint_seq < EXCLUDED.checkpoint_seq
                          AND NOT bench_run_controls.cancel_requested
                        RETURNING checkpoint_seq"""),
                {"id": run_id, "seq": seq},
            ).first()
            if not claimed:
                return None
            connection.execute(
                text("UPDATE bench_runs SET status = 'open', closed_at = NULL, note = NULL WHERE run_id = :id"),
                {"id": run_id},
            )
            return self._row_to_run(row).model_copy(update={"status": "open", "closed_at": None, "note": None})

    def checkpoint_claimed(self, run_id: str, seq: int) -> bool:
        from sqlalchemy import text

        with self.store.conn() as connection:
            return bool(connection.execute(
                text("SELECT 1 FROM bench_run_controls WHERE run_id = :id AND checkpoint_seq >= :seq"),
                {"id": run_id, "seq": seq},
            ).first())

    def calls(self, run_id: str) -> list[BenchCall]:
        return self._read_calls(run_id)

    def calls_since(self, run_id: str, cursor: int = 0) -> list[BenchCall]:
        return self._read_calls(run_id, cursor=cursor)

    def _read_calls(self, run_id: str, *, cursor: int | None = None) -> list[BenchCall]:
        from sqlalchemy import text

        predicate = "AND seq > :cursor" if cursor is not None else ""
        with self.store.conn() as connection:
            rows = connection.execute(
                text(f"SELECT * FROM bench_calls WHERE run_id = :id {predicate} ORDER BY seq"),
                {"id": run_id, "cursor": cursor},
            ).mappings()
            return [
                BenchCall(
                    run_id=row["run_id"],
                    seq=int(row["seq"]),
                    tool=row["tool"],
                    args_digest=row["args_digest"],
                    args=dict(row["args"] or {}),
                    result_digest=row["result_digest"] or "",
                    result=dict(row["result"]) if row["result"] else None,
                    artifacts=tuple(row["artifacts"] or ()),
                    images=int(row["images"] or 0),
                    ms=float(row["ms"] or 0.0),
                    error_code=row["error_code"],
                    at=row["at"],
                )
                for row in rows
            ]


def open_ledger(settings: Settings | None = None, *, store=None) -> Ledger:  # noqa: ANN001
    """Postgres when a store is given and healthy, JSONL otherwise."""
    settings = settings or get_settings()
    if store is not None:
        try:
            if store.healthy():
                return PostgresLedger(store)
        except Exception:  # noqa: BLE001 - fall back to files rather than fail a run
            pass
    return JsonlLedger(Path(settings.work_dir) / "bench")


def digest_call(tool: str, args: dict, result: object) -> tuple[str, str]:
    """The digests a ledger entry carries: what went in, what came out."""
    args_digest = digest_of(json.dumps({"tool": tool, "args": args}, sort_keys=True, default=str))
    try:
        payload = json.dumps(result, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(result)
    return args_digest, digest_of(payload)


def iter_days(start: datetime, end: datetime) -> Iterator[datetime]:
    from datetime import timedelta

    cursor = start
    while cursor < end:
        yield cursor
        cursor += timedelta(days=1)


def default_call_at() -> datetime:
    return utcnow()


__all__ = [
    "RUN_DDL",
    "JsonlLedger",
    "Ledger",
    "LedgerError",
    "PostgresLedger",
    "digest_call",
    "new_run_id",
    "open_ledger",
]
