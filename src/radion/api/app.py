"""HTTP API and evidence console.

Two faces, one process:

* ``/api/v1/...`` - JSON for integrations (and for the console's own fetches).
* ``/`` - a server-rendered evidence console. No build step, no npm, no separate
  frontend container: OHIF remains the image viewer, this is the place where you
  can see *why* a finding exists.

The rule from the architecture doc holds here: the console never invents
clinical content. It renders the evidence graph and links back to pixels.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import tempfile
import threading
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from radion.api.origin_guard import OriginGuard
from radion.config import PIPELINE_VERSION, PLATFORM_VERSION, get_settings
from radion.pipeline.orchestrator import PipelineError
from radion.security import secrets_match
from radion.service import ServiceError, analyse_and_persist, enqueue_analysis, open_source
from radion.storage.artifacts import ArtifactStore
from radion.storage.db import JobQueue, Store
from radion.tools.registry import get_registry

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"

ANALYSES = Counter("radion_analyses_total", "Analyses completed", ["status"])
FINDINGS = Counter("radion_findings_total", "Findings by evidence grade", ["grade"])
ANALYSIS_LATENCY = Histogram(
    "radion_analysis_seconds", "Wall time per analysis", buckets=(5, 15, 30, 60, 120, 300, 900)
)


def _demo_data_dir(settings) -> Path | None:
    candidates: list[Path] = []
    if getattr(settings, "demo_data_dir", None):
        candidates.append(Path(settings.demo_data_dir))
    candidates.append(Path(__file__).resolve().parents[3] / "demo-data")
    for candidate in candidates:
        if (candidate / "cxr" / "truth.json").is_file():
            return candidate
    return None


def _demo_cases(settings) -> list[tuple[dict, list[Path]]]:
    root = _demo_data_dir(settings)
    if root is None:
        return []
    try:
        truth = json.loads((root / "cxr" / "truth.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    cases: list[tuple[dict, list[Path]]] = []
    for case in truth.get("cases") or []:
        directory = root / "cxr" / "inbox" / str(case.get("directory") or "")
        files = sorted(p for p in directory.glob("*.dcm") if p.is_file()) if directory.is_dir() else []
        if files:
            cases.append((case, files))
    return cases


def create_app() -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        settings = get_settings()
        store = Store(settings.database_url)
        try:
            store.migrate()
        except Exception as exc:  # noqa: BLE001 - start anyway, report unhealthy
            logger.error("database migration failed: %s", exc)
        state["settings"] = settings
        state["store"] = store
        state["artifacts"] = ArtifactStore(settings.artifacts_dir)
        state["registry"] = get_registry()
        from radion.bench.ledger import open_ledger
        from radion.mcp.session import HarnessSession

        state["ledger"] = open_ledger(settings, store=store)
        recovered = state["ledger"].recover_open_runs()
        if recovered:
            logger.warning("marked %s open harness session(s) interrupted after restart", recovered)
        state["ui_session"] = HarnessSession(
            settings.model_copy(update={"mcp_allow_writes": True, "mcp_allow_restricted": True}),
            store=store,
            artifacts=state["artifacts"],
        )
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="radion",
        version=PLATFORM_VERSION,
        description=(
            "Local-first, evidence-first radiology AI platform. "
            "Preliminary research output - not a clinical diagnostic device."
        ),
    )
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["pretty_json"] = lambda value: json.dumps(value, indent=2, default=str)
    templates.env.globals["platform_version"] = PLATFORM_VERSION
    client_dist = Path(__file__).parent / "static_client"
    if not client_dist.is_dir():
        client_dist = Path(__file__).resolve().parents[3] / "client" / "dist"
    if client_dist.is_dir():
        app.mount("/client", StaticFiles(directory=str(client_dist), html=True), name="client")

    def settings():  # noqa: ANN201
        return state.get("settings") or get_settings()

    def store() -> Store:
        return state["store"]

    def has_api_key(x_api_key: str | None, authorization: str | None) -> bool:
        given = x_api_key
        if not given and authorization and authorization.lower().startswith("bearer "):
            given = authorization[7:].strip()
        return secrets_match(given, settings().api_credentials)

    app.add_middleware(OriginGuard, settings=settings, has_api_key=has_api_key)

    def require_key(
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        """Require the API key. Fails closed: an unset key is a configuration error."""
        if not settings().api_credentials:
            raise HTTPException(
                status_code=503,
                detail="RADION_API_KEY is not configured; the API is disabled",
            )
        if not has_api_key(x_api_key, authorization):
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    def require_console(authorization: str | None = Header(default=None)) -> None:
        """Optional HTTP Basic gate for the HTML console.

        Empty ``RADION_CONSOLE_PASSWORD`` keeps the historic behaviour of an open
        console on a loopback-only workstation. Set it as soon as the console can
        be reached from another machine: the pages render study data and findings.
        """
        expected = settings().console_credentials
        if not expected:
            return
        scheme, _, encoded = (authorization or "").partition(" ")
        given = ""
        if scheme.lower() == "basic" and encoded:
            try:
                given = base64.b64decode(encoded, validate=True).decode("utf-8").partition(":")[2]
            except (ValueError, UnicodeDecodeError):
                given = ""
        if not secrets_match(given, expected):
            raise HTTPException(
                status_code=401,
                detail="console password required",
                headers={"WWW-Authenticate": 'Basic realm="radion"'},
            )

    console = [Depends(require_console)]

    # -- health -----------------------------------------------------------
    @app.get("/healthz")
    def healthz() -> JSONResponse:
        """Liveness only: no paths, no upstream endpoints, no workload counters.

        A process that started an in-process worker is not live when that
        worker has died or stopped coming round its loop: the console would
        keep accepting studies that nothing will ever analyse.
        """
        from radion.worker import in_process_worker_state

        database_ok = state["store"].healthy()
        worker = in_process_worker_state()
        ok = database_ok and worker in (None, "alive")
        body = {"status": "ok" if ok else "degraded"}
        if worker not in (None, "alive"):
            body["worker"] = worker
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/healthz/detail", dependencies=[Depends(require_key)])
    def healthz_detail() -> JSONResponse:
        from radion.worker import in_process_worker_state

        current = settings()
        database_ok = state["store"].healthy()
        dicomweb_ok = None
        if current.dicomweb_url:
            from radion.dicom.client import DicomwebClient

            try:
                client = DicomwebClient(current.dicomweb_url, timeout=3.0)
                dicomweb_ok = client.ping()
                client.close()
            except Exception:  # noqa: BLE001
                dicomweb_ok = False
        tools = state["registry"].health()
        degraded = [
            {"tool": report.tool_id, "status": report.status.value, "detail": report.detail}
            for report in tools
            if report.status.value != "ok"
        ]
        payload = {
            "status": "ok" if database_ok else "degraded",
            "version": PLATFORM_VERSION,
            "pipeline": PIPELINE_VERSION,
            "database": database_ok,
            "dicomweb": dicomweb_ok,
            "artifacts_dir": str(current.artifacts_dir),
            "tools": [{"tool": r.tool_id, "status": r.status.value} for r in tools],
            "tool_problems": degraded,
            "queue": JobQueue(state["store"]).stats(),
            "worker": in_process_worker_state(),
        }
        ok = database_ok and payload["worker"] in (None, "alive")
        if not ok:
            payload["status"] = "degraded"
        return JSONResponse(payload, status_code=200 if ok else 503)

    @app.get("/metrics", dependencies=[Depends(require_key)])
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # -- tools ------------------------------------------------------------
    @app.get("/api/v1/tools", dependencies=[Depends(require_key)])
    def list_tools() -> dict:
        registry = state["registry"]
        health = {report.tool_id: report for report in registry.health()}
        out = []
        for entry in registry.all():
            manifest = entry.manifest
            out.append(
                {
                    "id": manifest.id,
                    "name": manifest.name,
                    "version": manifest.version,
                    "description": manifest.description,
                    "maturity": manifest.maturity.value,
                    "code_license": manifest.code_license,
                    "weights_license": manifest.weights_license,
                    "commercial_use": manifest.commercial_use,
                    "origin": entry.origin,
                    "capabilities": [c.model_dump(mode="json") for c in manifest.capabilities],
                    "resources": manifest.resources.model_dump(mode="json"),
                    "parameters": manifest.parameters,
                    "health": health[manifest.id].model_dump(mode="json")
                    if manifest.id in health
                    else None,
                }
            )
        return {"tools": out, "load_failures": registry.failures()}

    # -- studies ----------------------------------------------------------
    @app.get("/api/v1/studies", dependencies=[Depends(require_key)])
    def list_studies(limit: int = Query(default=50, le=500)) -> dict:
        return {"studies": state["store"].list_studies(limit)}

    @app.get("/ui/studies", dependencies=console)
    def ui_list_studies(limit: int = Query(default=50, le=500)) -> dict:
        return {"studies": state["store"].list_studies(limit)}

    @app.post("/api/v1/studies", dependencies=[Depends(require_key)])
    def ingest_study(payload: dict) -> dict:
        kind = payload.get("source", "dicomweb")
        value = payload.get("path") if kind == "directory" else payload.get("study_uid")
        if not value:
            raise HTTPException(status_code=422, detail="provide 'path' or 'study_uid'")
        try:
            source = open_source(kind, value, settings())
        except ServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        from radion.dicom.ingest import load_study
        from radion.pipeline.orchestrator import build_study_context

        study = load_study(source)
        context = build_study_context(study)
        state["store"].upsert_study(
            {
                "study_uid": context.study_uid,
                "study_date": context.meta.study_date,
                "description": context.meta.study_description,
                "modality": context.classification.modality.value,
                "body_region": context.classification.body_region.value,
                "primary_series_uid": context.classification.primary_series_uid,
                "classification": json.dumps(context.classification.model_dump(mode="json")),
                "series": json.dumps([s.model_dump(mode="json") for s in context.meta.series]),
            }
        )
        state["store"].audit(action="ingest", study_uid=context.study_uid, detail={"source": kind})
        return {
            "study_uid": context.study_uid,
            "classification": context.classification.model_dump(mode="json"),
            "series": [s.model_dump(mode="json") for s in context.meta.series],
            "warnings": study.warnings,
        }

    @app.get("/api/v1/studies/{study_uid}", dependencies=[Depends(require_key)])
    def get_study(study_uid: str) -> dict:
        row = state["store"].get_study(study_uid)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown study")
        return row

    @app.post("/api/v1/studies/{study_uid}/analyse", dependencies=[Depends(require_key)])
    def analyse_study(
        study_uid: str,
        payload: dict | None = None,
        sync: bool = Query(default=False),
    ) -> dict:
        payload = payload or {}
        kind = payload.get("source", "study")
        value = (
            payload.get("path") if kind == "directory" else (payload.get("study_uid") or study_uid)
        )
        clinical_task = payload.get("clinical_task")

        if not sync:
            job_id = enqueue_analysis(
                store=state["store"],
                study_uid=study_uid,
                kind=kind,
                value=value,
                clinical_task=clinical_task,
            )
            if job_id is None:
                return {
                    "queued": False,
                    "detail": "an equivalent analysis is already queued or running",
                }
            return {"queued": True, "job_id": job_id}

        try:
            source = open_source(kind, value, settings())
            if source.study_uid != study_uid:
                raise ServiceError(
                    f"the source holds study {source.study_uid}, not {study_uid}; "
                    "refusing to store its analysis under the wrong identity"
                )
            persisted = analyse_and_persist(
                source,
                settings=settings(),
                store=state["store"],
                artifacts=state["artifacts"],
                clinical_task=clinical_task,
                export=settings().export_dicom,
            )
        except ServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PipelineError as exc:
            # The study is fine; this build cannot analyse it. 422 with the
            # reason, so a client can distinguish "unsupported" from "broken".
            ANALYSES.labels(status="unsupported").inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            ANALYSES.labels(status="failed").inc()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        ANALYSIS_LATENCY.observe(persisted.result.bundle.metrics.total_wall_time_s)
        ANALYSES.labels(status="ok" if persisted.outcome == "done" else persisted.outcome).inc()
        for finding in persisted.result.bundle.findings:
            FINDINGS.labels(grade=finding.grade.value).inc()
        return {
            "bundle_id": persisted.result.bundle.bundle_id,
            "report_url": f"/runs/{persisted.result.bundle.bundle_id}",
            "metrics": persisted.result.bundle.metrics.model_dump(mode="json"),
            "exported_series": persisted.exported_series,
            "outcome": persisted.outcome,
            "problems": persisted.problems,
            "notes": persisted.notes,
        }

    # -- runs -------------------------------------------------------------
    @app.get("/api/v1/runs/{bundle_id}", dependencies=[Depends(require_key)])
    def get_run(bundle_id: str) -> dict:
        row = state["store"].get_run(bundle_id)
        if row is not None:
            return _jsonable(row)
        from radion.api.reading_room import lookup_any_ledger_run

        ledger_run, calls = lookup_any_ledger_run(settings(), state["store"], bundle_id)
        if ledger_run is not None:
            reviews = [_jsonable(r) for r in state["store"].list_reviews(run_id=bundle_id)]
            return {
                "run": ledger_run.model_dump(mode="json"),
                "calls": calls,
                "findings": list(ledger_run.findings),
                "report": ledger_run.report,
                "reviews": reviews,
            }
        raise HTTPException(status_code=404, detail="unknown run")

    @app.get("/api/v1/runs/{bundle_id}/report", dependencies=[Depends(require_key)])
    def get_report(bundle_id: str) -> dict:
        row = state["store"].get_run(bundle_id)
        if row is None or row.get("report") is None:
            raise HTTPException(status_code=404, detail="no report for this run")
        return _jsonable(row["report"])

    @app.get(
        "/api/v1/runs/{bundle_id}/findings/{finding_id}/trace", dependencies=[Depends(require_key)]
    )
    def get_trace(bundle_id: str, finding_id: str) -> dict:
        row = state["store"].get_run(bundle_id)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown run")
        from radion.domain.evidence import EvidenceBundle

        bundle = EvidenceBundle.model_validate(row["evidence"])
        try:
            return {"finding_id": finding_id, "trace": bundle.trace(finding_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown finding") from exc

    # -- worklist ---------------------------------------------------------
    @app.get("/api/v1/worklist", dependencies=[Depends(require_key)])
    def get_worklist(limit: int = Query(default=100, le=500)) -> dict:
        return {"worklist": [_jsonable(row) for row in store().list_worklist(limit)]}

    # -- worklist bulk actions --------------------------------------------
    # The pages need these behind the console credential as well as behind the
    # API key: an inline fetch cannot send X-API-Key, exactly like the study
    # report routes above.
    def _bulk(call):  # noqa: ANN001, ANN202 - turns BulkError into the right status
        from radion.api.worklist_bulk import BulkError

        try:
            return call()
        except BulkError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    def _do_bulk_action(payload: dict) -> dict:
        from radion.api.worklist_bulk import run_bulk_action

        return run_bulk_action(state["store"], payload)

    def _do_bulk_queue(batch_id: str | None, study_uids: list[str] | None) -> dict:
        from radion.api.worklist_bulk import queue_snapshot

        return queue_snapshot(state["store"], batch_id=batch_id, study_uids=study_uids)

    @app.post("/api/v1/worklist/actions", dependencies=[Depends(require_key)])
    def api_worklist_actions(payload: dict) -> dict:
        return _bulk(lambda: _do_bulk_action(payload))

    @app.post("/ui/worklist/actions", dependencies=console)
    def ui_worklist_actions(payload: dict) -> dict:
        return _bulk(lambda: _do_bulk_action(payload))

    @app.get("/api/v1/worklist/queue", dependencies=[Depends(require_key)])
    def api_worklist_queue(
        batch_id: str | None = None, study_uids: list[str] | None = Query(default=None)
    ) -> dict:
        return _bulk(lambda: _do_bulk_queue(batch_id, study_uids))

    @app.get("/ui/worklist/queue", dependencies=console)
    def ui_worklist_queue(
        batch_id: str | None = None, study_uids: list[str] | None = Query(default=None)
    ) -> dict:
        return _bulk(lambda: _do_bulk_queue(batch_id, study_uids))

    # -- agent providers: the model picker's catalogue (package 3.1) --------
    # One file in the data root names providers and their models; keys live in
    # the environment variable each provider names, never in the file and never
    # in this response. Both routes answer the same body: the console twin is
    # what the reading room's picker fetches, the API one is for integrations.
    def _do_providers() -> dict:
        from radion.agent.providers import load_catalog

        current = settings()
        return {
            **load_catalog(current).public(),
            # The picker states which opt-in is missing rather than failing later.
            "external_transmission": current.llm_allow_external_transmission,
        }

    @app.get("/api/v1/providers", dependencies=[Depends(require_key)])
    def api_list_providers() -> dict:
        return _do_providers()

    @app.get("/ui/providers", dependencies=console)
    def ui_list_providers() -> dict:
        return _do_providers()

    @app.post("/ui/providers", dependencies=console)
    def ui_save_provider(payload: dict) -> dict:
        """Create or update one provider from the Settings form (opencode-style).

        The API key is write-only: accepted here, stored in the local 0600
        ``provider-keys.yaml`` next to ``providers.yaml``, and never returned.
        """
        from radion.agent.providers import ProviderError, save_provider_key, upsert_provider

        body = dict(payload or {})
        api_key = body.pop("api_key", None)
        clear_key = bool(body.pop("clear_key", False))
        raw_models = body.get("models")
        if isinstance(raw_models, str):
            body["models"] = [m.strip() for m in raw_models.replace("\n", ",").split(",") if m.strip()]
        provider_id = str(body.get("id") or "").strip()
        try:
            upsert_provider(settings(), body)
            if clear_key:
                save_provider_key(settings(), provider_id, "")
            elif isinstance(api_key, str) and api_key.strip():
                save_provider_key(settings(), provider_id, api_key)
        except ProviderError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _do_providers()

    @app.delete("/ui/providers/{provider_id}", dependencies=console)
    def ui_delete_provider(provider_id: str) -> dict:
        from radion.agent.providers import ProviderError, delete_provider

        try:
            delete_provider(settings(), provider_id)
        except ProviderError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _do_providers()

    @app.post("/ui/preferences", dependencies=console)
    def ui_save_preferences(payload: dict) -> dict:
        """Persist explicit local UI preferences (ADR 0012 remote transmission)."""
        from radion.config import reset_settings_cache, save_preferences

        body = payload or {}
        updates: dict = {}
        if "llm_allow_external_transmission" in body:
            value = body["llm_allow_external_transmission"]
            if not isinstance(value, bool):
                raise HTTPException(status_code=422, detail="llm_allow_external_transmission must be a boolean")
            updates["llm_allow_external_transmission"] = value
        if not updates:
            raise HTTPException(status_code=422, detail="no supported preference in request")
        save_preferences(settings(), updates)
        reset_settings_cache()
        state["settings"] = get_settings()
        return _do_providers()

    # -- reading room & live harness actions ------------------------------
    def _do_upload(files: list[tuple[str, bytes]], *, analyse_async: bool = False) -> dict:
        from radion.dicom.upload import UploadError, ingest_uploaded_files

        try:
            return ingest_uploaded_files(
                files,
                settings=settings(),
                store=state["store"],
                analyse_async=analyse_async,
            )
        except UploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _do_import_nifti(raw: bytes, *, filename: str, modality: str, description: str | None) -> dict:
        from radion.dicom.upload import UploadError, import_nifti_volume

        try:
            return import_nifti_volume(
                raw,
                modality=modality,
                filename=filename,
                description=description,
                settings=settings(),
                store=state["store"],
            )
        except UploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _do_start_study_run(study_uid: str, payload: dict | None, *, sync: bool = False) -> dict:
        from radion.agent.providers import ProviderError, resolve_endpoint
        from radion.agent.runner import create_study_run, execute_study_run

        body = payload or {}
        agent = str(body.get("agent") or "scripted").strip().lower()
        if agent not in ("scripted", "runner"):
            raise HTTPException(status_code=422, detail="agent must be 'scripted' or 'runner'")
        req_text = str(body.get("request") or "Full systematic read")
        model_name = str(body.get("model") or "").strip() or None
        provider_name = str(body.get("provider") or "").strip() or None
        if provider_name and agent == "runner":
            # Reject a typo'd provider or a model it does not offer as a request
            # error, so the caller sees the list instead of a failed run. A
            # scripted run never depends on provider configuration.
            try:
                resolve_endpoint(settings(), provider=provider_name, model=model_name)
            except ProviderError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        protocol_name = str(body.get("protocol") or "").strip() or None
        if protocol_name is not None:
            # The protocol is validated with the rest of the payload: a request
            # naming a method that does not exist is a bad request, not a
            # missing study, and the console shows the reason either way.
            from radion.agent import protocols as protocol_files

            if protocol_files.resolve(protocol_name, settings()) is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"unknown read protocol: {protocol_name}",
                )
        if state["store"].get_study(study_uid) is None:
            raise HTTPException(status_code=404, detail="unknown study")

        run = create_study_run(
            study_uid,
            agent=agent,
            request_text=req_text,
            model=model_name,
            provider=provider_name,
            protocol=protocol_name,
            settings=settings(),
            store=state["store"],
            ledger=state["ledger"],
        )
        if sync:
            finished = execute_study_run(
                run,
                agent=agent,
                model=model_name,
                provider=provider_name,
                settings=settings(),
                store=state["store"],
                ledger=state["ledger"],
                session=state["ui_session"],
                step_pause_s=0.0,
            )
            return finished.model_dump(mode="json")

        thread = threading.Thread(
            target=execute_study_run,
            args=(run,),
            kwargs={
                "agent": agent,
                "model": model_name,
                "provider": provider_name,
                "settings": settings(),
                "store": state["store"],
                "ledger": state["ledger"],
                "session": state["ui_session"],
                "step_pause_s": 0.14,
            },
            daemon=True,
        )
        thread.start()
        return {"run_id": run.run_id, "status": run.status, "agent_label": run.agent_label}

    def _do_palette_tool(
        study_uid: str, tool_name: str, payload: dict | None, *, output_dir: Path | None = None
    ) -> dict:
        from radion.api.reading_room import (
            HarnessError,
            ServiceError,
            StudyRefused,
            ToolRefusal,
            WritesDisabled,
            invoke_palette_tool,
        )

        try:
            return invoke_palette_tool(
                state["ui_session"], study_uid, tool_name, payload or {}, output_dir=output_dir,
            )
        except (ToolRefusal, StudyRefused) as exc:
            raise HTTPException(status_code=422, detail=exc.as_error()) from exc
        except (WritesDisabled, HarnessError, ServiceError) as exc:
            raise HTTPException(
                status_code=422, detail={"code": "refused", "message": str(exc)}
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _do_review_finding(finding_id: str, payload: dict, reviewer_header: str | None) -> dict:
        from radion.bench.site_pack import build_site_pack
        from radion.storage.db import ReviewConflict

        action = str(payload.get("action") or "").strip().lower()
        if action not in ("accept", "correct", "reject"):
            raise HTTPException(
                status_code=422, detail="action must be 'accept', 'correct', or 'reject'"
            )
        run_id = str(payload.get("run_id") or "").strip()
        study_uid = str(payload.get("study_uid") or "").strip()
        if not run_id or not study_uid:
            raise HTTPException(status_code=422, detail="run_id and study_uid are required")
        reviewer = str(payload.get("reviewer") or reviewer_header or "").strip()
        if not reviewer:
            raise HTTPException(status_code=422, detail="named reviewer is required")
        if len(reviewer) > 128:
            raise HTTPException(status_code=422, detail="the reviewer's name is too long (128 characters)")

        measurement_id = payload.get("measurement_id")
        measurement = payload.get("measurement")
        concept = payload.get("concept")
        point_mm = payload.get("point_mm")

        # A review binds to one finding of one run of one study (issue #15): a
        # review naming a run of another study, or a finding the run never
        # made, would let a sign-off count findings that are not in the report.
        matched_finding: dict | None = None
        made_on: dict | None = None
        if run_id != "compiler":
            bench_run = state["ledger"].get_run(run_id)
            if bench_run is None:
                raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")
            if bench_run.study_uid != study_uid:
                raise HTTPException(
                    status_code=422,
                    detail=f"run {run_id!r} belongs to another study; review it there",
                )
            matched_finding = next(
                (
                    f
                    for f in bench_run.findings
                    if (f.get("finding_id") or f.get("id")) == finding_id
                ),
                None,
            )
            if matched_finding is None:
                raise HTTPException(
                    status_code=404, detail=f"run {run_id!r} has no finding {finding_id!r}"
                )
        else:
            from radion.api.reading_room import analysis_result_version

            seen_digest = str(payload.get("evidence_digest") or "").strip()
            made_on = state["store"].latest_run(study_uid)
            current_result = (
                analysis_result_version(SimpleNamespace(latest_run=lambda _uid: made_on), study_uid) or {}
            )
            if seen_digest and seen_digest != current_result.get("evidence_digest"):
                raise HTTPException(
                    status_code=409,
                    detail="the analysis changed since this page was loaded; reload it and review again",
                )
            compiled = (made_on or {}).get("evidence") or {}
            compiled_ids = {
                f.get("id") for f in (compiled.get("findings") or ()) if isinstance(f, dict)
            }
            if finding_id not in compiled_ids:
                raise HTTPException(
                    status_code=404,
                    detail=f"the study's latest analysis has no finding {finding_id!r}",
                )

        if action == "accept" and matched_finding is not None:
            if not measurement_id and measurement is None:
                mids = matched_finding.get("measurement_ids") or ()
                if mids:
                    measurement_id = mids[0]
            if concept is None:
                concept = matched_finding.get("concept")
            if point_mm is None:
                point_mm = matched_finding.get("point_mm")

        if measurement_id and measurement is None:
            try:
                m_obj = state["ui_session"].lookup_measurement(str(measurement_id), study_uid)
                measurement = (
                    m_obj.model_dump(mode="json") if hasattr(m_obj, "model_dump") else dict(m_obj)
                )
            except Exception:  # noqa: BLE001
                for call in state["ledger"].calls(run_id):
                    if (call.result or {}).get("measurement_id") == str(measurement_id):
                        measurement = dict(call.result)
                        break

        # If accepting a compiler finding (or an agent finding backed by compiled evidence without session measurement_ids),
        # recover its scalar measurement and patient-space point from the study's EvidenceBundle.
        if action == "accept" and (measurement is None or point_mm is None):
            latest_ev_row = state["store"].latest_run(study_uid)
            ev = (latest_ev_row or {}).get("evidence") or {}
            ev_refs: list[str] = []
            if run_id == "compiler":
                ev_refs.append(finding_id)
            if matched_finding is not None:
                ev_refs.extend(str(r) for r in (matched_finding.get("evidence_refs") or ()))
            ev_findings = {f.get("id"): f for f in (ev.get("findings") or ()) if isinstance(f, dict) and f.get("id")}
            ev_obs = {o.get("id"): o for o in (ev.get("observations") or ()) if isinstance(o, dict) and o.get("id")}
            for ref in ev_refs:
                ef = ev_findings.get(ref)
                if ef is not None:
                    if concept is None:
                        concept = ef.get("concept")
                    p_obs_id = ef.get("primary_observation_id") or ((ef.get("observation_ids") or [None])[0])
                    p_obs = ev_obs.get(p_obs_id) if p_obs_id else None
                    if point_mm is None and p_obs and isinstance(p_obs.get("geometry"), dict):
                        g = p_obs["geometry"]
                        if isinstance(g.get("point"), dict):
                            point_mm = [float(g["point"]["x"]), float(g["point"]["y"]), float(g["point"]["z"])]
                        elif isinstance(g.get("bbox"), dict) and g["bbox"].get("min") and g["bbox"].get("max"):
                            lo, hi = g["bbox"]["min"], g["bbox"]["max"]
                            point_mm = [(float(lo[i]) + float(hi[i])) / 2.0 for i in range(3)]
                    if measurement is None and ef.get("measurements"):
                        for em in ef["measurements"]:
                            q = (em or {}).get("quantity") or {}
                            val, unit = q.get("value"), q.get("unit")
                            if val is None:
                                continue
                            if unit == "mm":
                                measurement = {"kind": "distance", "mm": float(val)}
                                break
                            if unit == "mm3":
                                measurement = {"kind": "mask", "volume_mm3": float(val), "equivalent_diameter_mm": 2.0 * (3.0 * float(val) / 12.5663706) ** (1.0 / 3.0)}
                                break
                            if unit == "[hnsf'U]":
                                measurement = {"kind": "roi", "mean": float(val)}
                                break
                elif ref in ev_obs and point_mm is None:
                    g = (ev_obs[ref].get("geometry") or {})
                    if isinstance(g.get("point"), dict):
                        point_mm = [float(g["point"]["x"]), float(g["point"]["y"]), float(g["point"]["z"])]

        if point_mm is None and isinstance(measurement, dict):
            if isinstance(measurement.get("centroid_mm"), list) and len(measurement["centroid_mm"]) == 3:
                point_mm = [float(v) for v in measurement["centroid_mm"]]
            elif isinstance(measurement.get("center_mm"), list) and len(measurement["center_mm"]) == 3:
                point_mm = [float(v) for v in measurement["center_mm"]]
            elif isinstance(measurement.get("long_endpoints_mm"), list) and len(measurement["long_endpoints_mm"]) == 2:
                e0, e1 = measurement["long_endpoints_mm"]
                if len(e0) == 3 and len(e1) == 3:
                    point_mm = [(float(e0[i]) + float(e1[i])) / 2.0 for i in range(3)]
            elif isinstance(measurement.get("p1_mm"), list) and isinstance(measurement.get("p2_mm"), list):
                p1, p2 = measurement["p1_mm"], measurement["p2_mm"]
                if len(p1) == 3 and len(p2) == 3:
                    point_mm = [(float(p1[i]) + float(p2[i])) / 2.0 for i in range(3)]

        if action == "correct" and not measurement_id and measurement is None:
            raise HTTPException(
                status_code=422,
                detail="correct action requires a measurement_id made with the instruments",
            )

        try:
            saved = state["store"].save_review(
                run_id=run_id,
                study_uid=study_uid,
                finding_id=finding_id,
                action=action,
                reviewer=reviewer,
                measurement_id=str(measurement_id) if measurement_id else None,
                measurement=measurement,
                concept=concept,
                point_mm=point_mm,
                note=payload.get("note"),
                made_on=made_on,
            )
        except ReviewConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        state["store"].audit(
            action=f"review.{action}",
            actor=reviewer,
            study_uid=study_uid,
            detail={"run_id": run_id, "finding_id": finding_id, "measurement_id": measurement_id},
        )
        site_pack = None
        if not settings().desktop_root:
            try:
                built = build_site_pack(state["store"], settings=settings())
                if built is not None:
                    site_pack = {"pack_id": built.id, "tasks": len(built.tasks), "digest": built.digest[:16]}
            except Exception as exc:  # noqa: BLE001
                logger.warning("site pack update skipped: %s", exc)
        return {"review": _jsonable(saved), "site_pack": site_pack}

    def _do_save_study_report(study_uid: str, payload: dict, reviewer_header: str | None) -> dict:
        """Save a draft, or sign the report against one exact analysis result.

        Signing is the review gate: it needs a named reviewer, no finding still
        pending review, and the result version (bundle id and evidence digest)
        the reviewer read. Only a signed report lets an SR leave as FINAL, and
        only signing pushes it to the archive; a draft save never STOWs.
        """
        from radion.api.reading_room import build_study_report_draft
        from radion.domain.evidence import EvidenceBundle
        from radion.storage.db import ReportConflict, ReviewConflict

        exam_type = str(payload.get("exam_type") or "").strip() or None
        language = str(payload.get("language") or "en").strip()
        run_id = str(payload.get("run_id") or "").strip() or None
        # Read before every check below: a review that lands after this one was
        # not checked, and the store refuses to sign over it.
        newest_review = state["store"].list_reviews(study_uid=study_uid, limit=1)
        try:
            draft = build_study_report_draft(
                store=state["store"],
                ledger=state["ledger"],
                study_uid=study_uid,
                exam_type=exam_type,
                language=language,
                run_id=run_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # What the reviewer sent is what is saved, also when they cleared it: the
        # draft's machine text only fills in what was not sent at all.
        sections = payload.get("sections")
        if sections is None:
            sections = draft["sections"]
        impression = payload.get("impression")
        if impression is None:
            impression = [i["text"] for i in draft["impression"]]
        if not isinstance(sections, list) or not isinstance(impression, list):
            raise HTTPException(status_code=422, detail="sections and impression must be lists")
        reviewer = str(payload.get("reviewer") or reviewer_header or "").strip()
        if len(reviewer) > 128:
            raise HTTPException(status_code=422, detail="the reviewer's name is too long (128 characters)")
        # Only a JSON true signs: a string such as "false" must not.
        sign = payload.get("sign") is True
        expected_version = payload.get("version")
        if expected_version is not None:
            try:
                expected_version = int(expected_version)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail="version must be a number") from exc

        signed_bundle_id = signed_digest = latest = None
        if sign:
            from radion.storage.db import signing_name_problem

            problem = signing_name_problem(reviewer)
            if problem:
                raise HTTPException(status_code=422, detail=problem)
            read_bundle = str(payload.get("bundle_id") or "").strip()
            read_digest = str(payload.get("evidence_digest") or "").strip()
            if not read_bundle or not read_digest:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "signing needs the analysis result you read (bundle_id and "
                        "evidence_digest, as the report draft gives them under 'result')"
                    ),
                )
            read_token = str(payload.get("read_token") or "").strip()
            if not read_token:
                raise HTTPException(
                    status_code=422,
                    detail="signing needs the read_token of the report draft you read; reload the page and sign again",
                )
            pending = int((draft.get("counts") or {}).get("pending") or 0)
            if pending:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"{pending} finding(s) are still pending review; accept, correct or "
                        "reject each one before signing. The report can be saved as a draft."
                    ),
                )
            latest = state["store"].latest_run(study_uid)
            if not latest or not latest.get("evidence"):
                raise HTTPException(
                    status_code=409, detail="the study has no analysis result to sign"
                )
            bundle = EvidenceBundle.model_validate(latest["evidence"])
            from radion.service import compiled_review_state

            unreviewed, _withheld = compiled_review_state(state["store"], bundle)
            if unreviewed:
                # The released SR carries the analysis's own findings, whichever
                # run the report text was drafted from.
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"{len(unreviewed)} finding(s) of the analysis are still pending "
                        "review; accept, correct or reject each one before signing."
                    ),
                )
            signed_bundle_id = bundle.bundle_id
            signed_digest = bundle.evidence_digest
            if latest.get("evidence_digest") and latest["evidence_digest"] != signed_digest:
                raise HTTPException(
                    status_code=409,
                    detail="the stored analysis does not match its recorded digest; re-run it first",
                )
            if (read_bundle, read_digest) != (signed_bundle_id, signed_digest):
                # A re-analysis landed after the reviewer loaded the report: the
                # signature would vouch for a result they never read.
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "result_changed",
                        "message": (
                            "the analysis changed since you read it; reload the report, "
                            "check the new result and sign again"
                        ),
                        "result": {"bundle_id": signed_bundle_id, "evidence_digest": signed_digest},
                    },
                )
            if read_token != draft["read_token"]:
                # A finding was reviewed elsewhere, or an agent run came in: the
                # text and reviews now stored are not the ones the signer read.
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "the report changed since you read it (a finding was reviewed "
                        "elsewhere, or another run was opened); reload it, check it and sign again"
                    ),
                )
            from radion.service import another_patient_now

            if another_patient_now(study_uid, bundle, latest, settings()):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "the images of this study now show another patient or exam than the ones "
                        "that were analysed; run the analysis again, check the result and sign it"
                    ),
                )
        try:
            saved = state["store"].save_study_report(
                study_uid=study_uid,
                run_id=draft["run_id"],
                exam_type=draft["exam_type"],
                language=draft["language"],
                sections=sections,
                impression=impression,
                links={"counts": draft["counts"]},
                reviewer=reviewer or None,
                expected_version=expected_version,
                sign=sign,
                signed_bundle_id=signed_bundle_id,
                signed_digest=signed_digest,
                reviews_checked_to=newest_review[0].get("at") if newest_review else None,
                result_stored_at=(latest or {}).get("created_at"),
            )
        except ReviewConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ReportConflict as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "conflict", "message": str(exc), "version": exc.current_version},
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        exported = None
        if payload.get("export_dicom"):
            if not sign:
                exported = {
                    "stored": False,
                    "held": "the report is a draft; it is sent to the archive when it is signed",
                }
            else:
                from radion.service import annotations_for

                try:
                    exported = annotations_for(study_uid, settings(), stow=True)
                except ServiceError as exc:
                    exported = {"stored": False, "error": str(exc)}
        state["store"].audit(
            action="report.sign" if sign else "report.save",
            actor=reviewer or None,
            study_uid=study_uid,
            detail={
                "language": draft["language"],
                "exam_type": draft["exam_type"],
                "version": saved.get("version"),
                "status": saved.get("status"),
                "bundle_id": signed_bundle_id,
                "evidence_digest": signed_digest,
                "pending": (draft.get("counts") or {}).get("pending"),
            },
        )
        return {"report": _jsonable(saved), "draft": draft, "export": exported}

    @app.post("/api/v1/studies/upload", dependencies=[Depends(require_key)])
    async def api_upload_study(
        files: list[UploadFile] = File(...),
        analyse: bool = Form(default=False),
    ) -> dict:
        pairs = [(f.filename or "file.dcm", await f.read()) for f in files]
        return _do_upload(pairs, analyse_async=analyse)

    @app.post("/api/v1/studies/import-nifti", dependencies=[Depends(require_key)])
    async def api_import_nifti(
        file: UploadFile = File(...),
        modality: str = Form(...),
        description: str | None = Form(default=None),
    ) -> dict:
        return _do_import_nifti(
            await file.read(),
            filename=file.filename or "volume.nii.gz",
            modality=modality,
            description=description,
        )

    @app.post("/api/v1/studies/{study_uid}/attest", dependencies=[Depends(require_key)])
    def api_attest_study(study_uid: str, payload: dict) -> dict:
        if state["store"].get_study(study_uid) is None:
            raise HTTPException(status_code=404, detail="unknown study")
        actor = payload.get("actor")
        if not isinstance(actor, str) or not actor.strip():
            raise HTTPException(status_code=422, detail="an explicit attestation actor is required")
        actor = actor.strip()
        dc = payload.get("data_class")
        if dc is not None and dc not in ("public", "restricted"):
            raise HTTPException(status_code=422, detail="data_class must be 'public' or 'restricted'")
        deid_actor = actor if payload.get("deidentified") else None
        state["store"].set_study_data_class(study_uid, data_class=dc, deidentified_by=deid_actor)
        state["store"].audit(
            action="study.attest",
            actor=actor,
            study_uid=study_uid,
            detail={"data_class": dc, "deidentified": bool(deid_actor)},
        )
        return _jsonable(state["store"].get_study(study_uid) or {})

    @app.post("/api/v1/studies/{study_uid}/runs", dependencies=[Depends(require_key)])
    def api_start_study_run(
        study_uid: str,
        payload: dict | None = None,
        sync: bool = Query(default=False),
    ) -> dict:
        return _do_start_study_run(study_uid, payload, sync=sync)

    @app.get("/api/v1/studies/{study_uid}/runs", dependencies=[Depends(require_key)])
    def api_list_study_runs(study_uid: str, limit: int = Query(default=20, le=100)) -> dict:
        runs = state["ledger"].runs_for_study(study_uid, limit=limit)
        return {"runs": [r.model_dump(mode="json") for r in runs]}

    def _do_compare_study_runs(study_uid: str, run_ids: list[str] | None) -> dict:
        from radion.api.reading_room import RunNotInStudy, build_session_comparison

        try:
            try:
                study = state["store"].get_study(study_uid)
            except Exception:
                study = None
                store_unavailable = True
            else:
                store_unavailable = False
            if study is None and not store_unavailable:
                raise HTTPException(status_code=404, detail="unknown study")
            return build_session_comparison(state["ledger"], study_uid, run_ids or [])
        except HTTPException:
            raise
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown run: {exc.args[0]}") from exc
        except RunNotInStudy as exc:
            raise HTTPException(status_code=404, detail="run is not part of this study") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/studies/{study_uid}/runs/compare", dependencies=[Depends(require_key)])
    def api_compare_study_runs(
        study_uid: str, run_id: list[str] | None = Query(default=None)
    ) -> dict:
        return _do_compare_study_runs(study_uid, run_id)

    def _do_bulk_agent_runs(payload: dict) -> dict:
        study_uids = payload.get("study_uids")
        if not isinstance(study_uids, list) or not study_uids:
            raise HTTPException(status_code=422, detail="study_uids must be a non-empty list")
        if len(study_uids) > 500:
            raise HTTPException(status_code=422, detail="at most 500 studies may be submitted at once")
        run_payload = {key: value for key, value in payload.items() if key != "study_uids"}
        started: list[dict] = []
        failures: list[dict] = []
        for raw_uid in study_uids:
            study_uid = str(raw_uid).strip()
            if not study_uid:
                continue
            try:
                started.append(_do_start_study_run(study_uid, run_payload, sync=False))
            except HTTPException as exc:
                failures.append({"study_uid": study_uid, "status_code": exc.status_code, "detail": exc.detail})
        return {
            "session_ids": [item["run_id"] for item in started if item.get("run_id")],
            "started": started,
            "failures": failures,
            "total": len(study_uids),
        }

    @app.post("/api/v1/agent-runs/bulk", dependencies=[Depends(require_key)])
    def api_bulk_agent_runs(payload: dict) -> dict:
        return _do_bulk_agent_runs(payload)

    @app.get("/api/v1/sessions/{session_id}", dependencies=[Depends(require_key)])
    def api_get_session(session_id: str) -> dict:
        from radion.agent.runner import pending_checkpoint
        from radion.api.reading_room import build_live_checklist, build_study_report_draft

        run = state["ledger"].get_run(session_id)
        if run is None:
            raise HTTPException(status_code=404, detail="unknown session")
        calls = state["ledger"].calls(session_id)
        try:
            report = build_study_report_draft(
                store=state["store"], ledger=state["ledger"], study_uid=run.study_uid, run_id=session_id
            )
        except Exception:  # degraded JSONL sessions remain readable without the store
            report = None
        checkpoint = pending_checkpoint(state["ledger"], run)
        return {
            "session_id": session_id,
            "run": run.model_dump(mode="json"),
            "cursor": calls[-1].seq if calls else 0,
            "checklist": build_live_checklist(run, calls, report),
            "approval_checkpoint": checkpoint.result if checkpoint else None,
        }

    @app.post("/api/v1/sessions/{session_id}/cancel", dependencies=[Depends(require_key)])
    def api_cancel_session(session_id: str) -> dict:
        from radion.agent.permissions import BROKER
        from radion.agent.runner import pending_checkpoint

        ledger = state["ledger"]
        run = ledger.get_run(session_id)
        if run is None:
            raise HTTPException(status_code=404, detail="unknown session")
        checkpoint = pending_checkpoint(ledger, run)
        claimed = checkpoint and ledger.claim_interrupted_checkpoint(session_id, checkpoint.seq)
        requested = ledger.request_cancel(session_id)
        if claimed:
            ledger.save_run(claimed.with_status("cancelled", "reader cancelled the interrupted checkpoint"))
            BROKER.forget(session_id)
        elif requested:
            BROKER.resolve(session_id, approve=False, reason="session cancellation requested")
        current = ledger.get_run(session_id) or run
        return {"session_id": session_id, "requested": requested, "status": current.status}

    @app.get("/api/v1/runs/{run_id}/events", dependencies=[Depends(require_key)])
    async def api_run_events(
        run_id: str, cursor: int = Query(default=0, ge=0), last_event_id: str | None = Header(default=None)
    ) -> StreamingResponse:
        from radion.api.reading_room import stream_run_events

        if last_event_id and len(last_event_id) <= 18 and last_event_id.isascii() and last_event_id.isdecimal():
            cursor = max(cursor, int(last_event_id))
        return StreamingResponse(
            stream_run_events(state["ledger"], run_id, cursor=cursor),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/v1/studies/{study_uid}/tools/{tool_name}", dependencies=[Depends(require_key)])
    def api_palette_tool(study_uid: str, tool_name: str, payload: dict | None = None) -> dict:
        return _do_palette_tool(study_uid, tool_name, payload)

    @app.post("/api/v1/findings/{finding_id}/review", dependencies=[Depends(require_key)])
    def api_review_finding(
        finding_id: str,
        payload: dict,
        x_radion_reviewer: str | None = Header(default=None),
    ) -> dict:
        return _do_review_finding(finding_id, payload, x_radion_reviewer)

    @app.get("/api/v1/studies/{study_uid}/report", dependencies=[Depends(require_key)])
    def api_get_study_report(
        study_uid: str,
        exam_type: str | None = None,
        language: str = "en",
        run_id: str | None = None,
    ) -> dict:
        from radion.api.reading_room import build_study_report_draft

        if state["store"].get_study(study_uid) is None:
            raise HTTPException(status_code=404, detail="unknown study")
        try:
            return build_study_report_draft(
                store=state["store"],
                ledger=state["ledger"],
                study_uid=study_uid,
                exam_type=exam_type,
                language=language,
                run_id=run_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/studies/{study_uid}/report", dependencies=[Depends(require_key)])
    def api_save_study_report(
        study_uid: str,
        payload: dict,
        x_radion_reviewer: str | None = Header(default=None),
    ) -> dict:
        if state["store"].get_study(study_uid) is None:
            raise HTTPException(status_code=404, detail="unknown study")
        return _do_save_study_report(study_uid, payload, x_radion_reviewer)

    @app.get("/api/v1/scorecard", dependencies=[Depends(require_key)])
    def api_scorecard(
        pack: str | None = None,
        skill: str | None = None,
        modality: str | None = None,
        mode: str | None = None,
    ) -> dict:
        from radion.api.reading_room import build_scorecard_data

        return build_scorecard_data(
            settings(),
            state["store"],
            pack_filter=pack,
            skill_filter=skill,
            modality_filter=modality,
            mode_filter=mode,
        )

    # -- read protocols (one block, both credentials) ----------------------
    def _do_list_protocols() -> dict:
        """Every read protocol: the packaged defaults, then this site's own.

        A malformed file is listed with its reason rather than dropped, so a
        radiologist can fix the file where it lives.
        """
        from radion.agent import protocols as protocol_files

        current = settings()
        entries = protocol_files.list_protocols(current)
        return {
            "protocols": [entry.as_dict() for entry in entries],
            "usable": sum(1 for entry in entries if entry.usable),
            "directories": {
                "packaged": str(protocol_files.PACKAGED_DIR),
                "site": str(protocol_files.site_dir(current)),
            },
        }

    @app.get("/api/v1/protocols", dependencies=[Depends(require_key)])
    def api_list_protocols() -> dict:
        return _do_list_protocols()

    @app.get("/ui/protocols", dependencies=console)
    def ui_list_protocols() -> dict:
        return _do_list_protocols()

    # -- same-origin browser UI endpoints (share console credential) -------
    @app.post("/ui/studies/upload", dependencies=console)
    async def ui_upload_study(
        files: list[UploadFile] = File(...),
        analyse: bool = Form(default=True),
    ) -> dict:
        pairs = [(f.filename or "file.dcm", await f.read()) for f in files]
        return _do_upload(pairs, analyse_async=analyse)

    @app.post("/ui/demo-cases/load", dependencies=console)
    def ui_load_demo_cases() -> dict:
        """Load the bundled public demo radiographs (idempotent per study UID)."""
        from radion.dicom.upload import UploadError, ingest_uploaded_files

        cases = _demo_cases(settings())
        if not cases:
            raise HTTPException(status_code=404, detail="no bundled demo cases are available")
        loaded: list[str] = []
        skipped: list[str] = []
        errors: list[str] = []
        for case, paths in cases:
            study_uid = str(case.get("study_uid") or "")
            if study_uid and state["store"].get_study(study_uid) is not None:
                skipped.append(study_uid)
                continue
            payload = [(path.name, path.read_bytes()) for path in paths]
            try:
                result = ingest_uploaded_files(
                    payload, settings=settings(), store=state["store"], analyse_async=True
                )
            except UploadError as exc:
                errors.append(f"{case.get('directory')}: {exc}")
                continue
            loaded.append(result["study_uid"])
        return {
            "loaded": len(loaded),
            "skipped": len(skipped),
            "failed": len(errors),
            "errors": errors,
            "study_uids": loaded + skipped,
        }

    @app.post("/ui/studies/import-nifti", dependencies=console)
    async def ui_import_nifti(
        file: UploadFile = File(...),
        modality: str = Form(...),
        description: str | None = Form(default=None),
    ) -> dict:
        return _do_import_nifti(
            await file.read(),
            filename=file.filename or "volume.nii.gz",
            modality=modality,
            description=description,
        )

    @app.post("/ui/studies/{study_uid}/attest", dependencies=console)
    def ui_attest_study(study_uid: str, payload: dict) -> dict:
        return api_attest_study(study_uid, payload)

    @app.post("/ui/studies/{study_uid}/analyse", dependencies=console)
    def ui_analyse_study(study_uid: str, sync: bool = Query(default=False)) -> dict:
        return analyse_study(study_uid, payload={"source": "dicomweb"}, sync=sync)

    @app.post("/ui/studies/{study_uid}/runs", dependencies=console)
    def ui_start_study_run(
        study_uid: str,
        payload: dict | None = None,
        sync: bool = Query(default=False),
    ) -> dict:
        return _do_start_study_run(study_uid, payload, sync=sync)

    @app.get("/ui/studies/{study_uid}/runs", dependencies=console)
    def ui_list_study_runs(study_uid: str, limit: int = Query(default=20, le=100)) -> dict:
        runs = state["ledger"].runs_for_study(study_uid, limit=limit)
        return {"runs": [r.model_dump(mode="json") for r in runs]}

    @app.get("/ui/studies/{study_uid}/runs/compare", dependencies=console)
    def ui_compare_study_runs(
        study_uid: str, run_id: list[str] | None = Query(default=None)
    ) -> dict:
        return _do_compare_study_runs(study_uid, run_id)

    @app.post("/ui/agent-runs/bulk", dependencies=console)
    def ui_bulk_agent_runs(payload: dict) -> dict:
        return _do_bulk_agent_runs(payload)

    @app.get("/ui/sessions/{session_id}", dependencies=console)
    def ui_get_session(session_id: str) -> dict:
        return api_get_session(session_id)

    @app.post("/ui/sessions/{session_id}/cancel", dependencies=console)
    def ui_cancel_session(session_id: str) -> dict:
        return api_cancel_session(session_id)

    @app.get("/ui/runs/{run_id}", dependencies=console)
    def ui_get_run(run_id: str) -> dict:
        from radion.api.reading_room import lookup_any_ledger_run

        ledger_run, calls = lookup_any_ledger_run(settings(), state["store"], run_id)
        if ledger_run is None:
            raise HTTPException(status_code=404, detail="unknown run")
        reviews = [_jsonable(r) for r in state["store"].list_reviews(run_id=run_id)]
        return {
            "run": ledger_run.model_dump(mode="json"),
            "calls": calls,
            "findings": list(ledger_run.findings),
            "report": ledger_run.report,
            "reviews": reviews,
        }

    @app.get("/ui/runs/{run_id}/events", dependencies=console)
    async def ui_run_events(
        run_id: str, cursor: int = Query(default=0, ge=0), last_event_id: str | None = Header(default=None)
    ) -> StreamingResponse:
        return await api_run_events(run_id, cursor, last_event_id)

    # -- package 3.3: per-toolset permissions, asked in the reading room -----
    # The reader's own console credential answers an `ask`; the agent's API key
    # never can. The map itself is read-only here: the file is the source of
    # truth, and an installation that never writes it sees every toolset allow.
    def _do_permission_map() -> dict:
        from radion.agent.permissions import load_permissions

        return load_permissions(settings()).as_dict()

    def _do_pending_permissions(study_uid: str) -> dict:
        from radion.agent.permissions import BROKER
        from radion.agent.runner import pending_checkpoint

        ledger = state["ledger"]
        pending = BROKER.pending_for_study(study_uid)
        for run in ledger.runs_for_study(study_uid, limit=100):
            checkpoint = pending_checkpoint(ledger, run)
            if checkpoint:
                pending.append({**checkpoint.result, "study_uid": study_uid, "interrupted": True})
        return {"study_uid": study_uid, "pending": pending}

    def _do_permission_decision(
        study_uid: str, payload: dict, *, answered_by: str | None = None
    ) -> dict:
        from radion.agent.permissions import BROKER
        from radion.agent.runner import pending_checkpoint, resume_approval_checkpoint

        run_id = str(payload.get("run_id") or "").strip()
        if not run_id:
            raise HTTPException(status_code=422, detail="run_id is required")
        approve = payload.get("approve")
        if not isinstance(approve, bool):
            raise HTTPException(status_code=422, detail="approve must be true or false")
        ledger = state["ledger"]
        run = ledger.get_run(run_id)
        live = BROKER.pending(run_id)
        if (run is None or run.study_uid != study_uid) and (live is None or live.study_uid != study_uid):
            raise HTTPException(
                status_code=404, detail="no pending permission question for that run"
            )
        name = payload.get("checkpoint_id")
        if name is not None and not isinstance(name, str):
            raise HTTPException(status_code=422, detail="checkpoint_id must be a string")
        checkpoint = pending_checkpoint(ledger, run) if run else None
        if checkpoint:
            if name != checkpoint.result.get("checkpoint_id"):
                raise HTTPException(status_code=409, detail="the interrupted approval checkpoint must be named")
            claimed = ledger.claim_interrupted_checkpoint(run_id, checkpoint.seq)
            if not claimed:
                raise HTTPException(status_code=409, detail="checkpoint no longer pending")
            finished = resume_approval_checkpoint(
                claimed, checkpoint, approve=approve, ledger=ledger, settings=settings(), store=store(),
            )
            return {"run_id": run_id, "resolved": True, "approve": approve, "checkpoint_id": name,
                    "status": finished.status, "note": finished.note}

        if live is None or live.study_uid != study_uid:
            raise HTTPException(status_code=409, detail="question no longer pending")
        resolved = BROKER.resolve(
            run_id,
            approve=approve,
            reason=payload.get("reason"),
            answered_by=answered_by,
            checkpoint_id=name,
        )
        if not resolved:
            raise HTTPException(status_code=409, detail="question no longer pending")
        return {"run_id": run_id, "resolved": resolved, "approve": approve}

    @app.get("/api/v1/permissions", dependencies=[Depends(require_key)])
    def api_permission_map() -> dict:
        return _do_permission_map()

    @app.get("/ui/permissions", dependencies=console)
    def ui_permission_map() -> dict:
        return _do_permission_map()

    @app.get(
        "/api/v1/studies/{study_uid}/permissions/pending",
        dependencies=[Depends(require_key)],
    )
    def api_pending_permissions(study_uid: str) -> dict:
        return _do_pending_permissions(study_uid)

    @app.get("/ui/studies/{study_uid}/permissions/pending", dependencies=console)
    def ui_pending_permissions(study_uid: str) -> dict:
        return _do_pending_permissions(study_uid)

    @app.post(
        "/api/v1/studies/{study_uid}/permissions/decision",
        dependencies=[Depends(require_key)],
    )
    def api_permission_decision(study_uid: str, payload: dict) -> dict:
        return _do_permission_decision(study_uid, payload)

    @app.post("/ui/studies/{study_uid}/permissions/decision", dependencies=console)
    def ui_permission_decision(
        study_uid: str,
        payload: dict,
        x_radion_reviewer: str | None = Header(default=None),
    ) -> dict:
        return _do_permission_decision(study_uid, payload, answered_by=x_radion_reviewer)

    @app.get("/ui/studies/{study_uid}/state", dependencies=console)
    def ui_study_state(study_uid: str) -> dict:
        """What the open page should be showing.

        A study can be analysed after the page was rendered (the worklist drop
        zone analyses in the background), and the radiologist should not have to
        reload to see the findings land. The page polls this and reloads when the
        token changes; nothing here is a proof of anything, so it stays small.
        """
        if state["store"].get_study(study_uid) is None:
            raise HTTPException(status_code=404, detail="unknown study")
        from radion.api.reading_room import analysis_result_version, report_as_it_stands

        latest = state["store"].latest_run(study_uid)
        report = report_as_it_stands(state["store"], study_uid) or {}
        runs = state["store"].list_runs(study_uid, limit=50)
        result = analysis_result_version(state["store"], study_uid) or {}
        return {
            "study_uid": study_uid,
            "bundle_id": (latest or {}).get("bundle_id"),
            # A re-analysis can replace the result under the same bundle id; the
            # page reloads on either change, so a reviewer always reads (and
            # signs) the result that is stored.
            "evidence_digest": result.get("evidence_digest"),
            "analyses": len(runs),
            # So that an open page stops saying "signed" when that ends.
            "report": {k: report.get(k) for k in ("version", "status", "signed_by", "signature_problem")},
        }

    @app.post("/ui/studies/{study_uid}/tools/{tool_name}", dependencies=console)
    def ui_palette_tool(study_uid: str, tool_name: str, payload: dict | None = None) -> dict:
        return _do_palette_tool(study_uid, tool_name, payload)

    @app.post("/ui/studies/{study_uid}/annotations/download", dependencies=console)
    def ui_download_annotations(study_uid: str, payload: dict) -> Response:
        if not payload.get("measurement_ids") and not payload.get("mask_ids"):
            raise HTTPException(status_code=422, detail="choose a measurement or mask to export")
        buffer = io.BytesIO()
        settings().work_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="annotations-", dir=settings().work_dir) as directory:
            _do_palette_tool(study_uid, "export_annotations", {**payload, "stow": False}, output_dir=Path(directory))
            with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(Path(directory).glob("*.dcm")):
                    archive.write(path, arcname=path.name)
        return Response(
            buffer.getvalue(), media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="radion-annotations.zip"', "Cache-Control": "no-store"},
        )

    @app.post("/ui/findings/{finding_id}/review", dependencies=console)
    def ui_review_finding(
        finding_id: str,
        payload: dict,
        x_radion_reviewer: str | None = Header(default=None),
    ) -> dict:
        return _do_review_finding(finding_id, payload, x_radion_reviewer)

    @app.get("/ui/studies/{study_uid}/report", dependencies=console)
    def ui_get_study_report(
        study_uid: str,
        exam_type: str | None = None,
        language: str = "en",
        run_id: str | None = None,
    ) -> dict:
        return api_get_study_report(
            study_uid, exam_type=exam_type, language=language, run_id=run_id
        )

    @app.post("/ui/studies/{study_uid}/report", dependencies=console)
    def ui_save_study_report(
        study_uid: str,
        payload: dict,
        x_radion_reviewer: str | None = Header(default=None),
    ) -> dict:
        return _do_save_study_report(study_uid, payload, x_radion_reviewer)

    # -- console ----------------------------------------------------------
    def _assistant_home_data() -> tuple[dict, list[dict]]:
        """The assistant start screen: worklist, runs, providers, protocols, permissions."""
        from radion.agent.permissions import BROKER
        from radion.agent.runner import pending_checkpoint

        current = settings()
        ledger = state["ledger"]
        rows = state["store"].list_worklist(limit=50)
        studies: list[dict] = []
        for row in rows:
            uid = row["study_uid"]
            label = (row.get("description") or "").strip() or f"Study …{uid[-8:]}"
            failed = [str(tool) for tool in (row.get("failed_tools") or [])]
            studies.append({
                "uid": uid,
                "label": label,
                "modality": row.get("modality") or "",
                "region": row.get("body_region") or "",
                "date": str(row.get("study_date") or "")[:10],
                "dataClass": row.get("data_class") or "",
                "failedTools": failed,
                "hasBundle": bool(row.get("bundle_id")),
                "letter": next((ch.upper() for ch in label if ch.isalnum()), "S"),
            })
        status_copy = {
            "open": ("Running", "accent"),
            "answered": ("Finished", "ok"),
            "abandoned": ("Abandoned", "off"),
            "budget_exceeded": ("Budget exceeded", "warn"),
            "cancelled": ("Stopped", "off"),
            "interrupted": ("Interrupted", "warn"),
            "error": ("Failed", "warn"),
        }
        runs: list[dict] = []
        for run in ledger.workspace_runs(history_limit=30):
            if not run.study_uid or run.pack_id:
                continue
            needs_approval = False
            # An approval can be held by a live run (the broker) or by a run
            # that stopped at its checkpoint (interrupted): both wait on a person,
            # and neither may read as plain "Running" or "Interrupted".
            if run.status in ("open", "interrupted"):
                try:
                    needs_approval = bool(
                        BROKER.pending(run.run_id) or pending_checkpoint(ledger, run)
                    )
                except Exception:  # pragma: no cover - defensive for a stale run
                    needs_approval = False
            label, tone = status_copy.get(run.status, (run.status.replace("_", " ").title(), "off"))
            if needs_approval:
                label, tone = "Needs approval", "warn"
            runs.append({
                "id": run.run_id,
                "studyUid": run.study_uid,
                "studyLabel": next(
                    (s["label"] for s in studies if s["uid"] == run.study_uid),
                    f"Study …{run.study_uid[-8:]}",
                ),
                "request": (run.request or "Full systematic read").strip(),
                "protocol": run.protocol or "",
                "agent": run.agent_label,
                "status": run.status,
                "statusLabel": label,
                "tone": tone,
                "needsApproval": needs_approval,
                "startedAt": run.started_at.isoformat() if run.started_at else "",
            })

        # This page is the app's start screen, so a broken providers, protocols
        # or permissions file must degrade to an empty section, never a 500.
        # It must also say that it is broken: an empty list reads as "nothing
        # configured", which sends the reader to the wrong fix.
        try:
            providers = _do_providers()
        except Exception as exc:  # noqa: BLE001 - the start page must still render
            logger.warning("providers could not be read: %s", exc)
            providers = {
                "providers": [],
                "external_transmission": False,
                "error": f"The providers file could not be read ({type(exc).__name__}).",
            }
        protocols_error = ""
        try:
            protocols = _do_list_protocols()["protocols"]
        except Exception as exc:  # noqa: BLE001 - the start page must still render
            logger.warning("read protocols could not be listed: %s", exc)
            protocols = []
            protocols_error = f"The read protocols could not be listed ({type(exc).__name__})."
        try:
            permissions = _do_permission_map()
        except Exception:  # pragma: no cover - defensive for a first launch
            permissions = {"rows": [], "errors": ["the permissions file could not be read"]}
        perm_rows = permissions.get("rows") or []
        ask_count = sum(1 for row in perm_rows if row.get("permission") == "ask")
        deny_count = sum(1 for row in perm_rows if row.get("permission") == "deny")
        perm_errors = [str(line) for line in (permissions.get("errors") or [])]
        if perm_errors:
            approval_label, approval_tone = "Permissions file needs attention", "alert"
        elif deny_count and ask_count:
            approval_label, approval_tone = f"{ask_count} ask, {deny_count} deny", "alert"
        elif deny_count:
            approval_label, approval_tone = (
                f"{deny_count} toolset{'s' if deny_count != 1 else ''} denied",
                "alert",
            )
        elif ask_count:
            approval_label, approval_tone = (
                f"Ask on {ask_count} toolset{'s' if ask_count != 1 else ''}",
                "",
            )
        else:
            approval_label, approval_tone = "Allow all tools", ""

        provider_ready = any(
            provider.get("models")
            and (
                provider.get("local")
                or (providers.get("external_transmission") and provider.get("key_configured"))
            )
            for provider in providers.get("providers", [])
        )
        steps = [
            {"id": "study", "label": "Add a study", "href": "/worklist", "done": bool(studies)},
            {
                "id": "provider",
                "label": "Model endpoint ready",
                "href": "/settings",
                "done": provider_ready,
            },
            {"id": "run", "label": "Start a read", "href": "/agent-runs?new=1", "done": bool(runs)},
        ]
        done_count = sum(1 for step in steps if step["done"])
        guide = {
            "percent": round(100 * done_count / len(steps)),
            "done": done_count,
            "total": len(steps),
            "steps": steps,
            "cheer": "Great start!" if done_count else "Start here",
        }

        data = {
            "studies": studies,
            "runs": runs,
            "providers": providers,
            "protocols": protocols,
            "protocolsError": protocols_error,
            "permissions": {
                "rows": perm_rows,
                "errors": perm_errors,
                "path": permissions.get("path", ""),
                "ask": ask_count,
                "deny": deny_count,
            },
            "approval": {"label": approval_label, "tone": approval_tone},
            "guide": guide,
            "demoCount": len(_demo_cases(current)),
            "defaultReviewer": "dr.local",
        }
        grouped: dict[str, list[dict]] = {}
        for study in studies:
            grouped.setdefault(study["modality"] or "Other", []).append(study)
        study_groups = [
            {"name": name, "studies": items}
            for name, items in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
        ]
        return data, study_groups

    @app.get("/assistant", response_class=HTMLResponse, dependencies=console)
    def assistant_home_page(request: Request) -> HTMLResponse:
        assistant, study_groups = _assistant_home_data()
        return templates.TemplateResponse(
            request,
            "assistant_home.html",
            {"assistant": assistant, "study_groups": study_groups},
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/", response_class=HTMLResponse, dependencies=console)
    def assistant_root_page(request: Request) -> HTMLResponse:
        return assistant_home_page(request)

    @app.get("/studies", response_class=HTMLResponse, dependencies=console)
    def index(request: Request) -> HTMLResponse:
        current = settings()
        studies = state["store"].list_studies(limit=50)
        queue_stats = JobQueue(state["store"]).stats()
        registry = state["registry"]
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "studies": studies,
                "queue": queue_stats,
                "tools": [e.manifest for e in registry.all()],
                "tool_failures": registry.failures(),
                "viewer_url": current.viewer_url,
                "orthanc_url": current.orthanc_url,
            },
        )

    @app.get("/worklist", response_class=HTMLResponse, dependencies=console)
    def worklist_page(request: Request, limit: int = Query(default=100, le=500)) -> HTMLResponse:
        rows = store().list_worklist(limit)
        demo_cases = _demo_cases(settings())
        return templates.TemplateResponse(
            request,
            "worklist.html",
            {
                "rows": rows,
                "viewer_url": settings().viewer_url,
                # Shown on a desktop install only: where this computer keeps the exams.
                "data_root": settings().desktop_root,
                "demo_count": len(demo_cases),
            },
        )

    # -- agent harness ----------------------------------------------------
    @app.get("/ui/agent-runs", dependencies=console)
    def ui_agent_workspace(
        response: Response, run_id: str | None = None, cursor: int = Query(default=0, ge=0)
    ) -> dict:
        from radion.agent.permissions import BROKER
        from radion.agent.runner import pending_checkpoint
        from radion.api.reading_room import enrich_call_dict

        response.headers["Cache-Control"] = "no-store"
        ledger = state["ledger"]
        selected = ledger.get_run(run_id) if run_id else None
        if run_id and (selected is None or not selected.study_uid or selected.pack_id):
            raise HTTPException(status_code=404, detail="unknown study run")
        runs = ledger.workspace_runs()
        if selected:
            runs = [selected if run.run_id == run_id else run for run in runs]
            if not any(run.run_id == run_id for run in runs):
                runs.append(selected)
        labels = store().study_labels(list({run.study_uid for run in runs})) if runs else {}
        items = []
        detail = None
        for run in runs:
            live = BROKER.pending(run.run_id) if run.status == "open" else None
            checkpoint = pending_checkpoint(ledger, run)
            approval = None
            if live and live.study_uid == run.study_uid and live.decision is None and live.checkpoint_id:
                approval = live.as_dict()
            elif checkpoint:
                approval = {**checkpoint.result, "interrupted": True}
            item = {
                "run_id": run.run_id,
                "study_uid": run.study_uid,
                "study_label": labels.get(run.study_uid, run.study_uid),
                "agent_label": run.agent_label,
                "started_at": run.started_at,
                "status": run.status,
                "needs_approval": approval is not None,
            }
            items.append(item)
            if run.run_id == run_id:
                cancelling = run.status == "open" and ledger.cancel_requested(run.run_id)
                calls = []
                for call in ledger.calls_since(run.run_id, cursor):
                    calls.append(enrich_call_dict({
                        "seq": call.seq,
                        "tool": call.tool,
                        "at": call.at,
                        "error_code": call.error_code,
                        "result": {"artifact": call.result["artifact"]}
                        if call.result and call.result.get("artifact") else None,
                    }))
                detail = {
                    **item,
                    "request": run.request,
                    "protocol": run.protocol,
                    "note": run.note,
                    "fallback": run.fallback,
                    "findings": run.findings,
                    "approval": approval if not cancelling else None,
                    "cancelling": cancelling,
                    "calls": calls,
                }
        return {"runs": items, "selected": detail}

    @app.post("/ui/agent-runs/search", dependencies=console)
    def ui_search_agent_runs(response: Response, q: str = Body(embed=True, min_length=1, max_length=160)) -> dict:
        response.headers["Cache-Control"] = "no-store"
        query = q.strip()
        if not query:
            return {"runs": []}
        runs = state["ledger"].search_workspace_runs(query, store().matching_study_uids(query))
        labels = store().study_labels(list({run.study_uid for run in runs})) if runs else {}
        return {"runs": [{
            "run_id": run.run_id,
            "study_uid": run.study_uid,
            "study_label": labels.get(run.study_uid, run.study_uid),
            "request": run.request,
            "agent_label": run.agent_label,
            "started_at": run.started_at,
            "status": run.status,
        } for run in runs]}

    @app.get("/agent-runs", response_class=HTMLResponse, dependencies=console)
    def agent_workspace_page(
        request: Request, study_uid: str | None = None, run_id: str | None = None, new: bool = False,
    ) -> HTMLResponse:
        from radion.agent.providers import is_local_url

        study = store().get_study(study_uid) if study_uid and not run_id else None
        if study_uid and not run_id and study is None:
            raise HTTPException(status_code=404, detail="unknown study")
        composing = not run_id and (new or study is not None)
        providers = _do_providers() if composing else {}
        model_ready = any(provider.get("models") for provider in providers.get("providers", []))
        studies = store().list_studies(limit=100) if composing and study is None else []
        protocols = _do_list_protocols()["protocols"] if composing else []
        selected = state["ledger"].get_run(run_id) if run_id else None
        context = store().get_study(selected.study_uid) if selected and selected.study_uid and not selected.pack_id else None
        current = settings()
        legacy_model = None
        if current.llm_base_url and (
            is_local_url(current.llm_base_url) or current.llm_allow_external_transmission
        ):
            legacy_model = current.llm_model
        return templates.TemplateResponse(request, "agent_runs.html", {
            "study": study,
            "composing": composing,
            "studies": studies,
            "study_context": context,
            "protocols": protocols,
            "run_id": run_id,
            "providers": providers,
            "model_ready": model_ready,
            "legacy_model": legacy_model,
        }, headers={"Cache-Control": "no-store"})

    @app.get("/research", response_class=HTMLResponse, dependencies=console)
    def research_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "console_directory.html", {
            "title": "Research",
            "description": "Review benchmark results and compare agent performance.",
            "links": [
                ("/scorecard", "Scorecard", "Compare scored runs and review benchmark results."),
            ],
        })

    @app.get("/settings", response_class=HTMLResponse, dependencies=console)
    def settings_page(request: Request) -> HTMLResponse:
        current = settings()
        return templates.TemplateResponse(request, "settings.html", {
            "title": "Settings",
            "providers_payload": _do_providers(),
            "external_transmission": current.llm_allow_external_transmission,
        })

    @app.get("/agent", response_class=HTMLResponse, dependencies=console)
    def agent_page(request: Request) -> HTMLResponse:
        """Explain the harness and let a human run the scripted policy."""
        rows = store().list_worklist(30)
        studies = [row for row in rows if row.get("bundle_id")]
        return templates.TemplateResponse(
            request,
            "agent.html",
            {"studies": studies, "viewer_url": settings().viewer_url},
        )

    @app.get("/agent/run", response_class=HTMLResponse, dependencies=console)
    def agent_run(request: Request, study_uid: str) -> HTMLResponse:
        """Run the scripted harness policy on one study and show what it did."""
        from radion.agent import run_scripted
        from radion.harness.evidence import latest_evidence
        from radion.harness.target import load_target
        from radion.service import open_source
        from radion.storage.artifacts import ArtifactStore

        current = settings()
        report = None
        error = None
        try:
            evidence = latest_evidence(state["store"], study_uid)
            if evidence is None:
                raise RuntimeError("this study has no analysis yet; analyse it first")
            source = open_source("dicomweb", study_uid, current)
            target = load_target(source)
            report = run_scripted(
                target,
                evidence,
                artifacts=ArtifactStore(current.artifacts_dir),
                views_dir=current.work_dir / "views",
            )
        except Exception as exc:  # noqa: BLE001 - the page shows why it could not run
            error = f"{type(exc).__name__}: {exc}"
        study = state["store"].get_study(study_uid)
        return templates.TemplateResponse(
            request,
            "agent_run.html",
            {
                "study": study,
                "study_uid": study_uid,
                "report": report,
                "error": error,
                "viewer_url": current.viewer_url,
            },
        )

    @app.get("/studies/{study_uid}/preview", dependencies=console)
    def study_preview(study_uid: str, series_uid: str, instance_uid: str) -> Response:
        """Serve one rendered instance from the archive on this origin.

        The console is served from a different origin than the archive gateway;
        browsers block that cross-origin image, so the preview is proxied here.
        """
        from radion.dicom.client import DicomwebClient
        from radion.service import _dicom_headers

        current = settings()
        client = DicomwebClient(
            current.dicomweb_url, headers=_dicom_headers(current), timeout=15.0
        )
        try:
            content, media_type = client.retrieve_rendered(study_uid, series_uid, instance_uid)
        finally:
            client.close()
        return Response(content=content, media_type=media_type)

    @app.get("/agent/views/{name}", dependencies=console)
    def agent_view(name: str) -> FileResponse:
        """Serve a rendered crop. Only content-addressed PNG names are allowed."""
        if not re.fullmatch(r"[0-9a-f]{64}\.png", name):
            raise HTTPException(status_code=404, detail="unknown view")
        path = settings().work_dir / "views" / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="unknown view")
        return FileResponse(path, media_type="image/png")

    # Downloads for the console. A browser anchor cannot carry X-API-Key, so the
    # same payloads are served behind the console credential instead of the API
    # key: the pages and their download links share one gate.
    @app.get("/runs/{bundle_id}/evidence.json", dependencies=console)
    def download_evidence(bundle_id: str) -> Response:
        row = state["store"].get_run(bundle_id)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return JSONResponse(
            _jsonable(row),
            headers={
                "Content-Disposition": f'attachment; filename="radion-{bundle_id}-evidence.json"'
            },
        )

    # -- plugins ----------------------------------------------------------
    @app.get("/plugins", response_class=HTMLResponse, dependencies=console)
    def plugins_page(request: Request) -> HTMLResponse:
        """Every registered tool: manifest facts, licences, health and origin.

        The page reads the live registry, so a tool whose import failed appears
        with the reason instead of silently missing. The plugins folder is shown
        with what is unpacked in it, whether or not this process loaded it.
        """
        from radion.tools.install import list_installed, plugins_dir_for
        from radion.tools.registry import PLUGIN_ORIGIN

        registry = state["registry"]
        health = {report.tool_id: report for report in registry.health()}
        tools = [
            {
                "manifest": entry.manifest,
                "origin": entry.origin,
                "is_plugin": entry.origin.startswith(PLUGIN_ORIGIN),
                "health": health.get(entry.manifest.id),
            }
            for entry in registry.all()
        ]
        plugins_dir = plugins_dir_for(settings())
        return templates.TemplateResponse(
            request,
            "plugins.html",
            {
                "tools": tools,
                "plugins_dir": str(plugins_dir),
                "installed": list_installed(plugins_dir),
                "failures": registry.failures(),
                "plugin_count": sum(1 for tool in tools if tool["is_plugin"]),
            },
        )

    @app.get("/studies/{study_uid}", response_class=HTMLResponse, dependencies=console)
    def study_page(request: Request, study_uid: str) -> HTMLResponse:
        from radion.api.reading_room import (
            analysis_result_version,
            build_study_report_draft,
            default_exam_type,
            enrich_call_dict,
        )
        from radion.harness import calculators as calc

        current = settings()
        row = state["store"].get_study(study_uid)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown study")
        runs = state["store"].list_runs(study_uid)
        latest = state["store"].latest_run(study_uid)
        evidence = latest["evidence"] if latest else None

        agent_runs = state["ledger"].runs_for_study(study_uid, limit=50)
        latest_agent_run = agent_runs[0] if agent_runs else None
        latest_agent_calls = (
            state["ledger"].calls(latest_agent_run.run_id) if latest_agent_run else []
        )
        initial_calls = (
            [enrich_call_dict(c.model_dump(mode="json")) for c in latest_agent_calls]
            if latest_agent_run
            else []
        )
        report_draft = build_study_report_draft(
            store=state["store"],
            ledger=state["ledger"],
            study_uid=study_uid,
            run_id=latest_agent_run.run_id if latest_agent_run else None,
        )
        # Name the result whose findings this page prints, not one stored meanwhile.
        report_draft["result"] = analysis_result_version(
            SimpleNamespace(latest_run=lambda _uid: latest), study_uid
        )
        latest_checklist = None
        if latest_agent_run:
            from radion.api.reading_room import build_live_checklist

            latest_checklist = build_live_checklist(
                latest_agent_run,
                latest_agent_calls,
                report_draft,
            )
        series_list = row.get("series") or []
        if isinstance(series_list, str):
            series_list = json.loads(series_list)
        from radion.agent.providers import load_catalog

        catalog = load_catalog(current)
        llm_ready = any(provider.models for provider in catalog.providers)
        ohif_available = bool(current.viewer_url) and not (
            current.desktop_root and current.viewer_url.rstrip("/") == "http://localhost:3000"
        )
        archive_export_enabled = bool(current.dicomweb_url) and not (
            current.desktop_root and current.dicomweb_url.rstrip("/") == "http://localhost:8810/dicom-web"
        )

        return templates.TemplateResponse(
            request,
            "study.html",
            {
                "study": _jsonable(row),
                "series_list": series_list,
                "ohif_available": ohif_available,
                "archive_export_enabled": archive_export_enabled,
                "runs": runs,
                "evidence": evidence,
                "agent_runs": [r.model_dump(mode="json") for r in agent_runs],
                "latest_agent_run": latest_agent_run.model_dump(mode="json")
                if latest_agent_run
                else None,
                "latest_checklist": latest_checklist,
                "initial_calls": initial_calls,
                "reviews": [_jsonable(r) for r in report_draft["reviews"]],
                "report_draft": _jsonable(report_draft),
                "default_exam_type": default_exam_type(row),
                "calculators": calc.list_calculators(),
                "llm_ready": llm_ready,
                "llm_model": current.llm_model or "not configured",
                "viewer_url": current.viewer_url,
                "orthanc_url": current.orthanc_url,
            },
        )

    @app.get("/runs/{run_id}/replay", response_class=HTMLResponse, dependencies=console)
    def replay_page(request: Request, run_id: str) -> HTMLResponse:
        from radion.api.reading_room import lookup_any_ledger_run

        current = settings()
        ledger_run, calls = lookup_any_ledger_run(current, state["store"], run_id)
        if ledger_run is None:
            raise HTTPException(status_code=404, detail="unknown run")
        # Enforce data-class privacy on replay links (READING-ROOM.md §Replay).
        if ledger_run.study_uid:
            study_row = state["store"].get_study(ledger_run.study_uid)
            if (
                study_row
                and study_row.get("data_class") != "public"
                and not current.mcp_allow_restricted
                and not current.console_credentials
            ):
                # Local console user may still view restricted runs on loopback,
                # showing zero patient attributes; flag the data class visibly.
                data_class = str(study_row.get("data_class") or "restricted")
            else:
                data_class = str((study_row or {}).get("data_class") or "public")
        else:
            data_class = "public"
        reviews = [_jsonable(r) for r in state["store"].list_reviews(run_id=run_id)]
        return templates.TemplateResponse(
            request,
            "replay.html",
            {
                "ledger_run": ledger_run.model_dump(mode="json"),
                "calls": calls,
                "reviews": reviews,
                "data_class": data_class,
                "viewer_url": current.viewer_url,
            },
        )

    @app.get("/scorecard", response_class=HTMLResponse, dependencies=console)
    def scorecard_page(
        request: Request,
        pack: str | None = None,
        skill: str | None = None,
        modality: str | None = None,
        mode: str | None = None,
    ) -> HTMLResponse:
        from radion.api.reading_room import build_scorecard_data

        data = build_scorecard_data(
            settings(),
            state["store"],
            pack_filter=pack,
            skill_filter=skill,
            modality_filter=modality,
            mode_filter=mode,
        )
        return templates.TemplateResponse(
            request,
            "scorecard.html",
            {
                **data,
                "filters": {
                    "pack": pack or "",
                    "skill": skill or "",
                    "modality": modality or "",
                    "mode": mode or "",
                },
            },
        )

    @app.get("/connect", response_class=HTMLResponse, dependencies=console)
    def connect_page(request: Request) -> HTMLResponse:
        from radion.mcp.toolsets import ToolsetState

        current = settings()
        toolsets = ToolsetState.from_setting(current.mcp_toolsets).rows()
        return templates.TemplateResponse(
            request,
            "connect.html",
            {
                "settings": current,
                "toolsets": toolsets,
                "mcp_http_url": f"http://127.0.0.1:{current.mcp_port}/mcp",
                "llm_ready": bool(current.llm_model and current.llm_base_url),
            },
        )

    @app.get("/runs/{bundle_id}", response_class=HTMLResponse, dependencies=console)
    def run_page(request: Request, bundle_id: str) -> HTMLResponse:
        current = settings()
        row = state["store"].get_run(bundle_id)
        if row is None:
            from radion.api.reading_room import lookup_any_ledger_run

            ledger_run, _ = lookup_any_ledger_run(current, state["store"], bundle_id)
            if ledger_run is not None:
                return replay_page(request, bundle_id)
            raise HTTPException(status_code=404, detail="unknown run")
        return templates.TemplateResponse(
            request,
            "run.html",
            {
                "run": row,
                "evidence": row["evidence"],
                "report": row["report"],
                "metrics": row["metrics"],
                "viewer_url": current.viewer_url,
                "orthanc_url": current.orthanc_url,
            },
        )

    @app.get(
        "/runs/{bundle_id}/findings/{finding_id}",
        response_class=HTMLResponse,
        dependencies=console,
    )
    def trace_page(request: Request, bundle_id: str, finding_id: str) -> HTMLResponse:
        from radion.domain.evidence import EvidenceBundle

        current = settings()
        row = state["store"].get_run(bundle_id)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown run")
        bundle = EvidenceBundle.model_validate(row["evidence"])
        try:
            finding = bundle.finding(finding_id)
            trace = bundle.trace(finding_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown finding") from exc

        primary = (
            bundle.observation(finding.primary_observation_id)
            if finding.primary_observation_id
            else None
        )
        preview = None
        if primary is not None and primary.geometry is not None and primary.geometry.instances:
            instance = primary.geometry.instances[len(primary.geometry.instances) // 2]
            preview = (
                f"/studies/{bundle.study.study_uid}/preview"
                f"?series_uid={instance.series_uid}&instance_uid={instance.sop_instance_uid}"
            )
        return templates.TemplateResponse(
            request,
            "trace.html",
            {
                "run": row,
                "bundle": bundle,
                "finding": finding,
                "trace": trace,
                "primary": primary,
                "preview": preview,
                "viewer_url": current.viewer_url,
                "orthanc_url": current.orthanc_url,
            },
        )

    return app


def _jsonable(row: dict) -> dict:
    """Postgres JSONB comes back as dict already; timestamps need conversion."""
    out = {}
    for key, value in row.items():
        if isinstance(value, datetime):
            out[key] = value.isoformat()
        else:
            out[key] = value
    return out


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "radion.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


app = create_app()
