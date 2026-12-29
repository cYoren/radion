"""Command line interface.

The CLI is the shortest path from "I have a DICOM folder" to "I have evidence,
a SEG and a report", which makes it the right place to demonstrate the pipeline
without any infrastructure beyond Postgres.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from radion.config import PIPELINE_VERSION, PLATFORM_VERSION, get_settings, reset_settings_cache


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def cmd_init_db(args: argparse.Namespace) -> int:
    from radion.storage.db import Store

    store = Store(get_settings().database_url)
    store.migrate()
    print(f"schema ready at {get_settings().database_url.split('@')[-1]}")
    return 0


def cmd_phantom(args: argparse.Namespace) -> int:
    from radion.synthetic.phantom import generate

    truth = generate(args.out, variant=args.variant, seed=args.seed)
    print(truth.study_uid)
    print(
        f"wrote {args.variant} phantom to {args.out} ({truth.slices} slices, {len(truth.nodules)} nodules)"
    )
    for nodule in truth.nodules:
        print(
            f"  nodule {nodule.id}: {nodule.equivalent_diameter_mm:.1f} mm at {nodule.center_mm} HU {nodule.hu}"
        )
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from radion.dicom.ingest import load_study
    from radion.pipeline.orchestrator import build_study_context
    from radion.service import analyse_and_persist, open_source
    from radion.storage.db import Store

    settings = get_settings()
    store = Store(settings.database_url)
    store.migrate()
    source = open_source("directory", args.dir, settings)
    study = load_study(source)
    context = build_study_context(study)
    store.upsert_study(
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
    print(f"study {context.study_uid}")
    print(
        f"  {context.classification.modality.value} {context.classification.body_region.value} "
        f"(confidence {context.classification.region_confidence:.2f})"
    )
    for series in context.meta.series:
        print(
            f"  series {series.series_number}: {series.description} "
            f"({series.num_instances} img, {series.effective_slice_spacing_mm or '?'} mm)"
        )
    for warning in study.warnings:
        print(f"  ! {warning}")

    if args.analyse:
        persisted = analyse_and_persist(source, settings=settings, store=store, stow=args.stow)
        # The study uid on its own line first, so a script can find it without
    # parsing the report: every smoke test and every harness needs it.
    print(f"study {persisted.result.bundle.study.study_uid}")
    _print_analysis(persisted.result, settings.viewer_url, persisted.exported_series)
    return 0


def cmd_analyse(args: argparse.Namespace) -> int:
    from radion.service import analyse_and_persist, open_source

    settings = get_settings()
    if args.dir:
        source = open_source("directory", args.dir, settings)
    elif args.study_uid:
        source = open_source("dicomweb", args.study_uid, settings)
    else:
        print("provide --dir or --study-uid", file=sys.stderr)
        return 2

    persisted = analyse_and_persist(
        source,
        settings=settings,
        clinical_task=args.task,
        export=not args.no_export,
        stow=args.stow,
    )
    # The study uid on its own line first, so a script can find it without
    # parsing the report: every smoke test and every harness needs it.
    print(f"study {persisted.result.bundle.study.study_uid}")
    _print_analysis(persisted.result, settings.viewer_url, persisted.exported_series)
    if args.json:
        print(json.dumps(persisted.result.bundle.model_dump(mode="json"), indent=2, default=str))
    return _print_outcome(persisted)


def _print_outcome(persisted) -> int:
    """Say how the analysis ended; exit non-zero when no tool produced a result."""
    if persisted.outcome != "done":
        print(f"outcome: {persisted.outcome}", file=sys.stderr)
        for problem in persisted.problems:
            print(f"  ! {problem}", file=sys.stderr)
    for note in getattr(persisted, "notes", None) or ():
        print(f"  note: {note}", file=sys.stderr)
    return 1 if persisted.outcome == "failed" else 0


def _print_analysis(result, viewer_url: str, exported: list[str]) -> None:
    bundle = result.bundle
    report = bundle.report
    print()
    print("=" * 78)
    print(f"PRELIMINARY REPORT  {bundle.bundle_id}   pipeline {bundle.pipeline_version}")
    print("=" * 78)
    if report is not None:
        for line in report.impression:
            print(f"  {line}")
        print()
        for section in report.sections:
            print(f"-- {section.title}")
            for item in section.items:
                print(f"   {item.text}")
        print()
    print(f"-- Findings ({len(bundle.findings)}), conflicts ({len(bundle.conflicts)})")
    for finding in bundle.findings:
        print(f"   [{finding.grade.value}] {finding.summary}")
    for conflict in bundle.conflicts:
        print(f"   ! {conflict.kind.value}: {conflict.description}")
    m = bundle.metrics
    print()
    print(
        f"-- Compute: {m.total_wall_time_s}s wall, {m.gpu_seconds}s GPU, "
        f"${m.estimated_cost_usd:.5f}, {m.evidence_artifacts_bytes / 1024 / 1024:.1f} MB artifacts"
    )
    print(f"-- Tools run: {', '.join(m.tools_selected) or 'none'}")
    if m.tools_skipped:
        print(f"-- Tools not run: {', '.join(m.tools_skipped)}")
    if exported:
        print(f"-- Stored to archive: {len(exported)} series (SEG/SR)")
    print(f"-- Report: {PLATFORM_VERSION} / {PIPELINE_VERSION}")
    print(f"-- Viewer: {viewer_url}/viewer?StudyInstanceUIDs={bundle.study.study_uid}")
    print()


def cmd_report(args: argparse.Namespace) -> int:
    from radion.storage.db import Store

    store = Store(get_settings().database_url)
    row = store.get_run(args.bundle_id)
    if row is None:
        print(f"no run {args.bundle_id}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(
            json.dumps({"report": row["report"], "metrics": row["metrics"]}, indent=2, default=str)
        )
        return 0
    report = row["report"]
    if not report:
        print("run has no report", file=sys.stderr)
        return 1
    for line in report["impression"]:
        print(line)
    print()
    for section in report["sections"]:
        print(f"## {section['title']}")
        for item in section["items"]:
            print(f"  - {item['text']}")
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    from radion.tools.registry import get_registry

    registry = get_registry()
    for entry in registry.all():
        m = entry.manifest
        print(
            f"{m.id}@{m.version}  [{m.maturity.value}]  licence {m.code_license}"
            f"{' / weights ' + m.weights_license if m.weights_license else ''}"
        )
        print(f"   {m.description}")
        print(
            f"   resources: gpu={m.resources.needs_gpu} vram={m.resources.min_vram_gb}GB "
            f"ram={m.resources.min_ram_gb}GB est={m.resources.estimated_seconds}s"
        )
    for path, error in registry.failures().items():
        print(f"! failed to load {path}: {error}")
    return 0


# ---------------------------------------------------------------------------
# plugin conformance ("radion plugin test")
# ---------------------------------------------------------------------------


def _conformance_study(directory: str | None):
    """The study the suite runs against: the given directory, or a phantom.

    Generating the phantom keeps `radion plugin test` a one-command check for a
    third party who has no exams on disk; passing `--dir` lets them test against
    their own study instead.
    """
    from radion.tools.conformance import study_context_from_directory

    if directory:
        return study_context_from_directory(directory)

    import tempfile
    from pathlib import Path

    from radion.synthetic.phantom import generate

    with tempfile.TemporaryDirectory(prefix="radion-conformance-") as tmp:
        generate(Path(tmp), variant="nodules", seed=20261025)
        return study_context_from_directory(tmp)


def cmd_plugin_test(args: argparse.Namespace) -> int:
    from radion.tools import conformance
    from radion.tools.registry import get_registry

    findings: list[conformance.Finding] = []
    targets: list[tuple[str, type]] = []

    if args.adapters:
        for spec in args.adapters:
            try:
                targets.append((spec, conformance.load_adapter(spec)))
            except conformance.ConformanceError as exc:
                findings.append(conformance.Finding(spec, "plugin.import", False, str(exc)))
    else:
        registry = get_registry()
        targets = [(entry.manifest.adapter, entry.adapter_cls) for entry in registry.all()]
        for spec, error in registry.failures().items():
            findings.append(conformance.Finding(spec, "plugin.import", False, error))

    if targets:
        try:
            study_context, tool_ctx = _conformance_study(args.dir)
            for _, adapter_cls in targets:
                findings.extend(conformance.run_conformance(adapter_cls, study_context, tool_ctx))
        except conformance.ConformanceError as exc:
            findings.append(conformance.Finding("conformance", "study.context", False, str(exc)))
        except Exception as exc:  # noqa: BLE001 - name it instead of printing a traceback
            findings.append(
                conformance.Finding("conformance", "study.context", False, f"{type(exc).__name__}: {exc}")
            )

    print(conformance.format_findings(findings))
    return 0 if not any(not finding.ok for finding in findings) else 1


def add_plugin_parser(sub) -> None:
    parser = sub.add_parser(
        "plugin",
        help="list, install, remove and test tool plugins (an unpacked wheel; no pip)",
    )
    actions = parser.add_subparsers(dest="plugin_command", required=True)

    listing = actions.add_parser(
        "list", help="registered tools with their licences, maturity, health and origin"
    )
    listing.set_defaults(func=cmd_plugin)
    add = actions.add_parser(
        "add", help="unpack a wheel, or every wheel in a build directory, into the plugins folder"
    )
    add.add_argument("source", help="a .whl file, or a directory containing wheels")
    add.set_defaults(func=cmd_plugin)
    drop = actions.add_parser("remove", help="delete an installed plugin's folder")
    drop.add_argument("name", help="distribution name, e.g. radion-tool-laa910")
    drop.set_defaults(func=cmd_plugin)

    test = actions.add_parser(
        "test",
        help="run the adapter conformance suite (no argument: every registered tool)",
    )
    test.add_argument(
        "adapters",
        nargs="*",
        metavar="module:Class",
        help="adapter classes to test, e.g. my_package.adapter:MyAdapter",
    )
    test.add_argument(
        "--dir",
        default=None,
        help="study directory to test against (default: a generated chest-CT phantom)",
    )
    test.set_defaults(func=cmd_plugin_test)


def cmd_plugin(args: argparse.Namespace) -> int:
    """List, install and remove tool plugins. A wheel, no pip, no new dependency.

    ``radion plugin test`` is ``cmd_plugin_test``: same subparser, different verb.
    """
    from radion.tools.install import (
        PluginError,
        add_source,
        list_installed,
        plugins_dir_for,
        remove,
    )
    from radion.tools.registry import get_registry

    settings = get_settings()
    root = plugins_dir_for(settings)
    action = args.plugin_command

    if action == "list":
        registry = get_registry(reload=True)
        health = {report.tool_id: report for report in registry.health()}
        print(f"plugins folder: {root}")
        for entry in registry.all():
            manifest = entry.manifest
            report = health.get(manifest.id)
            status = report.status.value if report else "unknown"
            detail = f" ({report.detail})" if report and report.detail else ""
            print(
                f"{manifest.id}@{manifest.version}  [{manifest.maturity.value}]  "
                f"{status}{detail}"
            )
            print(
                f"   licences: code {manifest.code_license} / "
                f"weights {manifest.weights_license or 'not declared'}"
            )
            print(f"   origin: {entry.origin}")
        installed = list_installed(root)
        for plugin in installed:
            print(f"+ {plugin.label}  {plugin.path}  ({', '.join(plugin.entry_points)})")
        for path, error in registry.failures().items():
            print(f"! failed to load {path}: {error}")
        return 0

    if action == "add":
        try:
            added = add_source(args.source, root)
        except PluginError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        for plugin in added:
            print(f"installed {plugin.label} -> {plugin.path}")
            print(f"   entry points: {', '.join(plugin.entry_points)}")
        print(f"restart radion to load it from {root}")
        return 0

    if action == "remove":
        try:
            path = remove(args.name, root)
        except PluginError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        print(f"removed {path}")
        return 0

    print(f"unknown plugin command {action!r}", file=sys.stderr)
    return 2


def cmd_serve(args: argparse.Namespace) -> int:
    import atexit

    import uvicorn

    if args.host:
        # The app checks the Host header against the configured host, so it has
        # to see the one from the command line.
        os.environ["RADION_HOST"] = args.host
        reset_settings_cache()
    settings = get_settings()
    if getattr(args, "with_worker", False):
        # One command for a workstation install: the console, the reading room and
        # the analysis of whatever is dropped on the worklist.
        from radion.worker import ask_stop, start_background_worker

        worker_thread = start_background_worker()
        atexit.register(ask_stop)
        atexit.register(worker_thread.join, 15)
    uvicorn.run(
        "radion.api.app:create_app",
        factory=True,
        host=settings.host,
        port=args.port or settings.port,
        log_level="info",
    )
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from radion.worker import request_stop, run_worker

    if args.stop:
        path = request_stop(get_settings())
        print(f"stop requested; the worker exits after its current job ({path})")
        return 0
    run_worker(once=args.once)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from radion.doctor import format_checks, run_doctor

    code, checks = run_doctor()
    print(format_checks(checks))
    return code


def cmd_desktop(args: argparse.Namespace) -> int:
    from radion.desktop import main as desktop_main

    return desktop_main(args.desktop_args)


def cmd_verify(args: argparse.Namespace) -> int:
    from radion.domain.codes import registry_keys, unverified_concepts
    from radion.storage.artifacts import ArtifactStore

    keys = registry_keys()
    unverified = unverified_concepts()
    print(f"concepts: {len(keys)} registered, {len(unverified)} unverified")
    if unverified:
        print(f"  unverified: {unverified}")

    settings = get_settings()
    artifacts = ArtifactStore(settings.artifacts_dir)
    print(f"artifacts: {artifacts.usage_bytes() / 1024 / 1024:.1f} MB at {settings.artifacts_dir}")

    from radion.tools.registry import get_registry

    registry = get_registry()
    print(f"tools: {len(registry)} registered")
    for report in registry.health():
        print(f"  {report.tool_id}: {report.status.value} ({report.detail})")
    failures = registry.failures()
    if failures:
        print(f"tool load failures: {failures}")
        return 1
    if unverified:
        return 1
    print("ok")
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    from radion.storage.db import JobQueue, Store

    settings = get_settings()
    store = Store(settings.database_url)
    print(json.dumps({"queue": JobQueue(store).stats()}, indent=2))
    return 0


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    """``1 finding`` / ``2 findings``, so a one-study export does not read badly."""
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def cmd_export(args: argparse.Namespace) -> int:
    """Batch export: one CSV row (or one JSON finding) per finding."""
    from radion.export.batch import BatchExportError, export_batch
    from radion.storage.db import Store

    uids = [uid.strip() for uid in (args.uids or "").split(",") if uid.strip()]
    if args.uids_file:
        try:
            uids += _read_uids(Path(args.uids_file))
        except OSError as exc:
            print(f"cannot read {args.uids_file}: {exc}", file=sys.stderr)
            return 2

    store = Store(get_settings().database_url)
    try:
        summary = export_batch(
            args.out,
            store=store,
            # An explicit list is the filter; --limit only applies to the worklist,
            # so 50 "the 50 I selected" and 50 "the newest on the worklist" cannot
            # silently disagree.
            uids=uids or None,
            limit=None if uids else args.limit,
            fmt=args.format,
            bom=args.bom,
        )
    except BatchExportError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(
        f"{_plural(summary['findings'], 'finding')} from "
        f"{_plural(summary['studies'], 'study', 'studies')} -> "
        f"{summary['path']} ({summary['format']})"
    )
    if summary["studies_without_analysis"]:
        without = summary["studies_without_analysis"]
        print(f"  {_plural(without, 'study', 'studies')} had no analysis")
    return 0


def _read_uids(path: Path) -> list[str]:
    """Study uids from a file: one per line, blank lines and # comments ignored."""
    uids: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            uids.append(entry)
    return uids


def cmd_import_image(args: argparse.Namespace) -> int:
    from radion.dicom.import_image import write_projection_dicom

    source = Path(args.file)
    if not source.exists():
        print(f"no such file: {source}", file=sys.stderr)
        return 2
    try:
        study_uid = write_projection_dicom(
            source,
            Path(args.out),
            body_part=args.body_part,
            view=args.view,
            description=args.description,
        )
    except (ValueError, OSError) as exc:
        print(f"cannot import {source}: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out} (study {study_uid})")
    print(
        f"assumed: {args.body_part} / {args.view}; no identifiers, no physical "
        "pixel spacing. Analyse it with: radion analyse --dir " + args.out
    )
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    from radion.harness.render import ViewRequest, render
    from radion.harness.target import load_target
    from radion.service import open_source

    settings = get_settings()
    if args.dir:
        source = open_source("directory", args.dir, settings)
    elif args.study_uid:
        source = open_source("dicomweb", args.study_uid, settings)
    else:
        print("provide --dir or --study-uid", file=sys.stderr)
        return 2

    target = load_target(source, series_uid=args.series)
    request = ViewRequest(
        slice_index=args.slice,
        window=args.window,
        center_mm=tuple(args.center_mm) if args.center_mm else None,
        size_mm=tuple(args.size_mm) if args.size_mm else None,
        out_size=args.size,
    )
    out_dir = settings.work_dir / "views"
    descriptor = render(target, request, out_dir)
    path = out_dir / descriptor.artifact
    if args.out:
        import shutil

        shutil.copyfile(path, args.out)
        path = Path(args.out)
    print(
        f"wrote {path} ({descriptor.width_px}x{descriptor.height_px}, "
        f"slice {descriptor.slice_index}, window {descriptor.window.get('preset', descriptor.window.get('mode'))})"
    )
    print(f"  {descriptor.view_id}  bbox_mm={descriptor.bbox_mm}")
    if args.json:
        print(json.dumps(descriptor.model_dump(mode="json"), indent=2))
    return 0


def cmd_agent(args: argparse.Namespace) -> int:
    from radion.agent import run_scripted
    from radion.harness.evidence import latest_evidence
    from radion.harness.target import load_target
    from radion.service import open_source
    from radion.storage.artifacts import ArtifactStore
    from radion.storage.db import Store

    settings = get_settings()
    if args.dir:
        source = open_source("directory", args.dir, settings)
    elif args.study_uid:
        source = open_source("dicomweb", args.study_uid, settings)
    else:
        print("provide --dir or --study-uid", file=sys.stderr)
        return 2

    target = load_target(source)
    try:
        evidence = latest_evidence(Store(settings.database_url), target.study.study_uid)
    except Exception as exc:  # noqa: BLE001 - the message is the point
        print(f"cannot read the evidence store: {exc}", file=sys.stderr)
        print("set RADION_DATABASE_URL, or run with the compose stack", file=sys.stderr)
        return 2
    if evidence is None:
        print(
            f"no analysis for {target.study.study_uid}; run `radion analyse` first",
            file=sys.stderr,
        )
        return 2

    report = run_scripted(
        target,
        evidence,
        artifacts=ArtifactStore(settings.artifacts_dir),
        views_dir=settings.work_dir / "views",
        max_claims=args.max_claims,
    )
    if report.impression:
        for line in report.impression:
            print(f"  {line}")
    else:
        print("no grounded claims", file=sys.stderr)
    for warning in report.warnings:
        print(f"note: {warning}", file=sys.stderr)
    print(
        f"policy {report.policy} · {report.budget['tool_calls']} tool calls · "
        f"{report.budget['wall_time_s']} s · {len(report.claims)} claim(s)"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    if args.json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run one harness protocol across studies through the durable session ledger."""
    from radion.agent.runner import create_study_run, execute_study_run
    from radion.bench.ledger import open_ledger
    from radion.mcp.session import HarnessSession
    from radion.storage.artifacts import ArtifactStore
    from radion.storage.db import Store

    study_uids = [item.strip() for item in (args.studies or "").split(",") if item.strip()]
    if args.studies_file:
        study_uids.extend(
            line.strip()
            for line in Path(args.studies_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not study_uids:
        print("provide --studies or --studies-file", file=sys.stderr)
        return 2
    if len(study_uids) > 500:
        print("at most 500 studies may be submitted at once", file=sys.stderr)
        return 2
    if args.agent == "runner" and not args.allow_spend:
        print("runner bulk execution requires --allow-spend", file=sys.stderr)
        return 2

    settings = get_settings()
    store = Store(settings.database_url)
    store.migrate()
    ledger = open_ledger(settings, store=store)
    session = HarnessSession(
        settings.model_copy(update={"mcp_allow_writes": True, "mcp_allow_restricted": True}),
        store=store,
        artifacts=ArtifactStore(settings.artifacts_dir),
    )
    results: list[dict] = []
    for study_uid in dict.fromkeys(study_uids):
        if store.get_study(study_uid) is None:
            results.append({"study_uid": study_uid, "status": "missing"})
            continue
        run = create_study_run(
            study_uid,
            agent=args.agent,
            request_text=args.request,
            model=args.model,
            provider=args.provider,
            protocol=args.protocol,
            settings=settings,
            store=store,
            ledger=ledger,
        )
        finished = execute_study_run(
            run,
            agent=args.agent,
            model=args.model,
            provider=args.provider,
            settings=settings,
            store=store,
            ledger=ledger,
            session=session,
            step_pause_s=0.0,
        )
        results.append(
            {
                "study_uid": study_uid,
                "session_id": finished.run_id,
                "status": finished.status,
                "cost": finished.cost,
                "note": finished.note,
            }
        )
    total_cost = {
        key: sum(float(item.get("cost", {}).get(key, 0.0)) for item in results)
        for key in ("calls", "images", "tokens", "seconds")
    }
    print(json.dumps({"runs": results, "total": len(results), "cost": total_cost}, indent=2))
    return 0 if all(item.get("status") == "answered" for item in results) else 1


def cmd_mcp(args: argparse.Namespace) -> int:
    from radion.mcp.server import run_mcp, run_public

    transport = "streamable-http" if args.transport == "http" else args.transport
    if getattr(args, "public", False):
        # Public packs only, writes off: the surface a hosted endpoint offers.
        return run_public(transport, host=args.host, port=args.port)
    return run_mcp(transport, host=args.host, port=args.port)


def cmd_inbox(args: argparse.Namespace) -> int:
    """`radion inbox scan`: import whatever is sitting in the inbox, once."""
    from radion.inbox import InboxWatcher
    from radion.storage.db import Store

    settings = get_settings()
    store = Store(settings.database_url)
    store.migrate()
    watcher = InboxWatcher(store, settings, settle_s=0.0 if args.no_settle else None)
    outcome = watcher.scan_once()

    if args.json:
        print(
            json.dumps(
                {
                    "inbox": str(settings.inbox_dir),
                    "entries_seen": outcome.entries_seen,
                    "studies_imported": outcome.studies_imported,
                    "jobs_queued": outcome.jobs_queued,
                    "already_known": outcome.already_known,
                    "moved": outcome.moved,
                    "settling": outcome.settling,
                    "rejected": [{"entry": n, "reason": r} for n, r in outcome.rejected],
                },
                indent=2,
            )
        )
        return 0

    print(
        f"inbox {settings.inbox_dir}: {_plural(outcome.entries_seen, 'entry', 'entries')}, "
        f"{_plural(len(outcome.studies_imported), 'new study', 'new studies')}, "
        f"{_plural(len(outcome.jobs_queued), 'job')} queued"
    )
    for study_uid in outcome.studies_imported:
        print(f"  imported {study_uid}")
    for study_uid in outcome.already_known:
        print(f"  known    {study_uid} (already registered, not queued again)")
    for name, reason in outcome.rejected:
        print(f"  ! {name}: {reason} (left in place)")
    if outcome.settling:
        print(
            f"  {_plural(len(outcome.settling), 'entry', 'entries')} still being written; "
            f"scan again in "
            f"{settings.inbox_settle_s:.0f}s, or now with --no-settle"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radion", description="Local-first evidence-first radiology AI"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--version", action="version", version=f"radion {PLATFORM_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init-db", help="create the database schema")
    p.set_defaults(func=cmd_init_db)

    p = sub.add_parser("phantom", help="generate a synthetic chest CT with ground truth")
    p.add_argument("--out", required=True)
    p.add_argument("--variant", default="nodules", choices=["nodules", "healthy", "emphysema"])
    p.add_argument("--seed", type=int, default=20261025)
    p.set_defaults(func=cmd_phantom)

    p = sub.add_parser("ingest", help="register a DICOM directory as a study")
    p.add_argument("--dir", required=True)
    p.add_argument("--analyse", action="store_true")
    p.add_argument("--stow", action="store_true", help="push SEG/SR back to the archive")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser(
        "import-image",
        help="wrap a PNG/JPEG as a DX DICOM so a radiograph can be trialled",
    )
    p.add_argument("--file", required=True, help="PNG, JPEG or TIFF image")
    p.add_argument("--out", required=True, help="directory to write the DICOM into")
    p.add_argument("--body-part", default="CHEST")
    p.add_argument(
        "--view",
        default="PA",
        help="DICOM ViewPosition to assume, such as PA, AP, LL or RL",
    )
    p.add_argument("--description", default=None)
    p.set_defaults(func=cmd_import_image)

    p = sub.add_parser("analyse", help="run the full pipeline on a study")
    p.add_argument("--dir")
    p.add_argument("--study-uid")
    p.add_argument("--task", default=None, help="clinical task hint for routing")
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--stow", action="store_true")
    p.add_argument("--json", action="store_true", help="dump the evidence bundle")
    p.set_defaults(func=cmd_analyse)

    p = sub.add_parser(
        "view",
        help="render a PNG view for an agent, with the patient-space mapping",
    )
    p.add_argument("--dir")
    p.add_argument("--study-uid")
    p.add_argument("--series", default=None)
    p.add_argument("--slice", type=int, default=None, help="0-based slice index")
    p.add_argument(
        "--window",
        default="auto",
        help="auto | lung | soft_tissue | mediastinum | bone | brain | center:width",
    )
    p.add_argument("--center-mm", type=float, nargs=3, default=None)
    p.add_argument("--size-mm", type=float, nargs=2, default=None, help="crop width,height")
    p.add_argument("--size", type=int, default=512, help="max output dimension in px")
    p.add_argument("--out", default=None, help="copy the PNG here")
    p.add_argument("--json", action="store_true", help="print the full view descriptor")
    p.set_defaults(func=cmd_view)

    p = sub.add_parser(
        "agent",
        help="run the scripted harness policy: crop, measure, propose a grounded claim",
    )
    p.add_argument("--dir")
    p.add_argument("--study-uid")
    p.add_argument("--max-claims", type=int, default=6)
    p.add_argument("--out", default=None, help="write the agent report JSON here")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("run", help="run a harness agent across one or more studies")
    p.add_argument("--studies", help="comma-separated study UIDs")
    p.add_argument("--studies-file", help="text file with one study UID per line")
    p.add_argument("--agent", choices=["scripted", "runner"], default="scripted")
    p.add_argument("--protocol", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--provider", default=None)
    p.add_argument("--request", default="Full systematic read")
    p.add_argument("--allow-spend", action="store_true", help="confirm model-backed execution")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="print a stored report")
    p.add_argument("bundle_id")
    p.add_argument("--format", default="text", choices=["text", "json"])
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("tools", help="list registered tools")
    p.set_defaults(func=cmd_tools)

    p = sub.add_parser("serve", help="run the API and evidence console")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument(
        "--with-worker",
        action="store_true",
        help=(
            "also run the analysis worker in this process, so a study dropped on the "
            "worklist is analysed without a second terminal (a workstation install)"
        ),
    )
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("mcp", help="serve the agent harness over MCP")
    p.add_argument("--transport", default="stdio", choices=["stdio", "http", "sse"])
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument(
        "--public",
        action="store_true",
        help=(
            "public task packs only, writes off, restricted studies refused: the "
            "surface for a hosted endpoint an agent builder can try"
        ),
    )
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("worker", help="run the background analysis worker")
    p.add_argument("--once", action="store_true")
    p.add_argument(
        "--stop",
        action="store_true",
        help=(
            "ask a running worker to stop after its current job (a signal on POSIX, "
            "the only way in on Windows, where SIGTERM is never delivered)"
        ),
    )
    p.set_defaults(func=cmd_worker)

    p = sub.add_parser(
        "doctor",
        help="check this install: paths, codecs, database, ports, filesystem limits",
    )
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser(
        "desktop",
        help="workstation install: bundled Postgres, console, worker and browser in one launch",
        add_help=False,
    )
    p.add_argument("desktop_args", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_desktop)

    p = sub.add_parser("verify", help="self-check concepts, tools and storage")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("metrics", help="queue statistics")
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser(
        "export",
        help="export findings for many studies: one CSV row per finding, or JSON",
    )
    p.add_argument("--out", required=True, help="output file; .csv or .json picks the format")
    p.add_argument("--uids", default=None, help="comma-separated study uids")
    p.add_argument("--uids-file", default=None, help="file of study uids, one per line")
    p.add_argument(
        "--limit",
        type=int,
        default=50,
        help="studies from the worklist when no uids are given (default 50)",
    )
    p.add_argument(
        "--format",
        choices=["csv", "json"],
        default=None,
        help="force a format instead of taking it from the file extension",
    )
    p.add_argument(
        "--bom",
        action="store_true",
        help="write a UTF-8 BOM, which Excel needs to show accents correctly",
    )
    p.set_defaults(func=cmd_export)

    p = sub.add_parser(
        "inbox",
        help="batch import: watch the inbox folder, or import what is in it now",
    )
    inbox_sub = p.add_subparsers(dest="inbox_command", required=True)
    scan = inbox_sub.add_parser("scan", help="scan the inbox once and report what appeared")
    scan.add_argument(
        "--no-settle",
        action="store_true",
        help="import entries that are still being copied (skips the settle window)",
    )
    scan.add_argument("--json", action="store_true")
    scan.set_defaults(func=cmd_inbox)

    from radion.bench.cli import add_bench_parser

    add_plugin_parser(sub)
    add_bench_parser(sub)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
