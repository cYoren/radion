"""``radion bench``: the benchmark from the command line.

``docs/BENCH-SPEC.md`` section 8. Every subcommand is a thin wrapper over
:mod:`radion.bench`, so the CLI cannot do anything the MCP tools cannot.

    radion bench packs                               installed packs with digests
    radion bench build-phantom --out packs/phantom   the phantom as the first pack
    radion bench build-ct --source ... --out ...     a CT segmentation pack
    radion bench build-cxr --source ... --out ...    a radiograph pack
    radion bench build-all --data <dir>              every pack from a data root
    radion bench run --pack <id> --agent scripted|oracle
    radion bench report [--out docs/EVALUATION-AGENT.md]
    radion bench replay <run_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from radion.config import get_settings


def _service(*, packs_dir: str | None = None, private_dir: str | None = None):
    from radion.bench.service import open_service

    settings = get_settings()
    if packs_dir:
        settings = settings.model_copy(update={"bench_packs_dir": Path(packs_dir)})
    if private_dir:
        settings = settings.model_copy(update={"bench_private_dir": Path(private_dir)})
    return open_service(settings)


def cmd_packs(args: argparse.Namespace) -> int:
    from radion.bench.pack import default_pack_roots, list_packs

    settings = get_settings()
    if args.packs_dir:
        settings = settings.model_copy(update={"bench_packs_dir": Path(args.packs_dir)})
    roots = [Path(settings.bench_packs_dir)]
    rows = list_packs(roots or default_pack_roots(settings))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print(
            f"no packs under {settings.bench_packs_dir}. Build the phantom pack first:\n"
            "  radion bench build-phantom --out packs/phantom-chest-ct"
        )
        return 1
    for row in rows:
        if "error" in row:
            print(f"{row['pack_id']}: ERROR {row['error']}")
            continue
        print(
            f"{row['pack_id']}  v{row['version']}  {row['tasks']} tasks "
            f"({row['public']} public, {row['hidden']} hidden)  {row['digest'][:16]}"
        )
        print(f"  {row['title']}")
        print(f"  families: {', '.join(row['families'])}")
    return 0


def cmd_build_phantom(args: argparse.Namespace) -> int:
    from radion.bench.build_phantom import build_phantom_pack

    settings = get_settings()
    if args.packs_dir:
        settings = settings.model_copy(update={"bench_packs_dir": Path(args.packs_dir)})
    if args.private_dir:
        settings = settings.model_copy(update={"bench_private_dir": Path(args.private_dir)})
    built = build_phantom_pack(
        args.out,
        variant=args.variant,
        seed=args.seed,
        settings=settings,
        pack_id=args.pack_id,
        version=args.version,
    )
    print(json.dumps(built.summary(), indent=2))
    return 0


def cmd_build_ct(args: argparse.Namespace) -> int:
    from radion.bench.build_ct import build_ct_mask_pack

    settings = get_settings()
    if args.private_dir:
        settings = settings.model_copy(update={"bench_private_dir": Path(args.private_dir)})
    built = build_ct_mask_pack(
        args.source,
        args.out,
        settings=settings,
        pack_id=args.pack_id,
        version=args.version,
        limit=args.limit,
        licence=args.licence,
        dataset=args.dataset,
        source_url=args.source_url,
    )
    print(json.dumps(built.summary(), indent=2))
    return 0


def cmd_build_cxr(args: argparse.Namespace) -> int:
    from radion.bench.build_cxr import build_radiograph_mask_pack

    settings = get_settings()
    if args.private_dir:
        settings = settings.model_copy(update={"bench_private_dir": Path(args.private_dir)})
    built = build_radiograph_mask_pack(
        args.source,
        args.out,
        settings=settings,
        pack_id=args.pack_id,
        version=args.version,
        limit=args.limit,
        pixel_spacing_mm=args.pixel_spacing,
    )
    print(json.dumps(built.summary(), indent=2))
    return 0


def cmd_build_mr(args: argparse.Namespace) -> int:
    from radion.bench.build_mr import build_mr_mask_pack

    settings = get_settings()
    if args.private_dir:
        settings = settings.model_copy(update={"bench_private_dir": Path(args.private_dir)})
    built = build_mr_mask_pack(
        args.source,
        args.out,
        settings=settings,
        pack_id=args.pack_id,
        version=args.version,
        limit=args.limit,
    )
    print(json.dumps(built.summary(), indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from radion.bench.subjects import (
        SpendRefused,
        get_subject,
        label_of,
        run_subject,
        show_estimate,
    )

    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    if not service.packs:
        print("no packs installed; run 'radion bench packs'", file=sys.stderr)
        return 1
    pack_id = args.pack or next(iter(service.packs))
    try:
        subject = get_subject(args.agent)
        if args.estimate_cost:
            print(json.dumps(show_estimate(service, subject, service.pack(pack_id), condition=args.condition), indent=2))
            return 0
        out = run_subject(
            service, subject, pack_id=pack_id, mode=args.mode, allow_spend=args.allow_spend,
            condition=args.condition,
        )
    except SpendRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    if out["dry_run"]:
        print(
            f"dry run: {subject.name} on {pack_id} would cost up to "
            f"{out['estimate']['usd_upper_bound']}; nothing was called. Run --estimate-cost, "
            "then add --allow-spend.",
            file=sys.stderr,
        )
        print(json.dumps(out["estimate"], indent=2))
        return 0
    results = out["results"]
    answered = sum(1 for result in results if result.answered)
    errors: dict[str, int] = {}
    for result in results:
        if not result.answered:
            key = (result.error or "unknown")[:70]
            errors[key] = errors.get(key, 0) + 1
    print(
        f"{args.agent} on {pack_id} [{args.mode}]: {answered}/{len(results)} answered",
        file=sys.stderr,
    )
    for message, count in sorted(errors.items(), key=lambda item: -item[1]):
        print(f"  {count} x {message}", file=sys.stderr)
    label = label_of(subject)
    if subject.paid and args.condition == "alone":
        label += "@alone"
    rows = service.scorecard(agent_label=label, pack_id=pack_id)
    if args.json:
        print(json.dumps({"results": [r.__dict__ for r in results], "scorecard": rows}, indent=2, default=str))
        return 0
    for row in rows:
        if row["skill"] == "measure":
            print(
                f"{row['family']:32s} {row['mode']:8s} n={row['tasks']:2d} "
                f"within={row.get('within_rate')} mae={row.get('mean_abs_error')}"
            )
        elif row["skill"] == "locate":
            print(
                f"{row['family']:32s} {row['mode']:8s} n={row['tasks']:2d} "
                f"hit={row.get('hit_rate')}"
            )
    return 0


def cmd_subjects(args: argparse.Namespace) -> int:
    from radion.bench.subjects import REGISTRY

    for subject in REGISTRY.values():
        print(f"{subject.name:30s} {subject.kind:9s} {'PAID' if subject.paid else 'free':5s} {subject.description}")
    return 0


def cmd_uplift(args: argparse.Namespace) -> int:
    """Run the three free stand-ins on one pack and print the uplift."""
    from radion.bench.results import build_results
    from radion.bench.subjects import get_subject, run_subject

    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    pack_id = args.pack or next(iter(service.packs))
    for name in ("standin-eyeball", "standin-operator", "oracle"):
        run_subject(service, get_subject(name), pack_id=pack_id, mode=args.mode)
    data = build_results(service, pack_id=pack_id)
    print(json.dumps(data["uplift"], indent=2))
    return 0


def cmd_calibration(args: argparse.Namespace) -> int:
    """Run the free stand-ins on one pack; print how the A-D grade tracks correctness."""
    from radion.bench.results import build_results
    from radion.bench.subjects import get_subject, run_subject

    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    pack_id = args.pack or next(iter(service.packs))
    for name in ("standin-eyeball", "standin-operator", "standin-crosscheck", "oracle"):
        run_subject(service, get_subject(name), pack_id=pack_id, mode=args.mode)
    data = build_results(service, pack_id=pack_id, mode=args.mode)  # one mode: never mix hints and no_hints
    print(json.dumps({"mode": args.mode, "pooled": data["calibration"], "subjects": {
        r["label"]: r["calibration"] for r in data["subjects"]}}, indent=2))
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    from radion.bench.results import build_results

    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    payload = json.dumps(build_results(service, pack_id=args.pack), indent=2, default=str)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(payload)
    return 0


def cmd_site(args: argparse.Namespace) -> int:
    from radion.bench.site import write_site

    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    print(f"wrote {write_site(service, args.out, pack_id=args.pack)}")
    return 0


def cmd_scorecard(args: argparse.Namespace) -> int:
    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    rows = service.scorecard(
        agent_label=args.agent, pack_id=args.pack, include_hidden_rows=False
    )
    print(json.dumps(rows, indent=2, default=str))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from radion.bench.report import write_report

    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    rows = service.scorecard(pack_id=args.pack)
    packs = service.pack_rows()
    path = write_report(args.out, rows, packs)
    print(f"wrote {path} ({len(rows)} scorecard rows)")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from radion.bench.replay import ReplayError

    service = _service(packs_dir=args.packs_dir, private_dir=args.private_dir)
    try:
        result = service.replay(args.run_id)
    except ReplayError as exc:
        print(f"cannot replay: {exc}", file=sys.stderr)
        return 1
    payload = json.dumps(result, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(payload)
    return 0 if not result["differed"] else 1


def cmd_install(args: argparse.Namespace) -> int:
    from radion.bench.pack import install_pack

    target = install_pack(args.source)
    print(f"installed {target}")
    return 0


def add_bench_parser(sub) -> None:  # noqa: ANN001
    bench = sub.add_parser("bench", help="the agent benchmark: packs, runs, scorecard")
    bench_sub = bench.add_subparsers(dest="bench_command", required=True)

    def common(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--packs-dir", default=None, help="where packs are installed")
        parser.add_argument(
            "--private-dir", default=None, help="the private root holding answers and masks"
        )

    p = bench_sub.add_parser("packs", help="list installed packs with their digests")
    p.add_argument("--json", action="store_true")
    p.add_argument("--packs-dir", default=None)
    p.set_defaults(func=cmd_packs)

    p = bench_sub.add_parser("build-phantom", help="the phantom as the first task pack")
    p.add_argument("--out", required=True)
    p.add_argument("--variant", default="nodules", choices=["nodules", "healthy", "emphysema"])
    p.add_argument("--seed", type=int, default=20261025)
    p.add_argument("--pack-id", default="phantom-chest-ct")
    p.add_argument("--version", default="1.0.0")
    common(p)
    p.set_defaults(func=cmd_build_phantom)

    p = bench_sub.add_parser("build-ct", help="a CT segmentation pack from a public dataset")
    p.add_argument("--source", required=True, help="dataset root (MSD Task09_Spleen layout)")
    p.add_argument("--out", required=True)
    p.add_argument("--pack-id", default="ct-organ-msd")
    p.add_argument("--version", default="1.0.0")
    p.add_argument("--limit", type=int, default=0, help="how many cases; 0 = all")
    p.add_argument("--licence", default="CC-BY-SA-4.0")
    p.add_argument("--dataset", default="Medical Segmentation Decathlon Task09 (Spleen)")
    p.add_argument("--source-url", default="http://medicaldecathlon.com/")
    common(p)
    p.set_defaults(func=cmd_build_ct)

    p = bench_sub.add_parser("build-cxr", help="a chest radiograph pack from a public set")
    p.add_argument("--source", required=True, help="SCR/JSRT layout: jpg/ and masks/")
    p.add_argument("--out", required=True)
    p.add_argument("--pack-id", default="cxr-scr")
    p.add_argument("--version", default="1.0.0")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--pixel-spacing",
        type=float,
        default=None,
        help="mm per pixel, when the source does not record it (SCR: 0.171 for the 1024 grid)",
    )
    common(p)
    p.set_defaults(func=cmd_build_cxr)

    p = bench_sub.add_parser("build-mr", help="an MR pack from a public dataset")
    p.add_argument("--source", required=True, help="MSD Task04_Hippocampus layout")
    p.add_argument("--out", required=True)
    p.add_argument("--pack-id", default="mr-hippocampus-msd")
    p.add_argument("--version", default="1.0.0")
    p.add_argument("--limit", type=int, default=0)
    common(p)
    p.set_defaults(func=cmd_build_mr)

    p = bench_sub.add_parser("run", help="run a baseline over a pack")
    p.add_argument("--pack", default=None)
    p.add_argument(
        "--agent",
        default="oracle",
        help="a free subject (scripted, oracle, standin-eyeball, standin-operator) or "
        "model:<provider>/<model>, which is paid and guarded",
    )
    p.add_argument("--mode", default="hints", choices=["hints", "no_hints"])
    p.add_argument("--condition", default="alone", choices=["alone", "instruments"],
                   help="model subjects only: single image prompt or governed tool loop")
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--estimate-cost",
        action="store_true",
        help="print the dollar upper bound for a paid subject and leave the receipt a run needs",
    )
    p.add_argument(
        "--allow-spend",
        action="store_true",
        help="let a paid subject run; refused unless --estimate-cost was shown for the same run",
    )
    common(p)
    p.set_defaults(func=cmd_run)

    p = bench_sub.add_parser("subjects", help="every subject that can be scored")
    p.set_defaults(func=cmd_subjects)

    p = bench_sub.add_parser("uplift", help="run the free stand-ins and print the uplift")
    p.add_argument("--pack", default=None)
    p.add_argument("--mode", default="hints", choices=["hints", "no_hints"])
    common(p)
    p.set_defaults(func=cmd_uplift)

    p = bench_sub.add_parser("calibration", help="run the free stand-ins and print accuracy by evidence grade")
    common(p)
    p.add_argument("--pack", default=None)
    p.add_argument("--mode", default="hints", choices=["hints", "no_hints"])
    p.set_defaults(func=cmd_calibration)

    p = bench_sub.add_parser("results", help="the results page data as JSON")
    p.add_argument("--pack", default=None)
    p.add_argument("--out", default=None)
    common(p)
    p.set_defaults(func=cmd_results)

    p = bench_sub.add_parser("site", help="write the static results page")
    p.add_argument("--pack", default=None)
    p.add_argument("--out", default="docs/results/index.html")
    common(p)
    p.set_defaults(func=cmd_site)

    p = bench_sub.add_parser("scorecard", help="the aggregation as JSON")
    p.add_argument("--pack", default=None)
    p.add_argument("--agent", default=None)
    common(p)
    p.set_defaults(func=cmd_scorecard)

    p = bench_sub.add_parser("report", help="write docs/EVALUATION-AGENT.md")
    p.add_argument("--out", default="docs/EVALUATION-AGENT.md")
    p.add_argument("--pack", default=None)
    common(p)
    p.set_defaults(func=cmd_report)

    p = bench_sub.add_parser("replay", help="re-execute a run and compare digests")
    p.add_argument("run_id")
    p.add_argument("--out", default=None)
    common(p)
    p.set_defaults(func=cmd_replay)

    p = bench_sub.add_parser("install", help="copy a built pack into the packs directory")
    p.add_argument("source")
    p.set_defaults(func=cmd_install)


__all__ = ["add_bench_parser"]
