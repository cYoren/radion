"""Replay a run's ledger and compare what each call produced.

A published score has to be auditable, and "trust me, the number came from this
trace" is not auditing. Replay re-executes only what is safe to re-execute:

* **pure tools** (rendering, measuring from a stored request) are re-run and their
  result digest compared against what the ledger stored;
* **state-dependent tools** (anything taking a mask id or a measurement id that
  only exists inside the run) are verified by re-hashing the *stored* result and
  comparing it with the stored digest. This checks consistency only.

What this proves and what it does not is stated in the output. Replay cannot prove
the agent's reasoning: the agent is the client, and the client is not in the
ledger. That is why a publishable row also shows the client name.

The costly thing to get wrong here is silence. A replay that quietly reports
"all matched" while comparing a stored digest with itself would be a lie, so the
method used per call is recorded next to the result.
"""

from __future__ import annotations

import json
from pathlib import Path

from .ledger import digest_call
from .models import BenchCall

#: Tools whose output depends only on the study and their arguments.
PURE_TOOLS = frozenset({"render_view"})


class ReplayError(RuntimeError):
    pass


def _digest(payload: object) -> str:
    return digest_call("x", {}, payload)[1]


def replay_run(service, run_id: str) -> dict:  # noqa: ANN001
    """Re-execute what can be re-executed, verify the rest, and report which."""
    from radion.harness.render import ViewRequest, render

    from .runtime import load_task_target

    run = service.ledger.get_run(run_id)
    if run is None:
        raise ReplayError(f"no run {run_id!r}")
    calls = service.ledger.calls(run_id)
    if not calls:
        raise ReplayError(f"run {run_id} has no recorded calls")

    pack = service.packs.get(run.pack_id)
    if pack is None:
        raise ReplayError(f"run {run_id} names pack {run.pack_id!r}, which is not installed")
    if run.pack_digest != pack.digest:
        raise ReplayError(
            f"pack digest mismatch for {run.pack_id}: run {run_id} needs "
            f"{run.pack_digest}, installed {pack.digest}"
        )
    task = pack.task(run.task_id)
    target = load_task_target(task.study, service.settings, pack)
    out_dir = Path(service.settings.work_dir) / "bench-replay" / run_id

    steps: list[dict] = []
    reproduced = 0
    verified = 0
    differed: list[int] = []

    for call in calls:
        if call.error_code:
            steps.append(
                {
                    "seq": call.seq,
                    "tool": call.tool,
                    "method": "not-applicable",
                    "status": "refused-in-original",
                    "error_code": call.error_code,
                }
            )
            continue
        if call.tool in PURE_TOOLS and call.args:
            try:
                replayed = _replay_pure(call, target, out_dir, render=render, request_cls=ViewRequest)
            except Exception as exc:  # noqa: BLE001 - a failed replay is a finding
                steps.append(
                    {
                        "seq": call.seq,
                        "tool": call.tool,
                        "method": "re-executed",
                        "status": "error",
                        "note": str(exc),
                    }
                )
                differed.append(call.seq)
                continue
            digest = _digest(replayed)
            same = digest == call.result_digest
            reproduced += int(same)
            if not same:
                differed.append(call.seq)
            steps.append(
                {
                    "seq": call.seq,
                    "tool": call.tool,
                    "method": "re-executed",
                    "status": "reproduced" if same else "differs",
                    "result_digest": digest,
                    "recorded_digest": call.result_digest,
                }
            )
            continue
        if call.result is not None:
            digest = _digest(call.result)
            same = digest == call.result_digest
            verified += int(same)
            if not same:
                differed.append(call.seq)
            steps.append(
                {
                    "seq": call.seq,
                    "tool": call.tool,
                    "method": "re-hashed-stored-result",
                    "status": "intact" if same else "tampered-or-corrupt",
                    "result_digest": digest,
                    "recorded_digest": call.result_digest,
                }
            )
            continue
        steps.append(
            {
                "seq": call.seq,
                "tool": call.tool,
                "method": "unavailable",
                "status": "no-stored-result",
                "note": "the ledger stored a digest but no result payload",
            }
        )

    return {
        "run_id": run_id,
        "task_id": run.task_id,
        "pack": run.pack_id,
        "pack_digest": run.pack_digest,
        "agent": run.agent_label,
        "status": run.status,
        "calls": len(calls),
        "reproduced": reproduced,
        "verified_by_rehash": verified,
        "differed": differed,
        "score": run.score,
        "steps": steps,
        "honest_limit": (
            "Replay re-executes pure tools and re-hashes the stored result of state-dependent "
            "ones. Matching digests check consistency with the recorded calls. Replay cannot "
            "authenticate the ledger and does not prove the agent reasoned as recorded."
        ),
    }


def _replay_pure(call: BenchCall, target, out_dir: Path, *, render, request_cls) -> object:  # noqa: ANN001
    """Re-run a pure tool from the recorded arguments."""
    args = dict(call.args or {})
    args.pop("study_uid", None)
    if "marks_mm" in args and args["marks_mm"]:
        args["marks_mm"] = tuple(tuple(point) for point in args["marks_mm"])
    if call.tool == "render_view":
        for key in ("center_mm", "size_mm", "oblique_origin_mm", "oblique_normal"):
            if args.get(key):
                args[key] = tuple(args[key])
        if args.get("oblique_points_mm"):
            args["oblique_points_mm"] = tuple(tuple(p) for p in args["oblique_points_mm"])
        request = request_cls(**args)
        descriptor = render(target, request, out_dir)
        return descriptor.model_dump(mode="json")
    raise ReplayError(f"{call.tool} is not a pure tool")


def export_steps(result: dict) -> str:
    """The replay as one JSON document, for a shareable link."""
    return json.dumps(result, indent=2, default=str)


__all__ = ["PURE_TOOLS", "ReplayError", "export_steps", "replay_run"]
