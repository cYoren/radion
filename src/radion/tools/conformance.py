"""The adapter conformance suite.

``docs/integration/adding-a-model.md`` is the contract in prose. This module is
that contract as a runnable program, so a third party can point it at their own
package before anyone trusts its output:

```bash
radion plugin test my_package.adapter:MyAdapter
```

Every check has a stable id and a one-line reason, because "the plugin test
failed" is not a bug report. The same function backs the in-repo contract test
(``tests/test_tools.py``) and every registered builtin, so an author cannot pass
here and fail there.

What is deliberately *not* checked: clinical accuracy. That needs ground truth
and belongs in the tool's own task family on the scoreboard. This suite proves
the plugin is well formed, honest about its licences, isolated from the network
at startup, and safe to hand a shared volume.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import re
import socket
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from radion.domain.codes import CodingSystem
from radion.domain.enums import ObservationKind
from radion.domain.evidence import canonical_json
from radion.domain.study import StudyContext
from radion.tools.base import BaseAdapter, ToolContext, ToolResult
from radion.tools.manifest import HealthReport, Maturity, SupportDecision, ToolManifest

#: Systems a concept may be coded in. ``LOCAL`` is ours and must be namespaced.
ALLOWED_CODE_SYSTEMS = frozenset(system.value for system in CodingSystem)

_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")


class ConformanceError(RuntimeError):
    """The suite could not be set up (bad spec, unreadable study)."""


class NetworkAttempted(RuntimeError):
    """Raised inside the socket guard when an adapter reaches for the network."""


@dataclass(frozen=True)
class Finding:
    """One named check and its outcome. ``check`` is the stable id."""

    tool_id: str
    check: str
    ok: bool
    detail: str

    def line(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        return f"{status} {self.tool_id} {self.check}: {self.detail}"


def _one_line(exc: BaseException) -> str:
    message = " ".join(str(exc).split()) or exc.__class__.__name__
    return f"{type(exc).__name__}: {message}"


def _address(value: Any) -> str:
    if isinstance(value, tuple):
        return ":".join(str(part) for part in value[:2])
    return str(value)


@contextlib.contextmanager
def _network_guard() -> Iterator[list[str]]:
    """Record and refuse outbound connections for the duration of the block.

    A tool that downloads weights in ``healthcheck`` turns a 200 ms startup check
    into a multi-minute, network-dependent one, and it fails in the one place a
    deployment cannot debug it. Import and health must be local.

    The guard patches the process, so it is restored in ``finally`` and the
    attempt list is returned even when the adapter swallowed the exception.
    """
    attempts: list[str] = []
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_getaddrinfo = socket.getaddrinfo

    def _blocked(address: Any) -> RuntimeError:
        attempts.append(_address(address))
        return NetworkAttempted(f"attempted a network connection to {_address(address)}")

    def _connect(self, address, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        raise _blocked(address)

    def _connect_ex(self, address, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        raise _blocked(address)

    def _getaddrinfo(host, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        raise _blocked(host)

    socket.socket.connect = _connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = _getaddrinfo  # type: ignore[assignment]
    try:
        yield attempts
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = original_connect_ex  # type: ignore[method-assign]
        socket.getaddrinfo = original_getaddrinfo  # type: ignore[assignment]


def result_digest(result: ToolResult) -> str:
    """A digest of everything a run asserts, masks included.

    Used for determinism: two runs on the same input must produce the same
    evidence. ``default=str`` in ``canonical_json`` keeps numpy scalars out of
    the comparison without pretending they are Python floats.
    """
    payload = {
        "observations": [draft.model_dump() for draft in result.observations],
        "warnings": list(result.warnings),
        "attributes": result.attributes,
        "skipped_reason": result.skipped_reason,
        "label_volumes": [
            {
                "name": volume.name,
                "shape": tuple(volume.array.shape),
                "labels": [spec.model_dump() for spec in volume.labels],
                "array": hashlib.sha256(np.ascontiguousarray(volume.array).tobytes()).hexdigest(),
            }
            for volume in result.label_volumes
        ],
    }
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _manifest_findings(record, manifest: ToolManifest, adapter_cls: type) -> None:  # noqa: ANN001
    record(
        "manifest.id",
        bool(_ID_PATTERN.match(manifest.id)),
        f"id {manifest.id!r} is lowercase, stable and dotted"
        if _ID_PATTERN.match(manifest.id)
        else f"id {manifest.id!r} must be lowercase [a-z0-9._-], 2-64 chars",
    )
    record(
        "manifest.version",
        bool(re.match(r"^\d+(\.\d+)+", manifest.version or "")),
        f"version {manifest.version!r}"
        if re.match(r"^\d+(\.\d+)+", manifest.version or "")
        else f"version {manifest.version!r} must be a dotted number (1.0.0)",
    )
    caps = tuple(manifest.capabilities)
    incomplete = [
        f"{cap.task.value or '?'}:{','.join(m.value for m in cap.modalities) or 'no modality'}"
        for cap in caps
        if not cap.modalities or not cap.body_regions
    ]
    record(
        "manifest.capabilities",
        bool(caps) and not incomplete,
        f"{len(caps)} capabilities declared"
        if caps and not incomplete
        else ("no capabilities declared" if not caps else f"capability missing modality/region: {incomplete}"),
    )
    record(
        "manifest.code-licence",
        bool((manifest.code_license or "").strip()),
        f"code licence {manifest.code_license}"
        if (manifest.code_license or "").strip()
        else "code_license is empty; the licence gate cannot clear this tool",
    )
    weights_source = (manifest.weights_source or "").strip()
    weights_license = (manifest.weights_license or "").strip()
    if weights_source and not weights_license:
        record(
            "manifest.weights-licence",
            False,
            f"downloads weights from {weights_source} but declares no weights_license",
        )
    else:
        record(
            "manifest.weights-licence",
            True,
            f"weights licence {weights_license}" if weights_license else "no weights; code licence covers it",
        )
    record(
        "manifest.maturity",
        isinstance(manifest.maturity, Maturity),
        f"maturity {getattr(manifest.maturity, 'value', manifest.maturity)!r}"
        if isinstance(manifest.maturity, Maturity)
        else f"maturity {manifest.maturity!r} is not one of {[m.value for m in Maturity]}",
    )

    # The manifest names the class the registry will import. If it names
    # something else, provenance cites a version that never ran.
    module_name, _, attr = (manifest.adapter or "").partition(":")
    if not module_name or not attr:
        record(
            "manifest.adapter-agreement",
            False,
            f"manifest.adapter {manifest.adapter!r} is not a module:Class path",
        )
        return
    try:
        module = importlib.import_module(module_name)
        declared = getattr(module, attr)
    except Exception as exc:  # noqa: BLE001 - the finding is the failure
        record(
            "manifest.adapter-agreement",
            False,
            f"manifest.adapter {manifest.adapter} does not import: {_one_line(exc)}",
        )
        return
    classes = declared if isinstance(declared, (tuple, list)) else (declared,)
    agreement = any(
        isinstance(candidate, type) and (candidate is adapter_cls or issubclass(adapter_cls, candidate))
        for candidate in classes
    )
    record(
        "manifest.adapter-agreement",
        agreement,
        f"manifest.adapter resolves to {adapter_cls.__name__}"
        if agreement
        else f"manifest.adapter {manifest.adapter} does not name {adapter_cls.__name__}",
    )


def _result_observation_findings(record, result: ToolResult) -> None:  # noqa: ANN001
    problems: list[str] = []
    for index, draft in enumerate(result.observations):
        if not isinstance(draft.kind, ObservationKind):
            problems.append(f"observation {index}: kind {draft.kind!r} is not a known observation kind")
        for coded in (draft.concept, draft.anatomy, *(m.concept for m in draft.measurements)):
            if coded is None:
                continue
            system = coded.system.value if hasattr(coded.system, "value") else str(coded.system)
            if system not in ALLOWED_CODE_SYSTEMS:
                problems.append(f"observation {index}: code system {system!r} is not one of {sorted(ALLOWED_CODE_SYSTEMS)}")
            elif system == CodingSystem.LOCAL.value and "." not in coded.code:
                problems.append(
                    f"observation {index}: LOCAL code {coded.code!r} must be namespaced (radion.*)"
                )
    record(
        "run.observation-codes",
        not problems,
        f"{len(result.observations)} observations coded in {sorted(ALLOWED_CODE_SYSTEMS)}"
        if not problems
        else "; ".join(problems[:3]),
    )


def run_conformance(
    adapter_cls: type[BaseAdapter],
    study_context: StudyContext,
    tool_ctx: ToolContext,
) -> list[Finding]:
    """Run every contract check against one adapter class.

    Returns one :class:`Finding` per named check, in a stable order. It never
    raises for a broken plugin: a failure is a finding, because the caller
    (CLI or test) has to name it either way.
    """
    findings: list[Finding] = []
    tool_id = getattr(adapter_cls, "__name__", str(adapter_cls))

    def record(check: str, ok: bool, detail: str) -> None:
        findings.append(Finding(tool_id, check, ok, detail))

    manifest = getattr(adapter_cls, "manifest", None)
    if not isinstance(manifest, ToolManifest):
        record("manifest.id", False, "class has no ToolManifest attribute")
        return findings
    tool_id = manifest.id
    findings.clear()

    _manifest_findings(record, manifest, adapter_cls)

    try:
        adapter = adapter_cls()
    except Exception as exc:  # noqa: BLE001 - a broken constructor is the finding
        record("healthcheck.shape", False, f"cannot instantiate the adapter: {_one_line(exc)}")
        return findings

    # -- healthcheck ------------------------------------------------------
    health: HealthReport | None = None
    with _network_guard() as attempts:
        try:
            health = adapter.healthcheck()
        except Exception as exc:  # noqa: BLE001
            record("healthcheck.shape", False, f"healthcheck raised {_one_line(exc)}")
    if health is not None:
        if isinstance(health, HealthReport) and health.tool_id == manifest.id:
            record("healthcheck.shape", True, f"{health.status.value}: {health.detail or 'no detail'}")
        else:
            record(
                "healthcheck.shape",
                False,
                f"healthcheck must return HealthReport(tool_id={manifest.id!r}); "
                f"got {type(health).__name__}"
                + (f" for tool_id {health.tool_id!r}" if isinstance(health, HealthReport) else ""),
            )
    record(
        "healthcheck.network",
        not attempts,
        "no network access during healthcheck"
        if not attempts
        else f"healthcheck contacted {', '.join(attempts)}; imports and healthchecks must be local",
    )

    # -- supports ---------------------------------------------------------
    decision: SupportDecision | None = None
    with _network_guard() as attempts:
        try:
            decision = adapter.supports(study_context)
        except Exception as exc:  # noqa: BLE001
            record("supports.score", False, f"supports raised {_one_line(exc)}")
    if decision is not None:
        score = getattr(decision, "score", None)
        record(
            "supports.score",
            isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0,
            f"score {float(score):.2f} in [0, 1]"
            if isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0
            else f"score {score!r} must be a number in [0, 1]",
        )
        supported = getattr(decision, "supported", None)
        blocking = tuple(getattr(decision, "blocking", ()) or ())
        record(
            "supports.reason",
            bool(supported) or bool(blocking),
            ("supported: " + "; ".join(getattr(decision, "reasons", ()) or ("general purpose",)))
            if supported
            else ("blocked: " + "; ".join(blocking))
            if blocking
            else "supports() returned supported=False with no blocking reason",
        )
    record(
        "supports.network",
        not attempts,
        "no network access during supports"
        if not attempts
        else f"supports contacted {', '.join(attempts)}; capability matching must be local",
    )

    # -- run --------------------------------------------------------------
    original = tool_ctx.volume
    pristine = np.array(original, copy=True)
    try:
        first: ToolResult | None
        try:
            first = adapter.run(tool_ctx)
            record(
                "run.result",
                isinstance(first, ToolResult),
                f"returned ToolResult with {len(first.observations)} observations and "
                f"{len(first.label_volumes)} masks"
                if isinstance(first, ToolResult)
                else f"run() returned {type(first).__name__}, expected ToolResult",
            )
        except Exception as exc:  # noqa: BLE001
            first = None
            record("run.result", False, f"run() raised {_one_line(exc)}")

        mutated = not np.array_equal(pristine, tool_ctx.volume)
        record(
            "run.volume-mutation",
            not mutated,
            "input volume unchanged"
            if not mutated
            else f"run() modified the shared input volume ({np.count_nonzero(pristine != tool_ctx.volume)} voxels differ)",
        )

        if first is not None:
            _result_observation_findings(record, first)

        # Second run, on a pristine copy, for determinism.
        if mutated:
            tool_ctx.volume = pristine.copy()
        try:
            second = adapter.run(tool_ctx)
        except Exception as exc:  # noqa: BLE001
            second = None
            record("determinism.two-runs", False, f"the second run raised {_one_line(exc)}")
        if second is not None and first is not None:
            first_digest, second_digest = result_digest(first), result_digest(second)
            record(
                "determinism.two-runs",
                first_digest == second_digest,
                f"both runs hashed {first_digest[:12]}"
                if first_digest == second_digest
                else f"two runs on the same input differ ({first_digest[:12]} != {second_digest[:12]})",
            )
        elif second is not None:
            record("determinism.two-runs", False, "not checked: the first run produced no result")
    finally:
        tool_ctx.volume = original
        original[...] = pristine

    return findings


def load_adapter(spec: str) -> type[BaseAdapter]:
    """Resolve ``package.module:Class`` to an adapter class, or raise by name."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ConformanceError(f"{spec!r} is not a module:Class import path")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 - a broken import is the finding
        raise ConformanceError(f"cannot import {module_name}: {_one_line(exc)}") from exc
    try:
        target = getattr(module, attr)
    except AttributeError as exc:
        raise ConformanceError(f"{module_name} has no attribute {attr}") from exc
    if not (isinstance(target, type) and issubclass(target, BaseAdapter)):
        raise ConformanceError(f"{spec} is not a BaseAdapter subclass")
    return target


def study_context_from_directory(directory: str | Path) -> tuple[StudyContext, ToolContext]:
    """Load a study directory into the contexts the suite runs against."""
    from radion.dicom.ingest import DirectorySource, load_study
    from radion.pipeline.orchestrator import build_study_context

    try:
        bundle = load_study(DirectorySource(Path(directory)))
    except Exception as exc:  # noqa: BLE001 - unreadable input is the finding
        raise ConformanceError(f"cannot read a study from {directory}: {_one_line(exc)}") from exc
    context = build_study_context(bundle)
    primary = context.primary_series()
    if primary is None or primary.series_uid not in bundle.volumes:
        raise ConformanceError(f"{directory} has no volumetric series to test against")
    volume = bundle.volumes[primary.series_uid]
    tool_ctx = ToolContext(
        study=context,
        series=primary,
        volume=volume.array,
        geometry=volume.geometry,
        instances=volume.instances,
        run_id="conformance",
    )
    return context, tool_ctx


def format_findings(findings: list[Finding]) -> str:
    """One line per check, then a summary that names every failing tool."""
    lines = [finding.line() for finding in findings]
    failed = [finding for finding in findings if not finding.ok]
    tools = sorted({finding.tool_id for finding in findings})
    lines.append("")
    lines.append(f"{len(tools)} tool(s), {len(findings)} checks, {len(failed)} failed")
    if failed:
        lines.append("failed: " + ", ".join(sorted({finding.tool_id for finding in failed})))
    return "\n".join(lines)
