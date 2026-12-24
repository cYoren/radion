"""Per-toolset permissions for agent tool calls (package 3.3 of the harness plan).

One file speaks for the whole install: ``<data root>/permissions.yaml``, a flat
mapping from toolset name to one of ``allow``, ``ask`` or ``deny``.
``RADION_PERMISSIONS_FILE`` points somewhere else. Anything not listed is
``allow``, so an install that never writes the file behaves exactly as it did
before this module existed.

Three deliberate properties:

* **A permission can only tighten.** This module decides whether a call may
  proceed, whether the reader must be asked first, or whether it is refused. It
  never grants what the session's own gates refuse (``WritesDisabled``, ADR 0014
  restricted studies, the API-key and writes flags): the guard runs *before* the
  tool and the tool still enforces its own rules.
* **Invalid files close access.** A malformed file, unknown toolset, or invalid
  verb is listed in :attr:`PermissionMap.errors` and blocks calls until fixed.
* **``ask`` pauses the run.** :class:`ApprovalBroker` holds one pending question
  per run, the reading room answers it over its own console endpoint, and the
  runner waits on a thread event with a bounded timeout. An approval is
  remembered for the rest of that run only, never across runs.

The reader-facing prompt says what it is asking. On a restricted study, argument
values that carry identifiers (any ``*_uid`` other than the study the run is
already bound to, and anything shaped like a DICOM UID) are redacted to a short
digest, so a permission card never leaks more than the tool call itself carries.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from radion.mcp.toolsets import TOOL_TO_TOOLSETS, TOOLSETS
from radion.platform import paths as platform_paths

#: File name inside the data root, unless ``RADION_PERMISSIONS_FILE`` says otherwise.
PERMISSIONS_FILE = "permissions.yaml"
#: Environment override for the file's location.
PERMISSIONS_FILE_ENV = "RADION_PERMISSIONS_FILE"
#: Environment override for how long a paused ``ask`` waits (seconds).
PERMISSION_TIMEOUT_ENV = "RADION_PERMISSION_TIMEOUT_S"
#: How long the reading room has to answer before the call is refused.
DEFAULT_PERMISSION_TIMEOUT_S = 300.0

ALLOW = "allow"
ASK = "ask"
DENY = "deny"
PERMISSION_VALUES = (ALLOW, ASK, DENY)
_UNLISTED = ALLOW

#: deny beats ask beats allow when a tool belongs to several toolsets.
_RESTRICTIVENESS = {ALLOW: 0, ASK: 1, DENY: 2}

_DICOM_UID_RE = re.compile(r"\b\d+(?:\.\d+){3,}\b")


def permissions_path(settings: Any | None = None) -> Path:
    """Where the permission file lives, honouring the environment override."""
    override = os.environ.get(PERMISSIONS_FILE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    if settings is not None and getattr(settings, "desktop_root", None):
        root = Path(settings.desktop_root)
    else:
        root = platform_paths.data_root()
    return root / PERMISSIONS_FILE


def approval_timeout_s() -> float:
    """Seconds an ``ask`` waits for the reader before refusing the call."""
    raw = os.environ.get(PERMISSION_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_PERMISSION_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_PERMISSION_TIMEOUT_S
    return value if value > 0 else DEFAULT_PERMISSION_TIMEOUT_S


@dataclass(frozen=True)
class PermissionMap:
    """The rules that apply, plus the problems found while reading the file."""

    path: Path
    rules: dict[str, str] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    def verb(self, tool_name: str) -> tuple[str, str | None]:
        """The permission for one tool and the toolset that imposed it.

        A tool in several toolsets takes the strictest of them.
        """
        if self.errors:
            return DENY, None
        best: tuple[str, str] | None = None
        for owner in TOOL_TO_TOOLSETS.get(tool_name, ()):
            value = self.rules.get(owner)
            if value is None:
                continue
            if best is None or _RESTRICTIVENESS[value] > _RESTRICTIVENESS[best[0]]:
                best = (value, owner)
        return best or (_UNLISTED, None)

    def rows(self) -> list[dict]:
        """Every known toolset with the permission in force (for the console)."""
        return [
            {
                "name": name,
                "tools": list(members),
                "permission": DENY if self.errors else self.rules.get(name, _UNLISTED),
                "listed": name in self.rules,
            }
            for name, members in TOOLSETS.items()
        ]

    def as_dict(self) -> dict:
        return {
            "path": str(self.path),
            "rules": dict(self.rules),
            "errors": list(self.errors),
            "rows": self.rows(),
        }


def load_permissions(
    settings: Any | None = None, path: Path | str | None = None
) -> PermissionMap:
    """Read ``permissions.yaml``. A missing file means every toolset is ``allow``."""
    target = Path(path) if path is not None else permissions_path(settings)
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if path is None and not os.environ.get(PERMISSIONS_FILE_ENV, "").strip():
            return PermissionMap(path=target)
        return PermissionMap(path=target, errors=(f"{target}: configured permissions file is missing",))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        return PermissionMap(
            path=target,
            errors=(f"{target}: cannot read the permissions file ({exc})",),
        )

    if raw is None:
        # An empty default file means no rules, like a missing one. An empty file that was
        # named explicitly is treated like a missing one too: it fails closed.
        if path is None and not os.environ.get(PERMISSIONS_FILE_ENV, "").strip():
            return PermissionMap(path=target)
        return PermissionMap(path=target, errors=(f"{target}: configured permissions file has no rules",))
    if not isinstance(raw, dict):
        return PermissionMap(
            path=target,
            errors=(
                f"{target}: expected a mapping from toolset name to allow, ask or deny",
            ),
        )

    rules: dict[str, str] = {}
    errors: list[str] = []
    for key, value in raw.items():
        name = str(key).strip()
        if name not in TOOLSETS:
            errors.append(
                f"{target}: unknown toolset {name!r} (known: {', '.join(sorted(TOOLSETS))})"
            )
            continue
        verb = value.strip().lower() if isinstance(value, str) else value
        if verb not in PERMISSION_VALUES:
            errors.append(
                f"{target}: toolset {name!r} is {value!r}; expected one of "
                f"{', '.join(PERMISSION_VALUES)}"
            )
            continue
        rules[name] = verb
    return PermissionMap(path=target, rules=rules, errors=tuple(errors))


def _digest(value: Any) -> str:
    text = str(value)
    return "#" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:8]


def _render_argument(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return f"[{len(value)} items]"
    if isinstance(value, dict):
        return "{…}"
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "…"


def summarise_call(
    tool_name: str, arguments: dict | None = None, *, restricted_study: bool = False
) -> str:
    """A one-line, human-readable description of what the agent is asking for.

    On a restricted study, identifiers other than the run's own ``study_uid`` are
    replaced by a short digest, so the permission card never shows a raw UID the
    tool call does not already carry.
    """
    parts: list[str] = []
    for key, value in (arguments or {}).items():
        rendered = _render_argument(value)
        if restricted_study and key != "study_uid":
            looks_sensitive = any(
                token in key.lower() for token in ("uid", "patient", "accession", "name", "mrn")
            )
            if looks_sensitive or (
                isinstance(value, str) and _DICOM_UID_RE.search(value)
            ):
                rendered = _digest(value)
        parts.append(f"{key}={rendered}")
    return f"{tool_name}({', '.join(parts)})"


@dataclass
class PendingApproval:
    """One ``ask`` question the reading room has to answer."""

    run_id: str
    study_uid: str
    tool: str
    toolset: str
    summary: str
    requested_at: float = field(default_factory=time.time)
    decision: bool | None = None
    reason: str | None = None
    answered_by: str | None = None
    checkpoint_id: str | None = None
    event: threading.Event = field(default_factory=threading.Event)

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "study_uid": self.study_uid,
            "tool": self.tool,
            "toolset": self.toolset,
            "summary": self.summary,
            "requested_at": self.requested_at,
            "age_s": round(time.time() - self.requested_at, 1),
            "decision": self.decision,
            "reason": self.reason,
            "checkpoint_id": self.checkpoint_id,
        }


class ApprovalBroker:
    """Pending ``ask`` questions, and the approvals remembered within one run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, PendingApproval] = {}
        self._approved: set[tuple[str, str]] = set()
        self._persistence_path: Path | None = None

    def configure(self, path: str | Path | None) -> None:
        """Set the data-root file used for approvals remembered across restarts."""
        with self._lock:
            target = Path(path) if path else None
            if target == self._persistence_path:
                return
            self._persistence_path = target
            self._approved.clear()
            if self._persistence_path and self._persistence_path.is_file():
                try:
                    saved = json.loads(self._persistence_path.read_text(encoding="utf-8"))
                    self._approved = {
                        (str(item[0]), str(item[1]))
                        for item in saved
                        if isinstance(item, list) and len(item) == 2
                    }
                except (OSError, ValueError, TypeError):
                    self._approved = set()

    def _save(self) -> None:
        if self._persistence_path is None:
            return
        self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._persistence_path.with_suffix(".tmp")
        temp.write_text(json.dumps(sorted(self._approved), separators=(",", ":")), encoding="utf-8")
        os.replace(temp, self._persistence_path)

    def pending(self, run_id: str) -> PendingApproval | None:
        with self._lock:
            return self._pending.get(run_id)

    def pending_for_study(self, study_uid: str) -> list[dict]:
        with self._lock:
            return [
                item.as_dict()
                for item in self._pending.values()
                if item.study_uid == study_uid and item.decision is None
            ]

    def approved(self, run_id: str, toolset: str) -> bool:
        with self._lock:
            return (run_id, toolset) in self._approved

    def ask(
        self,
        *,
        run_id: str,
        study_uid: str,
        tool: str,
        toolset: str,
        summary: str,
        on_pending: Any | None = None,
        timeout_s: float | None = None,
    ) -> PendingApproval | None:
        """Wait for an answer. ``None`` means the call may proceed.

        An approval already given in this run for the same toolset returns
        immediately, which is the "remembered for this run" half of the rule.
        """
        with self._lock:
            if (run_id, toolset) in self._approved:
                return None
            existing = self._pending.get(run_id)
            if existing is None:
                pending = PendingApproval(
                    run_id=run_id,
                    study_uid=study_uid,
                    tool=tool,
                    toolset=toolset,
                    summary=summary,
                )
                if on_pending is not None:
                    on_pending(pending)
                self._pending[run_id] = pending
            else:
                # One question per run: a later call waits on the same answer.
                pending = existing

        timeout = approval_timeout_s() if timeout_s is None else timeout_s
        pending.event.wait(timeout)

        with self._lock:
            if self._pending.get(run_id) is pending:
                del self._pending[run_id]
            if pending.decision is None:
                pending.decision = False
                pending.reason = "no answer from the reader"
        return pending

    def resolve(
        self,
        run_id: str,
        *,
        approve: bool,
        reason: str | None = None,
        answered_by: str | None = None,
        checkpoint_id: str | None = None,
    ) -> bool:
        """Answer the pending question for ``run_id``. False if there is none."""
        with self._lock:
            pending = self._pending.get(run_id)
            if pending is None or pending.decision is not None:
                return False
            if checkpoint_id is not None and pending.checkpoint_id != checkpoint_id:
                return False
            if approve:
                self._approved.add((run_id, pending.toolset))
                try:
                    self._save()
                except OSError:
                    self._approved.discard((run_id, pending.toolset))
                    raise
            pending.decision = approve
            pending.reason = None if approve else (reason or "denied by the reader")
            pending.answered_by = answered_by
            pending.event.set()
        return True

    def forget(self, run_id: str) -> None:
        """Drop everything remembered for a run. Called when the run finishes."""
        with self._lock:
            self._pending.pop(run_id, None)
            self._approved = {item for item in self._approved if item[0] != run_id}
            self._save()


#: The broker the reading room and the runner share.
BROKER = ApprovalBroker()


def check_permission(
    tool_name: str,
    *,
    run_id: str,
    study_uid: str = "",
    arguments: dict | None = None,
    restricted_study: bool = False,
    settings: Any | None = None,
    broker: ApprovalBroker | None = None,
    timeout_s: float | None = None,
    on_pending: Any | None = None,
) -> dict | None:
    """Return a refusal payload when the call may not run now, else ``None``.

    ``deny`` returns immediately. ``ask`` waits for the reader and returns a
    refusal if the answer is no or the timeout expires. ``allow`` — and any tool
    whose toolset is not listed — runs exactly as it did before this guard.
    """
    permission = load_permissions(settings)
    verb, toolset = permission.verb(tool_name)
    if verb == ALLOW:
        return None

    if verb == DENY:
        message = (
            f"Tool calls are blocked until the permissions file at {permission.path} is corrected."
            if permission.errors
            else f"The {toolset!r} toolset is set to deny in {permission.path}. {tool_name} was not run."
        )
        return {
            "code": "permission_denied",
            "permission": DENY,
            "tool": tool_name,
            "toolset": toolset,
            "message": message,
        }

    if toolset is None:  # pragma: no cover - ask can only come from a listed toolset
        return None

    active = broker if broker is not None else BROKER
    if settings is not None and active is BROKER:
        active.configure(Path(settings.work_dir) / "approvals.json")
    summary = summarise_call(tool_name, arguments, restricted_study=restricted_study)
    answered = active.ask(
        run_id=run_id,
        study_uid=study_uid,
        tool=tool_name,
        toolset=toolset,
        summary=summary,
        on_pending=on_pending,
        timeout_s=timeout_s,
    )
    if answered is None or answered.decision is True:
        return None

    reason = answered.reason or "no answer from the reader"
    return {
        "code": "permission_denied",
        "permission": ASK,
        "tool": tool_name,
        "toolset": toolset,
        "reason": reason,
        "message": (
            f"The {toolset!r} toolset is set to ask in {permission.path}, and the call "
            f"was not approved ({reason}). {tool_name} was not run."
        ),
    }


__all__ = [
    "ALLOW",
    "ASK",
    "BROKER",
    "DEFAULT_PERMISSION_TIMEOUT_S",
    "DENY",
    "PERMISSIONS_FILE",
    "PERMISSIONS_FILE_ENV",
    "PERMISSION_TIMEOUT_ENV",
    "PERMISSION_VALUES",
    "ApprovalBroker",
    "PendingApproval",
    "PermissionMap",
    "approval_timeout_s",
    "check_permission",
    "load_permissions",
    "permissions_path",
    "summarise_call",
]
