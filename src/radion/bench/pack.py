"""Load task packs, keeping the questions and the answers apart.

Two roots, deliberately:

* the **pack root** holds what everyone may read: ``pack.yaml``, ``tasks.jsonl``,
  ``defs/`` and ``studies/``;
* the **private root** (``RADION_BENCH_PRIVATE_DIR/<pack-id>/``) holds
  ``answers.jsonl`` and ``masks/``, and only :mod:`radion.bench.scorer` and this
  module's answer loader open it.

``Pack`` never carries a private path that a tool can be handed: the answers are
loaded by ``load_answers``, called from the scorer, and the private directory is
resolved independently of anything a task field can influence.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from radion.config import Settings, get_settings

from .models import Pack, PackMeta, Task, TaskAnswer, digest_of

TASKS_FILE = "tasks.jsonl"
ANSWERS_FILE = "answers.jsonl"
PACK_FILE = "pack.yaml"
DIGEST_FILE = "PACK.sha256"


class PackError(RuntimeError):
    """A pack that cannot be loaded, with the reason a human needs."""


# -- digests ----------------------------------------------------------------


def pack_digest(root: Path) -> str:
    """Content digest over every published file, in a stable order.

    Answers are not part of it: the digest names the questions, so a score can
    be replayed against the same questions even when the truth is held back.
    """
    root = Path(root)
    entries: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name == DIGEST_FILE:
            continue
        relative = path.relative_to(root).as_posix()
        entries.append(f"{relative}:{digest_of(path.read_bytes())}")
    return digest_of("\n".join(entries))


def write_pack_digest(root: Path) -> str:
    root = Path(root)
    digest = pack_digest(root)
    (root / DIGEST_FILE).write_text(digest + "\n", encoding="utf-8")
    return digest


# -- paths ------------------------------------------------------------------


def private_root(pack_id: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return Path(settings.bench_private_dir) / pack_id


def _validate_task_ids(tasks: list[Task]) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task.id in seen:
            raise PackError(f"duplicate task id {task.id!r} in the pack")
        seen.add(task.id)


# -- loading ----------------------------------------------------------------


def load_pack(
    root: str | Path,
    *,
    settings: Settings | None = None,
    verify_digest: bool = True,
) -> Pack:
    root = Path(root)
    if not root.is_dir():
        raise PackError(f"no pack at {root}")
    pack_file = root / PACK_FILE
    if not pack_file.is_file():
        raise PackError(f"{root} has no {PACK_FILE}")
    meta = PackMeta.model_validate(yaml.safe_load(pack_file.read_text(encoding="utf-8")))

    tasks_file = root / TASKS_FILE
    if not tasks_file.is_file():
        raise PackError(f"{root} has no {TASKS_FILE}")
    tasks = []
    for number, line in enumerate(tasks_file.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            tasks.append(Task.model_validate(json.loads(line)))
        except Exception as exc:  # noqa: BLE001 - re-raised with the line number
            raise PackError(f"{TASKS_FILE}:{number}: {exc}") from exc
    if not tasks:
        raise PackError(f"{root} has no tasks")
    _validate_task_ids(tasks)

    digest = pack_digest(root)
    if verify_digest:
        recorded = root / DIGEST_FILE
        if recorded.is_file():
            expected = recorded.read_text(encoding="utf-8").strip()
            if expected and expected != digest:
                raise PackError(
                    f"pack digest mismatch: {DIGEST_FILE} says {expected[:16]}, files hash to "
                    f"{digest[:16]}. A published pack is immutable: bump the version and rebuild."
                )

    for task in tasks:
        definition = root / task.definition
        if not definition.is_file():
            raise PackError(f"{task.id}: definition {task.definition} does not exist")

    private = private_root(meta.id, settings)
    return Pack(
        meta=meta,
        tasks=tuple(tasks),
        digest=digest,
        root=str(root.resolve()),
        private_root=str(private.resolve()),
    )


def load_answers(pack: Pack, *, private_dir: str | Path | None = None) -> dict[str, TaskAnswer]:
    """Read the private truth for a pack. Only the scorer should call this."""
    root = Path(private_dir) if private_dir else Path(pack.private_root)
    answers_file = root / ANSWERS_FILE
    if not answers_file.is_file():
        raise PackError(f"no answers for pack {pack.id} under {root}")
    answers: dict[str, TaskAnswer] = {}
    for line in answers_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        answer = TaskAnswer.model_validate(json.loads(line))
        answers[answer.task_id] = answer
    missing = [t.id for t in pack.tasks if t.id not in answers]
    if missing:
        raise PackError(f"pack {pack.id} has no answer for {len(missing)} task(s): {missing[:3]}")

    # A scalar task whose truth has no value is a pack bug, and it must surface
    # here rather than as a ValueError from inside the scoring path where a
    # client sees it as a crash. Same for a point task with no point.
    by_id = {task.id: task for task in pack.tasks}
    for task_id, answer in answers.items():
        task = by_id.get(task_id)
        if task is None:
            raise PackError(f"{pack.id}: an answer for unknown task {task_id!r}")
        if task.answer.kind == "scalar" and answer.value is None:
            raise PackError(
                f"{pack.id}: {task_id} asks for a scalar answer but its truth is a "
                f"{answer.kind} with no value"
            )
        if task.answer.kind == "point" and answer.point_mm is None and not answer.mask:
            raise PackError(
                f"{pack.id}: {task_id} asks for a point but its truth has neither a point "
                "nor a reference mask"
            )
    return answers


def answer_mask_path(pack: Pack, answer: TaskAnswer, *, private_dir: str | Path | None = None) -> Path:
    """Resolve a reference mask to a path under the private root, or refuse."""
    if not answer.mask:
        raise PackError(f"{answer.task_id} has no reference mask")
    root = (Path(private_dir) if private_dir else Path(pack.private_root)).resolve()
    candidate = (root / "masks" / Path(answer.mask).name).resolve()
    if not candidate.is_relative_to(root):
        raise PackError(
            f"{answer.task_id}: reference mask {answer.mask!r} escapes the private root"
        )
    if not candidate.is_file():
        raise PackError(f"{answer.task_id}: reference mask {candidate} is missing")
    return candidate


def list_packs(
    roots: list[Path] | None = None, *, settings: Settings | None = None
) -> list[dict]:
    """Installed packs, with their digests. Unloadable packs are reported, not hidden."""
    roots = roots or default_pack_roots(settings)
    found: list[dict] = []
    for root in roots:
        if not root.is_dir():
            continue
        for candidate in sorted(root.iterdir()):
            if not (candidate / PACK_FILE).is_file():
                continue
            try:
                found.append(
                    load_pack(candidate, settings=settings, verify_digest=False).summary()
                )
            except PackError as exc:
                found.append({"pack_id": candidate.name, "error": str(exc)})
    return found


def default_pack_roots(settings: Settings | None = None) -> list[Path]:
    settings = settings or get_settings()
    return [Path(settings.bench_packs_dir)]


def install_pack(source: str | Path, *, packs_dir: str | Path | None = None) -> Path:
    """Copy a built pack into the packs directory, replacing the same version."""
    source = Path(source)
    target_root = Path(packs_dir or get_settings().bench_packs_dir)
    target_root.mkdir(parents=True, exist_ok=True)
    destination = target_root / source.name
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    return destination


def find_pack(pack_id: str, roots: list[Path] | None = None) -> Path:
    for root in roots or default_pack_roots():
        candidate = Path(root) / pack_id
        if (candidate / PACK_FILE).is_file():
            return candidate
    raise PackError(f"no installed pack {pack_id!r}; run 'radion bench packs' to list them")


__all__ = [
    "ANSWERS_FILE",
    "DIGEST_FILE",
    "PACK_FILE",
    "PackError",
    "TASKS_FILE",
    "answer_mask_path",
    "default_pack_roots",
    "find_pack",
    "install_pack",
    "list_packs",
    "load_answers",
    "load_pack",
    "pack_digest",
    "private_root",
    "write_pack_digest",
]
