"""Site task packs compiled from radiologist reviews (``docs/BENCH-SPEC.md`` §10).

Every ``accept`` or ``correct`` in the reading room is stored without patient
identifiers. Compiling those reviews turns the site's own daily work into a
private benchmark pack whose truth is ``source: reviewed``:

* a corrected or accepted measurement becomes a ``measure`` task;
* an accepted finding with a patient-space point becomes a ``locate`` task;
* the compiled pack lives inside ``RADION_BENCH_PRIVATE_DIR/site-reviewed/`` by
  default, never in the public packs directory unless an administrator exports it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from radion.config import Settings, get_settings
from radion.storage.db import Store

from .models import (
    AnswerSpec,
    DatasetLicence,
    Pack,
    PackMeta,
    TargetHint,
    Task,
    TaskAnswer,
    Tolerance,
)
from .pack import ANSWERS_FILE, PACK_FILE, TASKS_FILE, load_pack, write_pack_digest
from .quantity import available_quantities, measurement_value, quantity_unit

SITE_PACK_ID = "site-reviewed"

_DEFAULT_TOLERANCES: dict[str, tuple[float, str]] = {
    "mm": (2.0, "Site-reviewed caliper tolerance (2.0 mm inter-reader default)."),
    "mm2": (50.0, "Site-reviewed planar area tolerance (50 mm2 default)."),
    "mm3": (150.0, "Site-reviewed volume tolerance (150 mm3 default)."),
    "HU": (10.0, "Site-reviewed attenuation tolerance (10 HU default)."),
    "ratio": (0.03, "Site-reviewed dimensionless ratio tolerance (0.03 default)."),
    "deg": (3.0, "Site-reviewed angle tolerance (3.0 deg default)."),
}


def site_pack_root(settings: Settings | None = None) -> Path:
    """Private by default: inside bench_private_dir, never public packs_dir."""
    settings = settings or get_settings()
    return Path(settings.bench_private_dir) / SITE_PACK_ID / "pack"


def site_answers_root(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return Path(settings.bench_private_dir) / SITE_PACK_ID


def build_site_pack(store: Store, *, settings: Settings | None = None) -> Pack | None:
    """Compile accepted and corrected reviews into the private site pack.

    Returns ``None`` when no eligible review exists yet.
    """
    settings = settings or get_settings()
    reviews = store.list_reviews(limit=1000)
    eligible = [r for r in reviews if r.get("action") in ("accept", "correct")]
    if not eligible:
        return None

    studies = {row["study_uid"]: row for row in store.list_studies(limit=500)}
    tasks: list[Task] = []
    answers: list[TaskAnswer] = []
    modalities: set[str] = set()
    families: set[str] = set()

    pack_dir = site_pack_root(settings)
    defs_dir = pack_dir / "defs"
    defs_dir.mkdir(parents=True, exist_ok=True)
    (defs_dir / "reviewed-measurement.md").write_text(
        "# Reviewed measurement\n\n"
        "Reference value accepted or corrected by a named reviewer in the radion "
        "reading room using the deterministic harness instruments.\n",
        encoding="utf-8",
    )
    (defs_dir / "reviewed-location.md").write_text(
        "# Reviewed location\n\n"
        "Patient-space coordinate accepted by a named reviewer in the radion "
        "reading room.\n",
        encoding="utf-8",
    )

    seen_ids: set[str] = set()
    for index, review in enumerate(reversed(eligible), start=1):
        study_uid = str(review["study_uid"])
        study_row = studies.get(study_uid) or {}
        modality = str(study_row.get("modality") or "CT")
        concept = review.get("concept") or {}
        display = str(concept.get("display") or "finding")
        patient_key = "p_" + hashlib.sha256(study_uid.encode()).hexdigest()[:12]
        measurement = review.get("measurement")
        point_mm = review.get("point_mm")

        if isinstance(measurement, dict):
            quantities = available_quantities(measurement)
            if quantities:
                quantity = quantities[0]
                value = measurement_value(measurement, quantity)
                unit = quantity_unit(quantity)
                if value is not None and unit:
                    tol_val, tol_reason = _DEFAULT_TOLERANCES.get(
                        unit, (max(1.0, abs(float(value)) * 0.1), "10 % of reviewed value.")
                    )
                    hint_point = None
                    if isinstance(point_mm, list) and len(point_mm) == 3:
                        hint_point = (float(point_mm[0]), float(point_mm[1]), float(point_mm[2]))
                    elif isinstance(measurement.get("centroid_mm"), list) and len(measurement["centroid_mm"]) == 3:
                        c = measurement["centroid_mm"]
                        hint_point = (float(c[0]), float(c[1]), float(c[2]))
                    task_id = f"{SITE_PACK_ID}.reviewed-{quantity}.{index:04d}"
                    if task_id not in seen_ids:
                        seen_ids.add(task_id)
                        family = f"reviewed-{quantity.replace('_', '-')}"
                        families.add(family)
                        modalities.add(modality)
                        tasks.append(
                            Task(
                                id=task_id,
                                family=family,
                                skill="measure",
                                modality=modality,
                                study=study_uid,
                                question=(
                                    f"Measure {quantity.replace('_', ' ')} ({unit}) of the "
                                    f"reviewed {display.lower()} per defs/reviewed-measurement.md."
                                ),
                                definition="defs/reviewed-measurement.md",
                                answer=AnswerSpec(kind="scalar", unit=unit, quantity=quantity),
                                tolerance=Tolerance(abs=tol_val, reason=tol_reason),
                                target_hint=(
                                    TargetHint(kind="point", point_mm=hint_point)
                                    if hint_point is not None
                                    else TargetHint(kind="none")
                                ),
                                split="public",
                                patient_key=patient_key,
                            )
                        )
                        answers.append(
                            TaskAnswer(
                                task_id=task_id,
                                kind="scalar",
                                value=float(value),
                                unit=unit,
                                derived_by=f"radion.reading_room.{review['action']}@1",
                                source="reviewed",
                            )
                        )

        if review.get("action") == "accept" and isinstance(point_mm, list) and len(point_mm) == 3:
            pt = (float(point_mm[0]), float(point_mm[1]), float(point_mm[2]))
            task_id = f"{SITE_PACK_ID}.reviewed-locate.{index:04d}"
            if task_id not in seen_ids:
                seen_ids.add(task_id)
                family = "reviewed-locate"
                families.add(family)
                modalities.add(modality)
                tasks.append(
                    Task(
                        id=task_id,
                        family=family,
                        skill="locate",
                        modality=modality,
                        study=study_uid,
                        question=(
                            f"Locate the {display.lower()} in patient millimetres per "
                            "defs/reviewed-location.md."
                        ),
                        definition="defs/reviewed-location.md",
                        answer=AnswerSpec(kind="point"),
                        tolerance=Tolerance(
                            abs=10.0, reason="10 mm hit radius around reviewed coordinate."
                        ),
                        hit_radius_mm=10.0,
                        split="public",
                        patient_key=patient_key,
                    )
                )
                answers.append(
                    TaskAnswer(
                        task_id=task_id,
                        kind="point",
                        point_mm=pt,
                        derived_by="radion.reading_room.accept@1",
                        source="reviewed",
                    )
                )

    if not tasks:
        return None

    meta = PackMeta(
        id=SITE_PACK_ID,
        version="1.0.0",
        title="Site reviewed cases (private)",
        modalities=tuple(sorted(modalities)),
        families=tuple(sorted(families)),
        licences=(
            DatasetLicence(
                name="Site reading-room reviews",
                source="local reading-room review ledger",
                licence="Site-internal (export off by default)",
                commercial_use=False,
                redistribution="none",
                notes="Contains no patient identifiers; stays inside bench_private_dir.",
            ),
        ),
        hidden_fraction=0.0,
    )
    studies_dir = pack_dir / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)
    for task_study_uid in sorted({t.study for t in tasks}):
        (studies_dir / f"{task_study_uid}.json").write_text(
            json.dumps({"local_study_uid": task_study_uid}, indent=2) + "\n",
            encoding="utf-8",
        )

    (pack_dir / PACK_FILE).write_text(yaml.safe_dump(meta.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    (pack_dir / TASKS_FILE).write_text(
        "\n".join(json.dumps(t.model_dump(mode="json"), sort_keys=True) for t in tasks) + "\n",
        encoding="utf-8",
    )
    write_pack_digest(pack_dir)

    ans_dir = site_answers_root(settings)
    ans_dir.mkdir(parents=True, exist_ok=True)
    (ans_dir / ANSWERS_FILE).write_text(
        "\n".join(json.dumps(a.model_dump(mode="json"), sort_keys=True) for a in answers) + "\n",
        encoding="utf-8",
    )
    return load_pack(pack_dir, settings=settings, verify_digest=True)
