"""Session state for the MCP server: studies, evidence, views, measurements.

Loading a study from DICOMweb and measuring a mask are cheap per call but not
free, so a session caches a small number of studies (volumes are ~100 MB each)
and remembers the views, masks and measurements it produced. A
``measurement_id`` an agent passes back to ``propose_finding`` refers to one of
those cached objects.

Three things this module is responsible for that are easy to get wrong:

* **study scoping** — a measurement id from one study is not valid in another;
* **the data class** (ADR 0014) — a study that is not public over MCP needs the
  operator opt-in, and burned-in text blocks it even with the opt-in;
* **the benchmark run** (``docs/BENCH-SPEC.md`` 3) — every tool call inside an
  open run goes to the ledger, and a hint tool is refused in a no-hints run.

The last one is delegated through a small callback so the harness does not import
the benchmark package and the benchmark does not own the harness.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from radion.config import Settings, get_settings
from radion.harness.evidence import mask_measurement, observation_mask
from radion.harness.measure import MaskMeasurement
from radion.harness.render import ViewDescriptor, ViewRequest, render
from radion.harness.segment import SegmentationResult, SegmentRequest, segment_region
from radion.harness.target import HarnessError, HarnessTarget, load_target
from radion.service import open_source
from radion.storage.artifacts import ArtifactStore
from radion.storage.db import Store

MAX_CACHED_STUDIES = 2

DataClass = Literal["public", "restricted"]


class StudyRefused(HarnessError):
    """A study that may not be served over MCP, with the rule and the way through."""

    def __init__(self, code: str, message: str, *, setting: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.setting = setting

    def as_error(self) -> dict:
        payload: dict = {"code": self.code, "message": str(self)}
        if self.setting:
            payload["setting"] = self.setting
        return payload


@dataclass(frozen=True)
class KeyImage:
    """A view marked for the report, with the measurements it shows."""

    key_image_id: str
    study_uid: str
    view_id: str
    artifact: str
    measurement_ids: tuple[str, ...]
    note: str | None = None

    def as_dict(self) -> dict:
        return {
            "key_image_id": self.key_image_id,
            "study_uid": self.study_uid,
            "view_id": self.view_id,
            "artifact": self.artifact,
            "measurement_ids": list(self.measurement_ids),
            "note": self.note,
        }


class HarnessSession:
    """What the MCP tools share: stores, caches and the current settings."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: Store | None = None,
        artifacts: ArtifactStore | None = None,
        target_loader: Callable[[str], HarnessTarget] | None = None,
        evidence_loader: Callable[[str], dict | None] | None = None,
        data_class: Callable[[str], DataClass] | None = None,
        pack_resolver: Callable[[str, str | None], HarnessTarget | None] | None = None,
        on_call: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or Store(self.settings.database_url)
        self.artifacts = artifacts or ArtifactStore(self.settings.artifacts_dir)
        self._target_loader = target_loader
        self._evidence_loader = evidence_loader
        self._data_class = data_class
        self._pack_resolver = pack_resolver
        self._on_call = on_call
        self._targets: OrderedDict[str, HarnessTarget] = OrderedDict()
        # Fingerprint of the folder a cached target was read from: a study
        # re-uploaded into the same folder must not be served from the cache.
        self._target_stamps: dict[str, tuple] = {}
        self._evidence: dict[str, dict] = {}
        self._evidence_bundle: dict[str, str | None] = {}
        self._views: dict[tuple[str, str], ViewDescriptor] = {}
        self._study_views: dict[str, set[str]] = {}
        self._view_owners: dict[str, set[tuple[str, str]]] = {}
        # Set by the agent runner while a remote model reads; see guard().
        self.remote_model = False
        self._marks: dict[tuple[str, str], dict] = {}
        self._measurements: dict[str, Any] = {}
        self._measurement_study: dict[str, str] = {}
        self._measurement_sources: dict[str, frozenset[str]] = {}
        self._masks: dict[tuple[str, str], str] = {}
        self._mask_arrays: dict[tuple[str, str], Any] = {}
        self._key_images: dict[str, KeyImage] = {}
        self._hinted: set[str] = set()
        self._jobs: dict[str, dict] = {}
        self._job_studies: dict[str, str] = {}
        self.data_class_override: dict[str, DataClass] = {}

    # -- data class (ADR 0014) --------------------------------------------
    def data_class(self, study_uid: str) -> DataClass:
        override = self.data_class_override.get(study_uid)
        if override:
            return override
        if self._data_class is not None:
            return self._data_class(study_uid)
        if self._pack_resolver is not None:
            from radion.bench.runtime import StudyMissing

            try:
                in_pack = self._pack_resolver(study_uid, None) is not None
            except StudyMissing:
                in_pack = True
            if in_pack:
                # Task-pack studies are public by construction: they ship with the
                # pack, they are published datasets, and B1 runs on them with no
                # opt-in (ADR 0014).
                return "public"
        try:
            if self.store.healthy():
                row = self.store.get_study(study_uid)
                if row and row.get("data_class") == "public":
                    return "public"
        except Exception:  # noqa: BLE001
            pass
        return "restricted"

    def guard(
        self, study_uid: str, *, check_pixels: bool = True, series_uid: str | None = None,
    ) -> None:
        """Refuse a study that may not be served, naming the rule and the setting.

        Public studies are served to any client without a pixel check (ADR 0014
        rule 2), except while ``remote_model`` is set: pixels then go to a remote
        model, and every rendered series gets the burned-in check.
        """
        public = self.data_class(study_uid) == "public"
        if public and not self.remote_model:
            return
        if not public and not self.settings.mcp_allow_restricted:
            raise StudyRefused(
                "restricted_study",
                (
                    f"study {study_uid} is not a public study, so it is not served over MCP "
                    "until the operator opts in: this is ADR 0014's rule, because rendered "
                    "pixels leave the machine and an agent's model may be remote."
                ),
                setting="RADION_MCP_ALLOW_RESTRICTED",
            )
        if not check_pixels:
            return
        try:
            target = self.target(study_uid, series_uid=series_uid)
        except HarnessError:
            return
        burned_in = _burned_in_flag(target)
        if burned_in:
            raise StudyRefused(
                "burned_in_text",
                (
                    f"study {study_uid} may carry burned-in text ({burned_in}), so it is "
                    "refused even with the opt-in. A de-identified copy with "
                    "BurnedInAnnotation=NO is the way through; radion does not de-identify."
                ),
                setting="RADION_MCP_ALLOW_RESTRICTED",
            )

    def note_hint(self, study_uid: str) -> None:
        self._hinted.add(study_uid)

    # -- jobs -------------------------------------------------------------
    def start_job(self, tool: str, work: Callable[[], Any], *, study_uid: str | None = None) -> dict:
        """Run a slow tool and keep its result under a job id.

        A model-backed or whole-organ tool can outlive a client's timeout. The
        tool returns ``{job_id, status}`` immediately and ``get_job`` returns the
        result when it is there. It runs in the server process on purpose: a
        separate worker would need its own queue, and this is one workstation.
        """
        job_id = f"job_{hashlib.sha256(f'{tool}{time.time()}'.encode()).hexdigest()[:16]}"
        self._jobs[job_id] = {"job_id": job_id, "tool": tool, "status": "running"}
        if study_uid is not None:
            self._job_studies[job_id] = study_uid
        try:
            result = work()
        except Exception as exc:  # noqa: BLE001 - the job carries the failure
            self._jobs[job_id].update({"status": "error", "error": str(exc)})
            return {"job_id": job_id, "status": "error", "error": str(exc)}
        self._jobs[job_id].update({"status": "done", "result": result})
        return {"job_id": job_id, "status": "done", "result": result}

    def job(self, job_id: str) -> dict:
        job = self._jobs.get(job_id)
        if job is None:
            raise HarnessError(f"unknown job {job_id!r}")
        # The study may have been reclassified since the job ran: check again on every read.
        study_uid = self._job_studies.get(job_id)
        if study_uid is not None:
            self.guard(study_uid, check_pixels=False)
        return job

    # -- studies ----------------------------------------------------------
    def target(self, study_uid: str, *, series_uid: str | None = None) -> HarnessTarget:
        cache_key = f"{study_uid}::{series_uid}" if series_uid else study_uid
        if cache_key in self._targets:
            stamp = self._target_stamps.get(cache_key)
            if stamp is None or _folder_stamp(stamp[0]) == stamp:
                self._targets.move_to_end(cache_key)
                return self._targets[cache_key]
            # The folder changed under the cache (a re-upload): read it again.
            self._targets.pop(cache_key, None)
            self._target_stamps.pop(cache_key, None)
        if self._target_loader is not None:
            loaded = self._target_loader(study_uid)
            if series_uid is None or loaded.series.series_uid == series_uid:
                self._targets[cache_key] = loaded
                return loaded
        pack_target = None
        if self._pack_resolver is not None:
            from radion.bench.runtime import StudyMissing

            try:
                pack_target = self._pack_resolver(study_uid, series_uid)
            except StudyMissing as exc:
                raise HarnessError(str(exc)) from exc
        if pack_target is not None:
            # A study inside a task pack is served from the pack, not from the
            # archive: a public pack must work on a machine with no PACS, and the
            # benchmark's whole point is that it needs no infrastructure.
            target = pack_target
        else:
            from radion.service import _contained_study_dir, _matching_directory

            # The uid comes from a tool call: it must not walk out of the
            # studies folder, and the folder must hold the study it is named for.
            local_dir = _contained_study_dir(self.settings.work_dir / "local_studies", study_uid)
            if local_dir is not None:
                try:
                    source = _matching_directory(local_dir, study_uid)
                except Exception as exc:  # noqa: BLE001 - ServiceError or an unreadable folder
                    raise HarnessError(str(exc)) from exc
                target = load_target(source, series_uid=series_uid)
                self._target_stamps[cache_key] = _folder_stamp(local_dir)
            else:
                target = load_target(
                    open_source("dicomweb", study_uid, self.settings), series_uid=series_uid
                )
        self._targets[cache_key] = target
        while len(self._targets) > MAX_CACHED_STUDIES:
            evicted, _ = self._targets.popitem(last=False)
            self._target_stamps.pop(evicted, None)
        return target

    def forget(self, study_uid: str) -> None:
        """Drop the cached images and evidence for a study that changed."""
        for key in [k for k in self._targets if k == study_uid or k.startswith(f"{study_uid}::")]:
            self._targets.pop(key, None)
            self._target_stamps.pop(key, None)
        self._evidence.pop(study_uid, None)
        self._evidence_bundle.pop(study_uid, None)

    def is_pack_study(self, study_uid: str) -> bool:
        if self._pack_resolver is None:
            return False
        from radion.bench.runtime import StudyMissing

        try:
            return self._pack_resolver(study_uid, None) is not None
        except StudyMissing:
            return True

    def evidence(self, study_uid: str) -> dict:
        if self._evidence_loader is not None:
            if study_uid not in self._evidence:
                payload = self._evidence_loader(study_uid)
                if not payload:
                    raise HarnessError(
                        f"study {study_uid} has no analysis; analyse it before calling the harness"
                    )
                self._evidence[study_uid] = payload
            return self._evidence[study_uid]

        run = self.store.latest_run(study_uid)
        if not run or not run.get("evidence"):
            raise HarnessError(
                f"study {study_uid} has no analysis; analyse it before calling the harness"
            )
        bundle_id = run.get("bundle_id")
        if study_uid in self._evidence and self._evidence_bundle.get(study_uid) == bundle_id:
            return self._evidence[study_uid]
        self._evidence[study_uid] = dict(run["evidence"])
        self._evidence_bundle[study_uid] = bundle_id
        return self._evidence[study_uid]

    # -- views ------------------------------------------------------------
    def views_dir(self) -> Path:
        return self.settings.work_dir / "views"

    def remember_view(self, study_uid: str, view: ViewDescriptor) -> ViewDescriptor:
        # Each tile of an MPR is a view of its own: measure on it by its view_id.
        for tile in view.tiles if view.plane == "mpr" else ():
            self.remember_view(study_uid, ViewDescriptor.model_validate(tile["descriptor"]))
        # Keyed by (study, view_id): two studies can render byte-identical PNGs,
        # and one must not evict the other's descriptor.
        self._views[(study_uid, view.view_id)] = view
        self._study_views.setdefault(study_uid, set()).add(view.view_id)
        self._view_owners.setdefault(view.artifact, set()).add((study_uid, view.series_uid))
        for mark in view.marks:
            self._marks[(study_uid, mark["mark_id"])] = mark
        return view

    def may_read_view(self, artifact: str) -> bool:
        for study_uid, series_uid in self._view_owners.get(artifact, ()):
            try:
                self.guard(study_uid, series_uid=series_uid)
            except StudyRefused:
                continue
            return True
        return False

    def view(self, study_uid: str, view_id: str) -> ViewDescriptor:
        stored = self._views.get((study_uid, view_id))
        if stored is None:
            raise HarnessError(f"unknown view {view_id!r} for this study; render it first")
        return stored

    def known_view_ids(self, study_uid: str) -> set[str]:
        return set(self._study_views.get(study_uid, ()))

    def mark_points(
        self, study_uid: str, mark_ids: tuple[str, ...]
    ) -> tuple[tuple[float, float, float], ...]:
        points = []
        for mark_id in mark_ids:
            mark = self._marks.get((study_uid, mark_id))
            if mark is None:
                raise HarnessError(
                    f"unknown mark {mark_id!r} for this study; render a view with marks first"
                )
            points.append(tuple(float(value) for value in mark["point_mm"]))
        return tuple(points)

    def render(
        self,
        study_uid: str,
        request: ViewRequest,
        *,
        overlay_observation: str | None = None,
        series_uid: str | None = None,
    ) -> ViewDescriptor:
        target = self.target(study_uid, series_uid=series_uid)
        overlay = None
        artifact_id = ""
        label = ""
        if overlay_observation:
            labels, ref = observation_mask(
                self.evidence(study_uid), overlay_observation, self.artifacts
            )
            segment = ref.get("segment_number")
            overlay = labels == segment if segment is not None else labels.astype(bool)
            artifact_id = ref["artifact_id"]
            label = str(ref.get("label") or "")
        view = render(
            target,
            request,
            self.views_dir(),
            overlay_mask=overlay,
            overlay_artifact_id=artifact_id,
            overlay_label=label,
        )
        return self.remember_view(study_uid, view)

    def render_with_mask(
        self,
        study_uid: str,
        request: ViewRequest,
        mask: Any,
        mask_id: str,
        *,
        series_uid: str | None = None,
    ) -> ViewDescriptor:
        view = render(
            target := self.target(study_uid, series_uid=series_uid),
            request,
            self.views_dir(),
            overlay_mask=mask,
            overlay_artifact_id=mask_id,
            overlay_label="mask",
        )
        del target
        return self.remember_view(study_uid, view)

    # -- masks ------------------------------------------------------------
    def own_mask(self, study_uid: str, artifact_id: str) -> None:
        """Record that this session made ``artifact_id`` for ``study_uid``."""
        if artifact_id:
            self._masks[(study_uid, artifact_id.removeprefix("sha256:"))] = artifact_id

    def remember_mask(self, study_uid: str, mask_id: str, mask: Any) -> str:
        self._masks[(study_uid, mask_id)] = mask_id
        self._mask_arrays[(study_uid, mask_id)] = mask
        return mask_id

    def mask_array(self, study_uid: str, mask_id: str):
        key = (study_uid, mask_id)
        if key in self._mask_arrays:
            return self._mask_arrays[key], mask_id
        artifact_id = mask_id if mask_id.startswith("sha256:") else f"sha256:{mask_id}"
        if not self._mask_belongs_to(study_uid, artifact_id):
            raise HarnessError(
                f"unknown mask {mask_id!r} for this study; segment it first in this session "
                "(a mask made for another study cannot be measured here)"
            )
        try:
            array = self.artifacts.load_array(artifact_id)
        except Exception as exc:  # noqa: BLE001
            raise HarnessError(
                f"unknown mask {mask_id!r} for this study; segment it first in this session "
                f"({exc})"
            ) from exc
        self._mask_arrays[key] = array
        self._masks[key] = artifact_id
        return array, artifact_id

    def _mask_belongs_to(self, study_uid: str, artifact_id: str) -> bool:
        """Was this mask made in this session for this study, or by its analysis?"""
        bare = artifact_id.removeprefix("sha256:")
        for (owner, known), value in self._masks.items():
            if owner == study_uid and bare in (known.removeprefix("sha256:"), str(value).removeprefix("sha256:")):
                return True
        try:
            bundle = self.evidence(study_uid)
        except Exception:  # noqa: BLE001 - no analysis means no analysis masks
            return False
        for observation in (bundle or {}).get("observations") or ():
            mask = ((observation or {}).get("geometry") or {}).get("mask") or {}
            if str(mask.get("artifact_id") or "").removeprefix("sha256:") == bare:
                return True
        return False

    def any_mask(
        self, study_uid: str, mask_id: str | None, observation_id: str | None
    ) -> tuple[Any, str]:
        if mask_id:
            return self.mask_array(study_uid, mask_id)
        if observation_id:
            return self.observation_mask_array(study_uid, observation_id)
        raise HarnessError(
            "give mask_id (a mask you made) or observation_id (a mask the analysis made)"
        )

    # -- measurements -----------------------------------------------------
    def remember_measurement(
        self, study_uid: str, measurement: Any, *, sources: frozenset[str] | None = None,
    ) -> str:
        # The study is part of the key: identical payloads from two studies must
        # not collide and reassign ownership.
        payload = json.dumps(
            {
                "study_uid": study_uid,
                **({"sources": sorted(sources)} if sources else {}),
                "measurement": measurement.model_dump(mode="json")
                if hasattr(measurement, "model_dump")
                else measurement,
            },
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
        measurement_id = f"meas_{digest}"
        # A measurement made on a mask carries the mask's artifact id; restoring
        # the measurement (a resumed run) restores that ownership too.
        artifact_id = (
            measurement.get("artifact_id")
            if isinstance(measurement, dict)
            else getattr(measurement, "artifact_id", None)
        )
        if isinstance(artifact_id, str) and artifact_id:
            self.own_mask(study_uid, artifact_id)
        self._measurements[measurement_id] = measurement
        self._measurement_study[measurement_id] = study_uid
        self._measurement_sources[measurement_id] = sources or frozenset({study_uid})
        return measurement_id

    def measurement_sources(self, measurement_ids: tuple[str, ...]) -> frozenset[str]:
        return frozenset().union(*(self._measurement_sources[mid] for mid in measurement_ids))

    def measurement(self, study_uid: str, measurement_id: str) -> Any:
        if (
            measurement_id not in self._measurements
            or self._measurement_study.get(measurement_id) != study_uid
        ):
            raise HarnessError(
                f"unknown measurement {measurement_id!r} for this study; "
                "measure it first in this session"
            )
        return self._measurements[measurement_id]

    def lookup_measurement(self, measurement_id: str, study_uid: str | None = None) -> Any:
        if measurement_id not in self._measurements:
            raise HarnessError(
                f"unknown measurement {measurement_id!r}; measure it first in this session"
            )
        owner = self._measurement_study.get(measurement_id)
        if study_uid is not None and owner != study_uid:
            raise HarnessError(
                f"measurement {measurement_id!r} belongs to another study; ids are scoped"
            )
        for source in self._measurement_sources[measurement_id]:
            self.guard(source, check_pixels=False)
        return self._measurements[measurement_id]

    def measurement_table(self, study_uid: str | None = None) -> list[dict]:
        rows = []
        for measurement_id, measurement in self._measurements.items():
            owner = self._measurement_study.get(measurement_id)
            if study_uid and owner != study_uid:
                continue
            try:
                for source in self._measurement_sources[measurement_id]:
                    self.guard(source, check_pixels=False)
            except StudyRefused:
                continue
            payload = (
                measurement.model_dump(mode="json")
                if hasattr(measurement, "model_dump")
                else dict(measurement)
            )
            rows.append(
                {
                    "measurement_id": measurement_id,
                    "study_uid": owner,
                    "kind": payload.get("kind"),
                    "value": _table_value(payload),
                    "unit": _table_unit(payload),
                    "view_id": payload.get("view_id"),
                    "summary": payload.get("summary") if isinstance(payload.get("summary"), str) else None,
                }
            )
        return rows

    # -- segmentation -----------------------------------------------------
    def segment(self, target: HarnessTarget, request: SegmentRequest) -> SegmentationResult:
        result = segment_region(target, request, self.artifacts)
        self.remember_mask(
            target.study.study_uid,
            result.artifact_id,
            self.artifacts.load_array(result.artifact_id),
        )
        return result

    def mask_for_observation(self, study_uid: str, observation_id: str) -> MaskMeasurement:
        return mask_measurement(
            self.evidence(study_uid),
            observation_id,
            self.target(study_uid).geometry,
            self.artifacts,
        )

    def observation_mask_array(self, study_uid: str, observation_id: str):
        labels, ref = observation_mask(self.evidence(study_uid), observation_id, self.artifacts)
        segment = ref.get("segment_number")
        mask = labels == segment if segment is not None else labels.astype(bool)
        return mask, ref["artifact_id"]

    # -- key images and export --------------------------------------------
    def save_key_image(
        self,
        study_uid: str,
        view: ViewDescriptor,
        *,
        measurement_ids: tuple[str, ...] = (),
        note: str | None = None,
    ) -> dict:
        for measurement_id in measurement_ids:
            self.measurement(study_uid, measurement_id)
        digest = hashlib.sha256(
            json.dumps([study_uid, view.view_id, sorted(measurement_ids)]).encode()
        ).hexdigest()[:16]
        key_image = KeyImage(
            key_image_id=f"key_{digest}",
            study_uid=study_uid,
            view_id=view.view_id,
            artifact=view.artifact,
            measurement_ids=tuple(measurement_ids),
            note=note,
        )
        self._key_images[key_image.key_image_id] = key_image
        return key_image.as_dict()

    def key_images(self, study_uid: str) -> list[dict]:
        return [
            image.as_dict()
            for image in self._key_images.values()
            if image.study_uid == study_uid
        ]

    def export_annotations(
        self,
        study_uid: str,
        *,
        measurement_ids: tuple[str, ...] = (),
        mask_ids: tuple[str, ...] = (),
        stow: bool = False,
        output_dir: Path | None = None,
    ) -> dict:
        """Write the agent's work back as standard DICOM SR and SEG."""
        from radion.service import annotations_for

        resolved_measurements: list[tuple[str, dict]] = []
        for mid in measurement_ids:
            m_obj = self.measurement(study_uid, mid)
            payload = m_obj.model_dump(mode="json") if hasattr(m_obj, "model_dump") else dict(m_obj)
            # A distance or angle has no phase of its own: it was drawn on a view, which has.
            view_id = payload.get("view_id")
            if view_id and (study_uid, view_id) in self._views:
                view = self._views[(study_uid, view_id)]
                if payload.get("phase") is None:
                    payload["phase"] = view.phase
                if view.series_uid != self.target(study_uid).series.series_uid:
                    raise HarnessError("Export requires measurements drawn on the primary series.")
            resolved_measurements.append((mid, payload))
        resolved_masks: list[str] = []
        for mask_id in mask_ids:
            _, art_id = self.mask_array(study_uid, mask_id)
            resolved_masks.append(art_id)
        # A mask exported on its own carries its time point in the measurement that made it.
        from radion.service import refuse_off_phase

        bare = {a.removeprefix("sha256:") for a in resolved_masks}
        refuse_off_phase(resolved_measurements)
        refuse_off_phase(
            [
                (mid, m.model_dump(mode="json"))
                for mid, m in self._measurements.items()
                if getattr(m, "kind", None) == "mask"
                and self._measurement_study.get(mid) == study_uid
                and str(getattr(m, "artifact_id", "")).removeprefix("sha256:") in bare
            ]
        )
        return annotations_for(
            study_uid,
            self.settings,
            measurement_ids=list(measurement_ids),
            mask_ids=resolved_masks,
            measurements=resolved_measurements,
            stow=stow,
            output_dir=output_dir,
        )


def _burned_in_flag(target: HarnessTarget) -> str | None:
    """ADR 0014 rule 4: missing on modalities where burned-in text is routine."""
    mod_code = str(getattr(target.series.modality, "value", target.series.modality)).upper()
    if not target.instances:  # pragma: no cover - a volume always has instances
        return None
    # The ingest path does not retain the attribute, so the conservative rule
    # applies: a modality that routinely carries burned-in text is treated as if
    # it did, and everything else is treated as announced.
    if mod_code in ("US", "SC", "XA"):
        return f"{mod_code} routinely carries burned-in text"
    return None


def _table_value(payload: dict) -> float | None:
    for key in (
        "long_mm",
        "mm",
        "equivalent_diameter_mm",
        "volume_mm3",
        "area_mm2",
        "mean",
        "value",
        "degrees",
        "absolute",
        "peak",
    ):
        value = payload.get(key)
        if isinstance(value, int | float):
            return float(value)
    return None


def _table_unit(payload: dict) -> str:
    kind = payload.get("kind")
    return {
        "mask": "mm3",
        "distance": "mm",
        "bidimensional": "mm",
        "area": "mm2",
        "roi": str(payload.get("unit") or "HU"),
        "ratio": "ratio",
        "angle": "deg",
        "cobb": "deg",
        "profile": str(payload.get("unit") or "HU"),
        "probe": str(payload.get("unit") or "HU"),
        "time_curve": str(payload.get("unit") or "HU"),
        "histogram": str(payload.get("unit") or "HU"),
        "change": str(payload.get("unit") or ""),
        "calculation": str(payload.get("unit") or ""),
    }.get(str(kind), "")


def _folder_stamp(folder: Path) -> tuple:
    """What a study folder holds, cheaply: each file's name, size and mtime."""
    entries: list[tuple[str, int, int]] = []
    try:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                info = path.stat()
                entries.append((str(path.relative_to(folder)), info.st_size, info.st_mtime_ns))
    except OSError:
        entries.append(("<unreadable>", 0, 0))
    return (folder, tuple(entries))
