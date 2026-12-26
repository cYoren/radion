"""Reading-room backend helpers: palette dispatch, SSE stream, report builder, scorecard."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from radion.agent.runner import _serialise_tool_output
from radion.bench.ledger import JsonlLedger, Ledger, open_ledger
from radion.bench.models import BenchCall, BenchRun, Task
from radion.bench.pack import PackError, load_pack
from radion.bench.service import open_service
from radion.bench.site_pack import SITE_PACK_ID, site_pack_root
from radion.config import Settings
from radion.harness.target import HarnessError
from radion.harness.templates import available as available_templates
from radion.harness.templates import get_template
from radion.mcp.session import HarnessSession, StudyRefused
from radion.mcp.tools import HarnessTools, ToolRefusal, WritesDisabled
from radion.service import ServiceError
from radion.storage.db import Store

PALETTE_ALLOWED_TOOLS = frozenset(
    {
        "get_study",
        "list_series",
        "get_acquisition",
        "classify_series",
        "get_dose",
        "check_quality",
        "find_landmarks",
        "map_point",
        "find_extreme",
        "render_view",
        "measure_distance",
        "measure_bidimensional",
        "measure_angle",
        "measure_cobb",
        "measure_area",
        "measure_roi",
        "measure_ratio",
        "measure_mask",
        "measure_profile",
        "measure_histogram",
        "measure_probe",
        "measure_time_curve",
        "measure_change",
        "segment_region",
        "segment_threshold",
        "segment_shape",
        "edit_mask",
        "list_calculators",
        "calculate",
        "get_evidence",
        "list_measurements",
        "get_template",
        "save_key_image",
        "export_annotations",
    }
)


def _pt3(val: Any) -> tuple[float, float, float] | None:
    if val is None:
        return None
    return (float(val[0]), float(val[1]), float(val[2]))


def invoke_palette_tool(
    session: HarnessSession,
    study_uid: str,
    tool_name: str,
    payload: dict[str, Any],
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Dispatch a hand-instrument call to the exact :class:`HarnessTools` method."""
    if tool_name not in PALETTE_ALLOWED_TOOLS:
        raise ValueError(f"unknown or disallowed instrument {tool_name!r}")

    tools = HarnessTools(session)
    args = dict(payload)

    if tool_name == "export_annotations":
        stow = bool(args.pop("stow", True))
        req_meas_ids = [str(m) for m in (args.get("measurement_ids") or ()) if m]
        req_mask_ids = [str(m) for m in (args.get("mask_ids") or ()) if m]
        return session.export_annotations(
            study_uid,
            measurement_ids=tuple(req_meas_ids),
            mask_ids=tuple(req_mask_ids),
            stow=stow,
            output_dir=output_dir,
        )

    if tool_name in ("list_calculators",):
        return _serialise_tool_output(tools.list_calculators())
    if tool_name == "get_template":
        return tools.get_template(
            exam_type=str(args.get("exam_type") or "chest_ct"),
            language=str(args.get("language") or "en"),
        )
    if tool_name == "calculate":
        inputs = {
            str(role): tuple(str(i) for i in ids)
            for role, ids in (args.get("inputs") or {}).items()
        }
        return _serialise_tool_output(
            tools.calculate(str(args["name"]), inputs, version=args.get("version"))
        )

    # Convert JSON array coordinates to the exact tuple types HarnessTools expects.
    if tool_name == "render_view":
        view, _path = tools.render_view(
            study_uid,
            slice_index=args.get("slice_index"),
            window=str(args.get("window") or "auto"),
            center_mm=_pt3(args.get("center_mm")),
            size_mm=(float(args["size_mm"][0]), float(args["size_mm"][1]))
            if args.get("size_mm")
            else None,
            out_size=int(args.get("out_size") or 768),
            overlay_observation=args.get("overlay_observation"),
            overlay_mask_id=args.get("overlay_mask_id"),
            plane=str(args.get("plane") or "axial"),
            position_mm=float(args["position_mm"]) if args.get("position_mm") is not None else None,
            slab_mode=args.get("slab_mode"),
            slab_thickness_mm=float(args["slab_thickness_mm"])
            if args.get("slab_thickness_mm") is not None
            else None,
            montage_start=args.get("montage_start"),
            montage_stop=args.get("montage_stop"),
            montage_count=args.get("montage_count"),
            grid_mm=float(args["grid_mm"]) if args.get("grid_mm") is not None else None,
            marks_mm=tuple(_pt3(p) for p in (args.get("marks_mm") or ()) if p is not None),  # type: ignore[misc]
            marks=args.get("marks"),
            zoom_on=args.get("zoom_on"),
            series_uid=args.get("series_uid"),
            phase=int(args["phase"]) if args.get("phase") is not None else None,
            point_mm=_pt3(args.get("point_mm")),
        )
        out = view.model_dump(mode="json")
        out["view_url"] = f"/agent/views/{view.artifact}"
        return out

    if tool_name == "measure_distance":
        return _serialise_tool_output(
            tools.measure_distance(
                study_uid,
                p1=_pt3(args.get("p1")),
                p2=_pt3(args.get("p2")),
                frame=str(args.get("frame") or "patient"),
                view_id=args.get("view_id"),
                mark_ids=tuple(args.get("mark_ids") or ()),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "measure_bidimensional":
        pts_raw = args.get("points")
        pts = tuple(_pt3(p) for p in pts_raw if p is not None) if pts_raw else None
        return _serialise_tool_output(
            tools.measure_bidimensional(
                study_uid,
                mask_id=args.get("mask_id"),
                observation_id=args.get("observation_id"),
                slice_index=args.get("slice_index"),
                view_id=args.get("view_id"),
                points=pts,  # type: ignore[arg-type]
                frame=str(args.get("frame") or "patient"),
                mark_ids=tuple(args.get("mark_ids") or ()),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "measure_angle":
        return _serialise_tool_output(
            tools.measure_angle(
                study_uid,
                p1=_pt3(args.get("p1")),
                vertex=_pt3(args.get("vertex")),
                p2=_pt3(args.get("p2")),
                frame=str(args.get("frame") or "patient"),
                view_id=args.get("view_id"),
                mark_ids=tuple(args.get("mark_ids") or ()),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "measure_cobb":
        l1 = args.get("line1")
        l2 = args.get("line2")
        return _serialise_tool_output(
            tools.measure_cobb(
                study_uid,
                line1=(_pt3(l1[0]), _pt3(l1[1])) if l1 and len(l1) == 2 else None,  # type: ignore[arg-type]
                line2=(_pt3(l2[0]), _pt3(l2[1])) if l2 and len(l2) == 2 else None,  # type: ignore[arg-type]
                frame=str(args.get("frame") or "patient"),
                view_id=args.get("view_id"),
                mark_ids=tuple(args.get("mark_ids") or ()),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "measure_roi":
        return _serialise_tool_output(
            tools.measure_roi(
                study_uid,
                observation_id=args.get("observation_id"),
                center_mm=_pt3(args.get("center_mm")),
                radius_mm=float(args["radius_mm"]) if args.get("radius_mm") is not None else None,
                mask_id=args.get("mask_id"),
                series_uid=args.get("series_uid"),
                phase=int(args["phase"]) if args.get("phase") is not None else None,
            )
        )

    if tool_name == "measure_probe":
        return _serialise_tool_output(
            tools.measure_probe(
                study_uid,
                point_mm=_pt3(args.get("point_mm")),  # type: ignore[arg-type]
                series_uid=args.get("series_uid"),
                phase=int(args["phase"]) if args.get("phase") is not None else None,
                view_id=args.get("view_id"),
            )
        )

    if tool_name == "measure_time_curve":
        return _serialise_tool_output(
            tools.measure_time_curve(
                study_uid,
                mask_id=args.get("mask_id"),
                center_mm=_pt3(args.get("center_mm")),
                radius_mm=float(args["radius_mm"]) if args.get("radius_mm") is not None else None,
                direction=str(args.get("direction") or "up"),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "measure_area":
        return _serialise_tool_output(
            tools.measure_area(
                study_uid,
                observation_id=args.get("observation_id"),
                mask_id=args.get("mask_id"),
                slice_index=args.get("slice_index"),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "measure_ratio":
        return _serialise_tool_output(
            tools.measure_ratio(
                study_uid,
                numerator=args.get("numerator"),
                denominator=args.get("denominator"),
                label=args.get("label"),
                view_id=args.get("view_id"),
                numerator_measurement_id=args.get("numerator_measurement_id"),
                denominator_measurement_id=args.get("denominator_measurement_id"),
            )
        )

    if tool_name == "measure_profile":
        return _serialise_tool_output(
            tools.measure_profile(
                study_uid,
                p1=_pt3(args.get("p1")),
                p2=_pt3(args.get("p2")),
                frame=str(args.get("frame") or "patient"),
                width_mm=float(args.get("width_mm") or 0.0),
                view_id=args.get("view_id"),
                mark_ids=tuple(args.get("mark_ids") or ()),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "segment_region":
        seed_vox = args.get("seed_voxel")
        return _serialise_tool_output(
            tools.segment_region(
                study_uid,
                hu_min=float(args.get("hu_min", -300.0)),
                hu_max=float(args.get("hu_max", 300.0)),
                seed_mm=_pt3(args.get("seed_mm")),
                seed_voxel=(int(seed_vox[0]), int(seed_vox[1]), int(seed_vox[2]))
                if seed_vox
                else None,
                max_radius_mm=float(args.get("max_radius_mm", 25.0)),
                label=str(args.get("label") or "hand seed mask"),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "segment_threshold":
        bbox = args.get("bbox_mm")
        conn = args.get("connected_to")
        return _serialise_tool_output(
            tools.segment_threshold(
                study_uid,
                min=float(args["min"]),
                max=float(args["max"]),
                bbox_mm=(_pt3(bbox[0]), _pt3(bbox[1])) if bbox and len(bbox) == 2 else None,  # type: ignore[arg-type]
                within_mask_id=args.get("within_mask_id"),
                connected_to=(int(conn[0]), int(conn[1]), int(conn[2])) if conn else None,
                label=str(args.get("label") or "threshold mask"),
                series_uid=args.get("series_uid"),
            )
        )

    if tool_name == "map_point":
        return tools.map_point(
            study_uid,
            point=_pt3(args.get("point")),
            from_series=args.get("from_series"),
            to_series=args.get("to_series"),
            frame=str(args.get("frame") or "patient"),
            mark_id=args.get("mark_id"),
        )

    if tool_name == "find_extreme":
        return tools.find_extreme(
            study_uid,
            mask_id=args.get("mask_id"),
            observation_id=args.get("observation_id"),
            what=str(args.get("what") or "largest_section"),
            plane=str(args.get("plane") or "axial"),
            series_uid=args.get("series_uid"),
        )

    method_name = "landmarks" if tool_name == "find_landmarks" else tool_name
    fn = getattr(tools, method_name)
    args["study_uid"] = study_uid
    return _serialise_tool_output(fn(**args))


def default_exam_type(study_row: dict | None) -> str:
    modality = str((study_row or {}).get("modality") or "CT").upper()
    if modality in ("CR", "DX"):
        return "chest_radiograph"
    if modality == "MR":
        return "chest_ct_mr"
    return "chest_ct"


def _section_for_concept(exam_type: str, concept_display: str) -> str:
    lower = concept_display.lower()
    if exam_type == "chest_radiograph":
        if "cardiomegal" in lower or "heart" in lower or "mediastin" in lower:
            return "cardiomediastinal"
        if "effusion" in lower or "pneumothorax" in lower or "pleur" in lower:
            return "pleura"
        return "lungs"
    if any(w in lower for w in ("aorta", "artery", "lymph", "mediastin", "heart")):
        return "mediastinum"
    if any(w in lower for w in ("pleur", "bone", "rib", "wall")):
        return "pleura_and_wall"
    return "lungs"


def _format_measurement_summary(m: dict) -> str:
    kind = m.get("kind")
    if kind == "bidimensional" and "long_mm" in m and "short_mm" in m:
        return f"{float(m['long_mm']):.1f} × {float(m['short_mm']):.1f} mm"
    if kind == "distance" and "mm" in m:
        return f"{float(m['mm']):.1f} mm"
    if kind == "mask" and "equivalent_diameter_mm" in m:
        return (
            f"{float(m['equivalent_diameter_mm']):.1f} mm eq. diameter "
            f"({float(m.get('volume_mm3', 0.0)):.0f} mm³)"
        )
    if kind == "roi" and "mean" in m:
        return f"mean {float(m['mean']):.1f} {m.get('unit') or 'HU'}"
    if kind == "area" and "area_mm2" in m:
        return f"{float(m['area_mm2']):.1f} mm²"
    if kind in ("angle", "cobb") and "degrees" in m:
        return f"{float(m['degrees']):.1f}°"
    if kind == "ratio" and "value" in m:
        return f"ratio {float(m['value']):.3f}"
    if "value" in m:
        return f"{m['value']} {m.get('unit') or ''}".strip()
    return "measured"


def build_study_report_draft(
    *,
    store: Store,
    ledger: Ledger,
    study_uid: str,
    exam_type: str | None = None,
    language: str = "en",
    run_id: str | None = None,
) -> dict:
    """Assemble a linked report from reviewed/agent findings and the YAML template."""
    study_row = store.get_study(study_uid)
    chosen_exam = exam_type or default_exam_type(study_row)
    if chosen_exam not in set(available_templates()):
        chosen_exam = "chest_ct"
    tpl = get_template(chosen_exam, language=language)

    runs = ledger.runs_for_study(study_uid, limit=10)
    active_run: BenchRun | None = None
    if run_id:
        active_run = ledger.get_run(run_id)
        if active_run is not None and active_run.study_uid != study_uid:
            # Another study's read, or one tied to no study (a benchmark run),
            # must never supply this study's findings.
            raise ValueError(f"run {run_id} belongs to another study, not {study_uid}")
    elif runs:
        active_run = runs[0]

    calls = ledger.calls(active_run.run_id) if active_run else []
    views_by_id: dict[str, dict] = {}
    meas_by_id: dict[str, dict] = {}
    for c in calls:
        res = c.result or {}
        if c.tool == "render_view" and res.get("view_id"):
            views_by_id[str(res["view_id"])] = {
                **res,
                "view_url": f"/agent/views/{res['artifact']}" if res.get("artifact") else None,
            }
        if res.get("measurement_id"):
            meas_by_id[str(res["measurement_id"])] = res

    candidate_findings: list[dict] = []
    if active_run and active_run.findings:
        candidate_findings = list(active_run.findings)
        reviews_list = store.list_reviews(study_uid=study_uid, run_id=active_run.run_id)
    else:
        # The analysis's own findings (also when an agent run found nothing):
        # their reviews are filed under "compiler", whichever run is open.
        latest_analysis = store.latest_run(study_uid)
        reviews_list = _reviews_of_latest_result(store, study_uid, latest_analysis)
        evidence = (latest_analysis or {}).get("evidence") or {}
        for f in evidence.get("findings") or ():
            if f.get("presence") == "present":
                candidate_findings.append(
                    {
                        "finding_id": f.get("id"),
                        "concept": f.get("concept"),
                        "presence": "present",
                        "text": f.get("summary") or (f.get("concept") or {}).get("display"),
                        "evidence_refs": [f.get("id")],
                        "view_refs": [],
                        "measurement_ids": [],
                        "grade": f.get("grade"),
                    }
                )

    reviews_by_finding = {r["finding_id"]: r for r in reviews_list}
    section_items: dict[str, list[dict]] = {s["id"]: [] for s in tpl["sections"]}
    impression_lines: list[dict] = []
    counts = {"accepted": 0, "corrected": 0, "rejected": 0, "pending": 0}

    for f in candidate_findings:
        fid = str(f.get("finding_id") or f.get("id") or "")
        review = reviews_by_finding.get(fid)
        action = review["action"] if review else "pending"
        if action == "reject":
            counts["rejected"] += 1
            continue
        if action == "accept":
            counts["accepted"] += 1
        elif action == "correct":
            counts["corrected"] += 1
        else:
            counts["pending"] += 1

        concept = f.get("concept") or {}
        display = str(concept.get("display") or "Finding")
        sec_id = _section_for_concept(chosen_exam, display)
        if sec_id not in section_items:
            sec_id = tpl["sections"][0]["id"]

        view_refs = list(f.get("view_refs") or ())
        view_info = views_by_id.get(view_refs[0]) if view_refs else None
        slice_idx = f.get("slice_index")
        if slice_idx is None and view_info:
            slice_idx = view_info.get("slice_index")

        meas_ids = list(f.get("measurement_ids") or ())
        primary_meas = meas_by_id.get(meas_ids[0]) if meas_ids else None
        if action == "correct" and review and review.get("measurement"):
            primary_meas = dict(review["measurement"])
            if review.get("measurement_id"):
                meas_ids = [str(review["measurement_id"])]

        if action == "correct" and primary_meas:
            meas_str = _format_measurement_summary(primary_meas)
            note_suffix = f" ({review['note']})" if review and review.get("note") else ""
            sentence = (
                f"{display}: {meas_str} [corrected by {review['reviewer']}]"
                + (f" on slice {slice_idx}" if slice_idx is not None else "")
                + f"{note_suffix}."
            )
        else:
            base_text = str(f.get("text") or display).rstrip(".")
            note_suffix = f" ({review['note']})" if review and review.get("note") else ""
            sentence = f"{base_text}{note_suffix}."

        link = {
            "finding_id": fid,
            "review_status": action,
            "reviewer": review["reviewer"] if review else None,
            "view_id": view_refs[0] if view_refs else None,
            "view_url": view_info.get("view_url") if view_info else None,
            "slice_index": slice_idx,
            "bbox_mm": view_info.get("bbox_mm") if view_info else None,
            "measurement_ids": meas_ids,
            "evidence_refs": list(f.get("evidence_refs") or ()),
        }
        entry = {"text": sentence, "link": link}
        section_items[sec_id].append(entry)
        impression_lines.append(entry)

    # Check if technique was verified in this run
    has_acq = any(c.tool == "get_acquisition" and not c.error_code for c in calls)
    has_qual = any(c.tool == "check_quality" and not c.error_code for c in calls)
    if "technique" in section_items and (has_acq or has_qual) and not section_items["technique"]:
        tech_text = (
            "Protocolo de aquisição e geometria verificados pelos instrumentos determinísticos."
            if tpl.get("resolved") == "pt"
            else "Acquisition protocol and slice geometry verified by deterministic harness checks."
        )
        section_items["technique"].append({"text": tech_text, "link": {"review_status": "verified"}})

    rendered_sections: list[dict] = []
    for sec in tpl["sections"]:
        sid = sec["id"]
        if sid == "impression":
            continue
        items = section_items.get(sid) or []
        if not items:
            items = [{"text": sec["not_checked"], "link": {"not_checked": True}}]
        rendered_sections.append(
            {
                "id": sid,
                "title": sec["title"],
                "required_checks": list(sec.get("required_checks") or ()),
                "items": items,
            }
        )

    if not impression_lines:
        standing = (
            "Nenhum achado aceito neste rascunho preliminar; consulte as seções não verificadas acima (ausência de alerta não equivale a exame sem alterações)."
            if tpl.get("resolved") == "pt"
            else "No accepted findings in this preliminary draft; refer to unchecked sections above (absence of flags is not a rule-out)."
        )
        impression_lines.append({"text": standing, "link": {"not_checked": True}})

    used_run_id = active_run.run_id if active_run else None
    if active_run is None or not active_run.findings:
        analysis_reviews = reviews_list
        run_reviews = store.list_reviews(study_uid=study_uid, run_id=used_run_id) if used_run_id else []
    else:
        # The signature covers the analysis's findings too, whichever are drafted.
        analysis_reviews = _reviews_of_latest_result(store, study_uid)
        run_reviews = reviews_list
    result = analysis_result_version(store, study_uid)
    saved = report_as_it_stands(store, study_uid)
    return {
        "study_uid": study_uid,
        "run_id": used_run_id,
        # The analysis result this draft was read against. Signing echoes it
        # back, so a re-analysis that lands while the reviewer reads cannot be
        # signed in their name (see the report save endpoint).
        "result": result,
        # The reviews that this draft and its signature rest on, newest first.
        "reviews": [*analysis_reviews, *run_reviews],
        # Stands for everything above that the reader sees. Signing sends it
        # back: if the text or a review is not what they read, it is refused.
        "read_token": _read_token(
            [used_run_id, chosen_exam, tpl.get("resolved", language), result, rendered_sections, counts],
            [*analysis_reviews, *run_reviews],
        ),
        "exam_type": chosen_exam,
        "language": tpl.get("resolved", language),
        "title": tpl["title"],
        "review_note": tpl["review_note"],
        "disclaimer": (
            "Research and decision support only — preliminary draft requiring named physician review."
        ),
        "counts": counts,
        "sections": rendered_sections,
        "impression": impression_lines,
        "saved": saved,
        # True if the sections above are the saved report's own. If not, the
        # page must not show them under the name of whoever signed that one.
        "is_saved_text": bool(saved)
        and (saved.get("run_id"), saved.get("exam_type"), saved.get("language"))
        == (used_run_id, chosen_exam, tpl.get("resolved", language))
        and saved.get("sections") == json.loads(json.dumps(rendered_sections)),
        # The saved text was written for an earlier analysis result.
        "saved_before_result": _saved_before_result(store, study_uid, saved)
        or (saved or {}).get("signature_problem") == "result",
        # A finding was reviewed after the save: a signature no longer stands,
        # and the saved text may still hold what was corrected or rejected.
        "reviewed_after_save": _reviewed_after_save(store, study_uid, saved),
    }


def _reviews_of_latest_result(store: Store, study_uid: str, latest: dict | None = None) -> list[dict]:
    from radion.storage.db import reviews_of_result

    rows = store.list_reviews(study_uid=study_uid, run_id="compiler", limit=1000)
    return reviews_of_result(rows, latest or store.latest_run(study_uid))


def _read_token(shown: list, reviews: list[dict]) -> str:
    """A digest of a report draft as read: its text, its result and the reviews behind it."""
    seen = sorted(
        [str(r.get("run_id")), str(r.get("finding_id")), str(r.get("action")), str(r.get("at"))] for r in reviews
    )
    return "sha256:" + hashlib.sha256(
        json.dumps([shown, seen], sort_keys=True, default=str).encode()
    ).hexdigest()


def report_as_it_stands(store: Store, study_uid: str) -> dict | None:
    """The saved report, called ``signed`` only while its signature stands.

    A signature that no longer does reads ``void``, with the reason under
    ``signature_problem`` (see :func:`radion.storage.db.signature_problem`), so
    nobody takes the name on it for a sign-off on what is stored now.
    """
    from radion.storage.db import signature_problem, signoff_run_ids

    saved = store.get_study_report(study_uid)
    if not saved or saved.get("status") != "signed":
        return saved
    reviews = [
        r
        for run_id in signoff_run_ids(saved)
        for r in store.list_reviews(study_uid=study_uid, run_id=run_id, limit=1)
    ]
    result = analysis_result_version(store, study_uid) or {}
    problem = signature_problem(
        saved,
        bundle_id=result.get("bundle_id"),
        evidence_digest=result.get("evidence_digest"),
        stored_at=(store.latest_run(study_uid) or {}).get("created_at"),
        reviews=reviews,
    )
    return {**saved, "status": "void", "signature_problem": problem} if problem else saved


def _saved_before_result(store: Store, study_uid: str, saved: dict | None) -> bool:
    from radion.storage.db import _moment

    saved_at = _moment((saved or {}).get("updated_at"))
    latest_run = getattr(store, "latest_run", None)
    stored_at = _moment(((latest_run(study_uid) if latest_run else None) or {}).get("created_at"))
    return bool(saved_at and stored_at and saved_at < stored_at)


def _reviewed_after_save(store: Store, study_uid: str, saved: dict | None) -> bool:
    from radion.storage.db import _moment, signoff_run_ids

    saved_at = _moment((saved or {}).get("updated_at"))
    if saved_at is None:
        return False
    newest = [
        r
        for run_id in signoff_run_ids(saved)
        for r in store.list_reviews(study_uid=study_uid, run_id=run_id, limit=1)
    ]
    return any((at := _moment(r.get("at"))) is not None and at > saved_at for r in newest)


def analysis_result_version(store: Store, study_uid: str) -> dict | None:
    """``{"bundle_id", "evidence_digest"}`` of the study's latest analysis, if any."""
    latest_run = getattr(store, "latest_run", None)
    latest = latest_run(study_uid) if latest_run is not None else None
    evidence = (latest or {}).get("evidence")
    if not isinstance(evidence, dict):
        return None
    digest = latest.get("evidence_digest")
    if not digest:
        from radion.domain.evidence import EvidenceBundle

        try:
            digest = EvidenceBundle.model_validate(evidence).evidence_digest
        except Exception:  # noqa: BLE001 - an unreadable bundle has no version to sign
            digest = None
    return {
        "bundle_id": evidence.get("bundle_id") or latest.get("bundle_id"),
        "evidence_digest": digest,
    }


def enrich_call_dict(call_dict: dict) -> dict:
    """Attach a console view URL when a recorded step produced a PNG artifact."""
    res = call_dict.get("result")
    if isinstance(res, dict) and res.get("artifact"):
        res = {**res, "view_url": f"/agent/views/{res['artifact']}"}
        return {**call_dict, "result": res}
    return call_dict


class RunNotInStudy(ValueError):
    """Raised when a comparison includes a run owned by another study."""


def report_not_checked(report: dict | None) -> list[str]:
    if not report:
        return []
    gaps: list[str] = []
    for section in report.get("sections") or ():
        if not isinstance(section, dict):
            continue
        title = section.get("title") or section.get("name")
        items = section.get("items") or section.get("lines") or ()
        if any(
            isinstance(item, dict) and (item.get("link") or {}).get("not_checked")
            for item in items
        ) and title:
            gaps.append(str(title))
    return gaps


def build_live_checklist(
    run: BenchRun,
    calls: list[BenchCall],
    report: dict | None = None,
) -> dict:
    """Derive the reader-facing checklist from the durable trace.

    The checklist is deliberately a projection, so reconnecting clients cannot
    drift from the calls and report that are already in the ledger.
    """
    tools = {call.tool for call in calls if not call.error_code}
    checked = {
        "acquisition": "get_acquisition" in tools,
        "quality": "check_quality" in tools,
        "visual_review": "render_view" in tools,
        "measurements": any(tool.startswith("measure_") or tool.startswith("segment_") for tool in tools),
        "findings": "propose_finding" in tools,
        "report": "draft_report" in tools and run.report is not None,
    }
    return {
        "checked": checked,
        "checked_items": [name for name, value in checked.items() if value],
        "not_checked": [name for name, value in checked.items() if not value],
        "report_sections": [
            section.get("title")
            for section in (run.report or {}).get("sections", [])
            if isinstance(section, dict) and section.get("items")
        ],
        "report_not_checked": report_not_checked(report) or report_not_checked(run.report),
    }


def build_session_comparison(
    ledger: Ledger,
    study_uid: str,
    run_ids: list[str],
) -> dict:
    """Build a trace-backed comparison for two runs on one study."""
    unique_ids = list(dict.fromkeys(str(run_id).strip() for run_id in run_ids if str(run_id).strip()))
    if len(unique_ids) < 2:
        raise ValueError("select two runs to compare")
    if len(unique_ids) > 2:
        raise ValueError("compare at most two runs")

    entries: list[dict] = []
    for run_id in unique_ids:
        run = ledger.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if run.study_uid != study_uid:
            raise RunNotInStudy(f"run {run_id} does not belong to study {study_uid}")
        calls = ledger.calls(run_id)
        entries.append(
            {
                "run": run.model_dump(mode="json"),
                "checklist": build_live_checklist(run, calls),
                "tools": [c.tool for c in calls],
                "findings": [dict(f) for f in run.findings],
            }
        )

    left, right = entries

    def finding_identity(finding: dict) -> str:
        concept = finding.get("concept") or {}
        if concept.get("system") and concept.get("code"):
            return f"{concept['system']}:{concept['code']}"
        if concept.get("display"):
            return str(concept["display"])
        return str(finding.get("text") or "anonymous")

    def finding_payload(finding: dict) -> dict:
        payload = {
            key: value
            for key, value in finding.items()
            if key not in {
                "finding_id",
                "id",
                "slice_index",
                "evidence_refs",
                "view_refs",
                "measurement_ids",
            }
        }
        attributes = payload.get("attributes")
        if isinstance(attributes, dict):
            attributes = dict(attributes)
            attributes.pop("grounding", None)
            measurements = attributes.get("measurements")
            if isinstance(measurements, list):
                attributes["measurements"] = [
                    {key: value for key, value in measurement.items() if key != "view_id"}
                    if isinstance(measurement, dict)
                    else measurement
                    for measurement in measurements
                ]
            payload["attributes"] = attributes
        return payload

    def finding_groups(findings: list[dict]) -> dict[str, dict[str, list[dict]]]:
        groups: dict[str, dict[str, list[dict]]] = {}
        for finding in findings:
            payload = finding_payload(finding)
            payload_key = json.dumps(payload, sort_keys=True, default=str)
            groups.setdefault(finding_identity(finding), {}).setdefault(payload_key, []).append(finding)
        return groups

    left_findings = finding_groups(left["findings"])
    right_findings = finding_groups(right["findings"])
    finding_differences: list[dict] = []
    for key in sorted(set(left_findings) | set(right_findings)):
        payload_keys = sorted(set(left_findings.get(key, {})) | set(right_findings.get(key, {})))
        occurrence = 0
        left_extras: list[dict] = []
        right_extras: list[dict] = []
        for payload_key in payload_keys:
            left_group = left_findings.get(key, {}).get(payload_key, [])
            right_group = right_findings.get(key, {}).get(payload_key, [])
            common = min(len(left_group), len(right_group))
            left_extras.extend(left_group[common:])
            right_extras.extend(right_group[common:])
        for left_finding in left_extras:
            occurrence += 1
            finding_differences.append(
                {"key": f"{key}#{occurrence}", "left": left_finding, "right": None}
            )
        for right_finding in right_extras:
            occurrence += 1
            finding_differences.append(
                {"key": f"{key}#{occurrence}", "left": None, "right": right_finding}
            )

    def report_lines(report: dict | None) -> list[str]:
        if not report:
            return []
        impression = report.get("impression") or ()
        lines = [
            str(item.get("text") or "") if isinstance(item, dict) else str(item)
            for item in ([impression] if isinstance(impression, str) else impression)
        ]
        section_lines: list[str] = []
        for section in report.get("sections") or ():
            if not isinstance(section, dict):
                continue
            title = str(section.get("title") or section.get("id") or section.get("name") or "section")
            items = section.get("items") or section.get("lines") or ()
            for item in items:
                text = item.get("text") if isinstance(item, dict) else item
                section_lines.append(f"{title}: {text or ''}")
        if section_lines:
            lines.extend(section_lines)
        elif report.get("lines"):
            lines.extend(
                str(item.get("text") or "") if isinstance(item, dict) else str(item)
                for item in report["lines"]
            )
        return lines

    left_report = report_lines(left["run"].get("report"))
    right_report = report_lines(right["run"].get("report"))
    left_report_counts = Counter(left_report)
    right_report_counts = Counter(right_report)
    report_differences = {
        "left_only": sorted(
            line for line, count in (left_report_counts - right_report_counts).items() for _ in range(count)
        ),
        "right_only": sorted(
            line for line, count in (right_report_counts - left_report_counts).items() for _ in range(count)
        ),
    }
    left_tools = set(left["tools"])
    right_tools = set(right["tools"])
    return {
        "study_uid": study_uid,
        "run_ids": unique_ids,
        "runs": entries,
        "tool_difference": {
            "left_only": sorted(left_tools - right_tools),
            "right_only": sorted(right_tools - left_tools),
        },
        "checklist_difference": {
            "left_only": sorted(
                set(left["checklist"]["checked_items"])
                - set(right["checklist"]["checked_items"])
            ),
            "right_only": sorted(
                set(right["checklist"]["checked_items"])
                - set(left["checklist"]["checked_items"])
            ),
        },
        "finding_differences": finding_differences,
        "report_differences": report_differences,
        "incomplete": any(
            entry["run"].get("status")
            in {"open", "interrupted", "error", "budget_exceeded", "cancelled", "abandoned"}
            for entry in entries
        ),
    }


async def stream_run_events(
    ledger: Ledger, run_id: str, *, cursor: int = 0, max_wait_s: float = 240.0
):
    """Yield replayable SSE events after ``cursor`` for a ledger run."""
    seen_seq = max(0, cursor)
    started = asyncio.get_running_loop().time()

    while True:
        run = ledger.get_run(run_id)
        if run is None:
            yield f"event: error\ndata: {json.dumps({'error': f'unknown run {run_id}'})}\n\n"
            return

        call_reader = getattr(ledger, "calls_since", None)
        calls = call_reader(run_id, seen_seq) if call_reader else [
            call for call in ledger.calls(run_id) if call.seq > seen_seq
        ]
        for call in calls:
            seen_seq = call.seq
            payload = enrich_call_dict(call.model_dump(mode="json"))
            yield f"id: {call.seq}\nevent: step\ndata: {json.dumps(payload, default=str)}\n\n"

        if run.status != "open":
            yield f"event: findings\ndata: {json.dumps(list(run.findings), default=str)}\n\n"
            done_payload = {
                "run_id": run.run_id,
                "status": run.status,
                "agent_label": run.agent_label,
                "fallback": run.fallback,
                "cost": run.cost,
                "report": run.report,
                "note": run.note,
            }
            done_payload["cursor"] = seen_seq
            yield f"event: done\ndata: {json.dumps(done_payload, default=str)}\n\n"
            return

        if asyncio.get_running_loop().time() - started > max_wait_s:
            yield f"event: done\ndata: {json.dumps({'run_id': run_id, 'status': 'timeout'})}\n\n"
            return

        await asyncio.sleep(0.12)


def build_scorecard_data(
    settings: Settings,
    store: Store,
    *,
    pack_filter: str | None = None,
    skill_filter: str | None = None,
    modality_filter: str | None = None,
    mode_filter: str | None = None,
) -> dict:
    """Combine public packs, site-reviewed pack, and both file + Postgres ledgers."""
    # Check both configured bench_packs_dir and checkout ./packs so dev & container both find packs.
    roots = [Path(settings.bench_packs_dir)]
    repo_packs = Path(__file__).resolve().parents[3] / "packs"
    if repo_packs.is_dir() and repo_packs not in roots:
        roots.append(repo_packs)

    service = open_service(settings, roots=roots)
    site_dir = site_pack_root(settings)
    if (site_dir / "pack.yaml").is_file():
        try:
            site_pack = load_pack(site_dir, settings=settings, verify_digest=False)
            service.install_pack(site_pack)
        except PackError:
            pass

    tasks: dict[str, Task] = {}
    for pack in service.packs.values():
        if pack_filter and pack.id != pack_filter:
            continue
        for t in pack.tasks:
            tasks[t.id] = t

    runs_by_id: dict[str, BenchRun] = {}
    # 1. File ledgers (CLI bench runs)
    for candidate_ledger_dir in (
        Path(settings.work_dir) / "bench",
        Path(__file__).resolve().parents[3] / "var" / "work" / "bench",
    ):
        if candidate_ledger_dir.is_dir():
            for r in JsonlLedger(candidate_ledger_dir).runs(pack_id=pack_filter):
                runs_by_id[r.run_id] = r
    # 2. Postgres ledger (MCP + live runs)
    pg_ledger = open_ledger(settings, store=store)
    for r in pg_ledger.runs(pack_id=pack_filter):
        runs_by_id[r.run_id] = r

    bench_runs = [r for r in runs_by_id.values() if r.task_id in tasks]
    first: dict[tuple[str, str, str], BenchRun] = {}
    misses: list[BenchRun] = []
    for r in sorted(bench_runs, key=lambda item: item.started_at):
        key = (r.task_id, r.agent_label, r.mode)
        if r.status == "answered":
            if key not in first:
                first[key] = r
        else:
            misses.append(r)

    from radion.bench import scorer

    rows = scorer.aggregate(list(first.values()) + misses, tasks, include_hidden_rows=False)
    if skill_filter:
        rows = [row for row in rows if row.get("skill") == skill_filter]
    if modality_filter:
        rows = [row for row in rows if str(row.get("modality", "")).upper() == modality_filter.upper()]
    if mode_filter:
        rows = [row for row in rows if row.get("mode") == mode_filter]

    # Sort baselines (oracle, scripted) cleanly alongside real agents per family.
    rows.sort(
        key=lambda r: (
            str(r.get("skill") or ""),
            str(r.get("family") or ""),
            0 if r.get("agent_label") == "oracle" else (1 if r.get("agent_label") == "scripted" else 2),
            str(r.get("agent_label") or ""),
            str(r.get("mode") or ""),
        )
    )

    recent = sorted(runs_by_id.values(), key=lambda r: r.started_at, reverse=True)[:40]
    return {
        "packs": [
            {**p.summary(), "is_site_pack": p.id == SITE_PACK_ID}
            for p in service.packs.values()
        ],
        "rows": rows,
        "recent_runs": [r.model_dump(mode="json") for r in recent],
    }


def lookup_any_ledger_run(
    settings: Settings, store: Store, run_id: str
) -> tuple[BenchRun | None, list[dict]]:
    """Find a run across Postgres and file ledgers for ``/runs/{run_id}/replay``."""
    pg_ledger = open_ledger(settings, store=store)
    run = pg_ledger.get_run(run_id)
    if run is not None:
        calls = [enrich_call_dict(c.model_dump(mode="json")) for c in pg_ledger.calls(run_id)]
        return run, calls

    for candidate_ledger_dir in (
        Path(settings.work_dir) / "bench",
        Path(__file__).resolve().parents[3] / "var" / "work" / "bench",
    ):
        if candidate_ledger_dir.is_dir():
            jl = JsonlLedger(candidate_ledger_dir)
            found = jl.get_run(run_id)
            if found is not None:
                calls = [enrich_call_dict(c.model_dump(mode="json")) for c in jl.calls(run_id)]
                return found, calls
    return None, []


__all__ = [
    "PALETTE_ALLOWED_TOOLS",
    "HarnessError",
    "ServiceError",
    "StudyRefused",
    "ToolRefusal",
    "WritesDisabled",
    "build_scorecard_data",
    "build_study_report_draft",
    "build_live_checklist",
    "report_not_checked",
    "RunNotInStudy",
    "build_session_comparison",
    "default_exam_type",
    "enrich_call_dict",
    "invoke_palette_tool",
    "lookup_any_ledger_run",
    "stream_run_events",
]
