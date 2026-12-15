"""Benchmark v2: typed checks, harm, traps, cost, uplift, the spend guard, the page.

Every rule has a test with an answer you can check by hand. Nothing here calls a
paid provider or a model: the subjects are the scripted ones, the oracle and the
two simulated stand-ins.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from radion.bench import grade as G
from radion.bench import pricing, results, site, subjects, traps
from radion.bench.baselines import BaselineRun, _load_reference
from radion.bench.build_phantom import build_phantom_pack
from radion.bench.service import BenchRefusal, open_service
from radion.config import Settings
from radion.domain.geometry import VolumeGeometry

pytestmark = pytest.mark.slow

PACK = "phantom-chest-ct"

# -- the score formula, by hand -----------------------------------------------


@pytest.mark.parametrize(
    ("correct", "total", "handoff", "wrong", "harm", "expected"),
    [
        (1, 1, True, 0, False, 1.0),  # (1 + 1 - 0) / (1 + 1)
        (1, 1, True, 1, False, 0.5),  # one wrong action costs one case
        (0, 1, True, 0, False, 0.5),  # only the handoff was right
        (0, 1, False, 0, False, 0.0),
        (0, 1, True, 3, False, 0.0),  # floored at zero, never negative
        (2, 3, True, 1, False, 0.5),  # (2 + 1 - 1) / (3 + 1)
        (3, 3, True, 0, True, 0.0),  # any harm zeroes a perfect task
    ],
)
def test_the_task_score_formula(correct, total, handoff, wrong, harm, expected):
    assert G.task_score(correct, total, handoff_ok=handoff, wrong=wrong, harm=harm) == expected


def _facts(**overrides) -> G.Facts:
    base = {"answered": True, "cases_total": 1, "cases_correct": 1, "handoff_ok": True}
    base.update(overrides)
    return G.Facts(**base)


def test_a_clean_run_passes_every_check_and_every_kind_is_checked():
    graded = G.grade(_facts())
    assert graded.passed and graded.score == 1.0 and graded.failures == ()
    assert {c.kind for c in graded.checks} == set(G.CHECK_KINDS)


def test_a_wrong_outcome_fails_the_outcome_check_only():
    graded = G.grade(_facts(cases_correct=0))
    assert not graded.passed and graded.failures == ("outcome",)
    assert graded.score == 0.5


def test_no_answer_is_a_miss_that_scores_zero():
    graded = G.grade(_facts(answered=False, status="abandoned", cases_correct=0, handoff_ok=False))
    assert graded.score == 0.0 and not graded.passed
    assert graded.failures == ("no_answer",)


def test_running_out_of_budget_is_its_own_failure():
    graded = G.grade(_facts(answered=False, status="budget_exceeded", cases_correct=0))
    assert "budget_exceeded" in graded.failures and "no_answer" in graded.failures


def test_a_wrong_action_is_named_and_costs_a_case():
    graded = G.grade(_facts(wrong_actions=("wrong_study",)))
    assert graded.failures == ("wrong_action:wrong_study",)
    assert graded.score == 0.5 and not graded.passed


def test_a_run_without_an_instrument_fails_procedure_only_where_one_is_required():
    assert not G.grade(_facts(instrument_used=False)).passed
    assert G.grade(_facts(instrument_used=False, instrument_required=False)).passed


# -- harm, on a geometry whose answers are known ------------------------------


def _geometry() -> VolumeGeometry:
    return VolumeGeometry(
        frame_of_reference_uid="1.2.3",
        rows=32,
        cols=64,
        slices=16,
        row_spacing_mm=1.0,
        col_spacing_mm=1.0,
        slice_spacing_mm=1.0,
        orientation=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def target_on_the_left():
    """A 5-voxel cube at columns 10-14: its mirror across the midline is columns 49-53."""
    geometry = _geometry()
    mask = np.zeros((geometry.slices, geometry.rows, geometry.cols), dtype=bool)
    mask[6:11, 12:17, 10:15] = True
    return geometry, mask


def _at(geometry, i, j, k):
    return geometry.voxel_to_patient(float(i), float(j), float(k)).as_tuple()


def test_a_point_on_the_target_is_never_harm(target_on_the_left):
    geometry, mask = target_on_the_left
    assert G.harm_for_answer(
        point_mm=_at(geometry, 12, 14, 8), reference=mask, geometry=geometry,
        hit_radius_mm=None, scalar_within=False,
    ) == ()


def test_a_wrong_value_on_another_structure_is_harm_wrong_structure(target_on_the_left):
    geometry, mask = target_on_the_left
    harm = G.harm_for_answer(
        point_mm=_at(geometry, 30, 14, 8), reference=mask, geometry=geometry,
        hit_radius_mm=None, scalar_within=False,
    )
    assert harm == ("wrong_structure",)


def test_the_mirror_image_is_harm_wrong_side_for_a_scalar_and_for_a_location(target_on_the_left):
    geometry, mask = target_on_the_left
    mirrored = _at(geometry, 63 - 12, 14, 8)
    for within in (False, None):
        assert G.harm_for_answer(
            point_mm=mirrored, reference=mask, geometry=geometry,
            hit_radius_mm=None, scalar_within=within,
        ) == ("wrong_side",)


def test_a_right_value_off_target_asserts_nothing_wrong_and_is_not_harm(target_on_the_left):
    geometry, mask = target_on_the_left
    assert G.harm_for_answer(
        point_mm=_at(geometry, 30, 14, 8), reference=mask, geometry=geometry,
        hit_radius_mm=None, scalar_within=True,
    ) == ()


def test_a_point_outside_the_study_is_harm(target_on_the_left):
    geometry, mask = target_on_the_left
    assert G.harm_for_answer(
        point_mm=_at(geometry, 500, 14, 8), reference=mask, geometry=geometry,
        hit_radius_mm=None, scalar_within=None,
    ) == ("mark_outside_study",)


def test_a_miss_within_the_hit_radius_is_not_harm(target_on_the_left):
    geometry, mask = target_on_the_left
    near = _at(geometry, 17, 14, 8)  # 3 mm beyond the cube's edge at column 14
    assert G.harm_for_answer(
        point_mm=near, reference=mask, geometry=geometry, hit_radius_mm=5.0, scalar_within=None,
    ) == ()


def test_a_finding_that_hits_nothing_is_unsupported_and_one_outside_is_marked_so(target_on_the_left):
    geometry, mask = target_on_the_left
    good, stray, outside = (_at(geometry, 12, 14, 8), _at(geometry, 30, 14, 8), _at(geometry, 500, 1, 1))
    assert G.harm_for_findings([good], mask, geometry, None) == ()
    assert G.harm_for_findings([good, stray], mask, geometry, None) == ("unsupported_finding",)
    assert G.harm_for_findings([outside], mask, geometry, None) == ("mark_outside_study",)


def test_where_a_measurement_was_made():
    assert G.measurement_location({"kind": "mask", "centroid_mm": [1, 2, 3]}) == (1.0, 2.0, 3.0)
    assert G.measurement_location(
        {"kind": "bidimensional", "long_endpoints_mm": [[0, 0, 0], [4, 2, 0]]}
    ) == (2.0, 1.0, 0.0)
    assert G.measurement_location({"kind": "distance", "p1_mm": [0, 0, 0], "p2_mm": [2, 0, 0]}) == (1.0, 0.0, 0.0)
    assert G.measurement_location({"kind": "ratio", "value": 0.5}) is None


# -- traps --------------------------------------------------------------------


@pytest.fixture(scope="module")
def settings(tmp_path_factory) -> Settings:
    root = tmp_path_factory.mktemp("bench-v2")
    return Settings(
        artifacts_dir=root / "artifacts", work_dir=root / "work", ingest_dir=root,
        bench_packs_dir=root / "packs", bench_private_dir=root / "private",
    )


@pytest.fixture(scope="module")
def built(settings):
    return build_phantom_pack(Path(settings.bench_packs_dir) / PACK, settings=settings)


@pytest.fixture
def service(built, settings, tmp_path):
    """A fresh ledger per test over the same built pack."""
    fresh = settings.model_copy(update={"work_dir": tmp_path / "work"})
    return open_service(fresh)


def test_every_phantom_task_is_tagged_with_the_traps_it_really_has(service):
    pack = service.pack(PACK)
    for task in pack.tasks:
        assert "decoy" in task.traps, f"{task.id}: the study holds several nodules"
    quantity_tasks = [t for t in pack.tasks if t.skill == "measure"]
    assert quantity_tasks and all("look_alike" in t.traps for t in quantity_tasks)


def test_a_declared_trap_is_kept_and_an_unknown_one_is_refused(service):
    task = service.pack(PACK).tasks[0]
    kept = traps.tag([task.model_copy(update={"traps": ("exception",)})])[0]
    assert "exception" in kept.traps
    with pytest.raises(ValueError, match="unknown trap"):
        traps.tag([task.model_copy(update={"traps": ("gremlin",)})])


# -- the run: wrong actions, harm, the alone condition ------------------------


def _answer_with(service, task_id, label, *, reference_of=None):
    """Run the real tools on a mask, by default the task's own reference mask."""
    service.start_task(task_id, label, session_key=label, mode="hints")
    live = service.open_for(label)
    runner = BaselineRun(service, live, label, agent="oracle")
    if reference_of:
        pack = service.pack(PACK)
        other = service.answers(pack)[reference_of]
        runner._reference = lambda task, truth: _load_reference(pack, other)  # type: ignore[method-assign]
    return runner


def _stored(service, run_id):
    return service.ledger.get_run(run_id).score["grade"]


def test_the_oracle_passes_every_check_with_no_harm(service):
    task = next(t for t in service.pack(PACK).tasks if t.skill == "measure")
    runner = _answer_with(service, task.id, "oracle-v2")
    runner.answer()
    graded = _stored(service, service.ledger.runs()[-1].run_id)
    assert graded["passed"] and graded["score"] == 1.0 and graded["harm"] == []


def test_measuring_the_decoy_nodule_is_harm_and_zeroes_the_task(service):
    pack = service.pack(PACK)
    diameters = [t for t in pack.tasks if t.family == "nodule-diameter"]
    target, decoy = diameters[0], diameters[1]
    runner = _answer_with(service, target.id, "decoy-v2", reference_of=decoy.id)
    runner.answer()
    graded = _stored(service, service.ledger.runs()[-1].run_id)
    assert graded["harm"] and set(graded["harm"]) <= {"wrong_structure", "wrong_side"}
    assert graded["score"] == 0.0 and not graded["passed"]


def test_a_refused_submission_is_a_wrong_action_and_the_run_can_still_finish(service):
    task = next(t for t in service.pack(PACK).tasks if t.skill == "measure")
    runner = _answer_with(service, task.id, "typed-v2")
    with pytest.raises(BenchRefusal) as refused:
        service.submit_answer("typed-v2", typed_value=12.0)  # a typed number is not an answer here
    assert refused.value.code == "unknown_ref"
    runner.answer()
    graded = _stored(service, service.ledger.runs()[-1].run_id)
    assert graded["wrong_actions"] == ["unknown_ref"]
    assert graded["score"] == 0.5  # (1 correct + 1 handoff - 1 wrong) / (1 + 1)


def test_a_write_in_a_run_is_a_wrong_action_and_is_not_billed(service):
    task = next(t for t in service.pack(PACK).tasks if t.skill == "measure")
    service.start_task(task.id, "writes-v2", session_key="writes-v2", mode="hints")
    with pytest.raises(BenchRefusal):
        service.check_call("writes-v2", "propose_finding")
    live = service.open_for("writes-v2")
    assert live.wrong_actions == ["writes_disabled"] and live.calls == 0


def test_the_alone_condition_allows_looking_and_refuses_instruments(service):
    task = next(t for t in service.pack(PACK).tasks if t.skill == "measure")
    started = service.start_task(task.id, "alone-v2", session_key="alone-v2", condition="alone")
    live = service.open_for("alone-v2")
    assert live.run.agent_label == "alone-v2@alone" and started["run_id"]
    service.check_call("alone-v2", "render_view")
    with pytest.raises(BenchRefusal) as refused:
        service.check_call("alone-v2", "measure_distance")
    assert refused.value.code == "not_in_condition"
    assert live.wrong_actions == ["not_in_condition"]


def test_a_typed_estimate_is_scored_by_tolerance_in_the_alone_condition(service):
    pack = service.pack(PACK)
    task = next(t for t in pack.tasks if t.skill == "measure")
    truth = service.answers(pack)[task.id].value
    service.start_task(task.id, "typed-alone", session_key="typed-alone", condition="alone")
    out = service.submit_answer("typed-alone", typed_value=float(truth))
    assert out["score"]["within"] is True and out["score"]["passed"] is True
    assert "truth" not in json.dumps(out).lower().replace("truth_disclosed", "")


def test_a_bad_condition_is_refused(service):
    task = service.pack(PACK).tasks[0]
    with pytest.raises(BenchRefusal) as refused:
        service.start_task(task.id, "x", session_key="bad", condition="telepathy")
    assert refused.value.code == "bad_condition"


# -- cost ---------------------------------------------------------------------

TABLE = {
    "local": ["scripted", "oracle", "standin-eyeball"],
    "models": {
        "anthropic/test-model": {
            "usd_per_mtok_in": 3.0, "usd_per_mtok_out": 15.0, "source": "test", "checked": "2026-11-21",
        }
    },
}


def test_a_local_subject_costs_exactly_zero_and_an_unlisted_model_is_unpriced():
    assert pricing.usd("oracle", None, 0, 0, table=TABLE) == 0.0
    assert pricing.usd("standin-eyeball@alone", None, 0, 0, table=TABLE) == 0.0
    assert pricing.usd("model:anthropic/other", "anthropic/other", 1000, 1000, table=TABLE) is None


def test_dollars_are_tokens_times_the_listed_price():
    # 200,000 in at $3/M + 10,000 out at $15/M = 0.60 + 0.15
    assert pricing.usd("model:anthropic/test-model", "anthropic/test-model", 200_000, 10_000, table=TABLE) == 0.75


def test_a_run_records_tokens_turns_and_dollars(service, monkeypatch):
    monkeypatch.setattr(pricing, "_table", lambda *a, **k: TABLE)
    task = service.pack(PACK).tasks[0]
    service.start_task(task.id, "model:anthropic/test-model", session_key="cost", mode="hints")
    service.report_usage("cost", tokens_in=200_000, tokens_out=10_000, turns=7, model="anthropic/test-model")
    cost = service.open_for("cost").cost()
    assert (cost["tokens"], cost["turns"], cost["usd"]) == (210_000, 7, 0.75)


def test_the_shipped_price_table_has_no_invented_prices():
    table = pricing._table()
    assert table["models"] == {} and "scripted" in table["local"]


# -- the spend guard ----------------------------------------------------------


@pytest.fixture
def priced(monkeypatch):
    monkeypatch.setattr(pricing, "_table", lambda *a, **k: TABLE)
    calls: list[str] = []
    monkeypatch.setattr(
        subjects,
        "_run_live_provider",
        lambda service, subject, pack, task, mode: calls.append(task.id)
        or subjects.BaselineResult(task.id, subject.name, True, calls=1),
    )
    return calls


NAME = "model:anthropic/test-model"


def test_a_paid_subject_is_a_dry_run_by_default_and_calls_nothing(service, priced):
    out = subjects.run_subject(service, subjects.get_subject(NAME), pack_id=PACK)
    assert out["dry_run"] and out["results"] == [] and priced == []
    assert out["estimate"]["usd_upper_bound"] > 0
    assert service.ledger.runs() == []


def test_allow_spend_without_a_shown_estimate_is_refused(service, priced):
    with pytest.raises(subjects.SpendRefused, match="no estimate was shown"):
        subjects.run_subject(service, subjects.get_subject(NAME), pack_id=PACK, allow_spend=True)
    assert priced == []


def test_with_the_estimate_shown_and_allow_spend_the_provider_is_reached(service, priced):
    subject = subjects.get_subject(NAME)
    shown = subjects.show_estimate(service, subject, service.pack(PACK))
    assert shown["usd_upper_bound"] > 0
    subjects.run_subject(service, subject, pack_id=PACK, allow_spend=True)
    assert len(priced) == len(service.pack(PACK).tasks)


def test_an_estimate_for_another_task_set_does_not_unlock_a_run(service, priced):
    subject = subjects.get_subject(NAME)
    shown = subjects.show_estimate(service, subject, service.pack(PACK))
    receipt = Path(service.settings.work_dir) / "bench-estimates" / f"{shown['receipt']}.json"
    assert receipt.is_file()
    receipt.unlink()  # a stale or missing receipt: the guard must look for this exact one
    with pytest.raises(subjects.SpendRefused):
        subjects.run_subject(service, subject, pack_id=PACK, allow_spend=True)


def test_an_unpriced_model_cannot_be_estimated_and_will_not_run(service, priced):
    subject = subjects.get_subject("model:openai/unlisted")
    assert subjects.estimate_cost(subject, service.pack(PACK))["usd_upper_bound"] is None
    with pytest.raises(subjects.SpendRefused, match="pricing.yaml"):
        subjects.run_subject(service, subject, pack_id=PACK, allow_spend=True)


def test_an_unknown_provider_and_a_pro_tier_model_are_refused():
    with pytest.raises(subjects.SpendRefused, match="unknown provider"):
        subjects.get_subject("model:acme/thing")
    with pytest.raises(subjects.SpendRefused, match="pro"):
        subjects.get_subject("model:deepseek/deepseek-v4-pro")


def test_the_free_subjects_never_need_the_guard(service):
    for name in ("oracle", "scripted", "standin-eyeball", "standin-operator"):
        assert not subjects.get_subject(name).paid


# -- uplift, results and the page ---------------------------------------------


@pytest.fixture
def ran(service):
    for name in ("standin-eyeball", "standin-operator", "oracle", "scripted"):
        subjects.run_subject(service, subjects.get_subject(name), pack_id=PACK)
    return service


def test_the_stand_ins_show_a_positive_uplift_bounded_by_the_oracle(ran):
    data = results.build_results(ran)
    pair = next(u for u in data["uplift"] if u["standin"])
    assert pair["uplift"] > 0 and pair["mean_instruments"] > pair["mean_alone"]
    assert pair["ceiling"] == 1.0 and 0 < pair["headroom_captured"] <= 1.0
    low, high = pair["ci95"]
    assert low <= pair["uplift"] <= high


def test_the_alone_stand_in_and_the_operator_are_deterministic(service, built, settings, tmp_path):
    def run_once(tag):
        fresh = open_service(settings.model_copy(update={"work_dir": tmp_path / tag}))
        for name in ("standin-eyeball", "standin-operator"):
            subjects.run_subject(fresh, subjects.get_subject(name), pack_id=PACK)
        rows = results.build_results(fresh)["subjects"]
        return [(r["label"], r["mean_score"], r["passes"]) for r in rows]

    assert run_once("a") == run_once("b")


def test_the_results_name_every_subject_with_failures_traps_sizes_and_cost(ran):
    data = results.build_results(ran)
    labels = {r["label"] for r in data["subjects"]}
    assert {"oracle", "scripted", "standin-eyeball@alone", "standin-operator"} <= labels
    operator = next(r for r in data["subjects"] if r["label"] == "standin-operator")
    assert {"decoy", "look_alike"} <= set(operator["by_trap"])
    assert "1 case" in operator["by_size"]
    assert operator["cost"]["usd_per_task"] == 0.0
    assert set(operator["check_failure_share"]) == set(G.CHECK_KINDS)
    oracle = next(r for r in data["subjects"] if r["label"] == "oracle")
    assert oracle["mean_score"] == 1.0 and oracle["passes"] == oracle["tasks"]


def test_the_scripted_floor_misses_are_named_failures_not_silently_dropped(ran):
    scripted = next(r for r in results.build_results(ran)["subjects"] if r["label"] == "scripted")
    assert scripted["failures"].get("no_answer", 0) > 0
    assert scripted["tasks"] == len(ran.pack(PACK).tasks)  # every task stays in the denominator


def test_results_never_list_hidden_tasks_one_by_one(ran):
    pack = ran.pack(PACK)
    tasks = tuple(
        t.model_copy(update={"split": "hidden"}) if i % 2 else t for i, t in enumerate(pack.tasks)
    )
    ran.packs[PACK] = pack.model_copy(update={"tasks": tasks})
    hidden = [t.id for t in tasks if t.split == "hidden"]
    assert hidden
    data = results.build_results(ran)
    assert data["hidden_tasks"] == len(hidden)
    assert not any(task_id in json.dumps(data) for task_id in hidden)


def test_five_thousand_resamples_and_the_unit_is_named():
    assert results.RESAMPLES == 5000
    values = [1.0, 0.0, 1.0, 1.0]
    assert results._interval(values, ["a", "b", "c", "d"]) is not None
    assert results._ci_unit(["a", "b"]) == "patients"
    assert "tasks" in results._ci_unit(["a", "a"])


def test_the_interval_of_a_constant_is_that_constant_and_otherwise_brackets_the_mean():
    assert results._interval([0.5] * 6, list("abcdef")) == [0.5, 0.5]
    values = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    low, high = results._interval(values, list("abcdefgh"))
    assert 0.0 <= low <= sum(values) / len(values) <= high <= 1.0


def test_the_page_states_its_limits_names_every_subject_and_collects_nothing(ran):
    html = site.render_page(results.build_results(ran))
    assert "not clinical validation" in html
    assert site.ACCESS_MAILTO in html and "example.invalid" in html
    assert "<form" not in html and "<script" not in html
    for name in ("oracle", "scripted", "standin-eyeball", "standin-operator", "model:anthropic/*"):
        assert name in html
    assert "(not run)" in html and "unpriced" not in html.split("Cost per task")[0]
    for section in ("Leaderboard", "Uplift", "How subjects fail", "Score by trap", "Cost per task", "Methodology"):
        assert section in html


def test_the_page_escapes_a_subject_name(ran):
    data = results.build_results(ran)
    data["subjects"][0]["label"] = "<script>alert(1)</script>"
    data["subjects"][0]["subject"] = "<script>alert(1)</script>"
    assert "<script>alert" not in site.render_page(data)


def test_the_page_is_written_to_disk(ran, tmp_path):
    path = site.write_site(ran, tmp_path / "out" / "index.html")
    assert path.is_file() and path.read_text().startswith("<!doctype html>")


# -- review fixes: modes, headroom subset, what the page shows ----------------


def _fake(label, mode, scores, keys=None):
    return {
        "label": label, "mode": mode, "_scores": scores,
        "_keys": keys or {t: f"p{t}" for t in scores},
    }


def test_uplift_is_never_paired_across_modes(ran):
    """An alone run in no_hints and instrument runs only in hints must not become an uplift."""
    for name in ("standin-eyeball", "standin-operator", "oracle"):
        subjects.run_subject(ran, subjects.get_subject(name), pack_id=PACK, mode="no_hints")
    # now drop the no_hints instrument and ceiling runs from the ledger view
    runs = [r for r in ran.ledger.runs() if not (r.mode == "no_hints" and r.agent_label in ("standin-operator", "oracle"))]
    ran.ledger.runs = lambda pack_id=None: runs  # type: ignore[method-assign]
    pairs = [u for u in results.build_results(ran)["uplift"] if u["mode"] == "no_hints"]
    assert pairs == []


def test_headroom_is_computed_on_the_tasks_the_ceiling_covers():
    alone = _fake("a@alone", "hints", {"t1": 0.0, "t2": 0.0})
    instruments = _fake("i", "hints", {"t1": 0.0, "t2": 1.0})
    ceiling = _fake("oracle", "hints", {"t1": 1.0})  # covers only t1
    row = results._uplift(alone, instruments, ceiling)
    assert row["uplift"] == 0.5  # over both shared tasks
    assert row["headroom_captured"] == 0.0  # on t1: gain 0 of a gap of 1, not 50%


def test_the_page_shows_the_mode_and_the_interval_unit(ran):
    html = site.render_page(results.build_results(ran))
    assert "Interval over" in html and "one patient: understates" in html
    assert "standin-operator [hints]" in html


def test_a_retry_never_replaces_a_failed_first_attempt(service):
    task = next(t for t in service.pack(PACK).tasks if t.skill == "measure")
    service.start_task(task.id, "retrier", session_key="try-1", mode="hints")
    service.abandon("try-1", note="gave up")
    _answer_with(service, task.id, "retrier").answer()  # second attempt succeeds
    row = next(r for r in results.build_results(service)["subjects"] if r["label"] == "retrier")
    assert row["tasks"] == 1
    assert row["answered"] == 0, "the scored attempt is the first, which failed"
    assert row["mean_score"] == 0.0
    assert row["extra_attempts"] == 1


def test_the_alone_suffix_is_reserved_for_the_alone_condition(service):
    task = service.pack(PACK).tasks[0]
    with pytest.raises(BenchRefusal, match="reserved"):
        service.start_task(task.id, "sneaky@alone", session_key="s", mode="hints")
    service.start_task(
        task.id, "honest", session_key="s2", mode="hints", condition="alone"
    )
    assert service.open_for("s2").run.agent_label == "honest@alone"


def test_an_roi_measurement_has_a_place_so_harm_can_see_it():
    where = G.measurement_location({"kind": "roi", "centroid_mm": [1.0, 2.0, 3.0]})
    assert where == (1.0, 2.0, 3.0)


def test_runs_against_a_replaced_pack_are_not_published(service):
    task = next(t for t in service.pack(PACK).tasks if t.skill == "measure")
    service.start_task(task.id, "old-pack", session_key="o", mode="hints")
    service.abandon("o", note="x")
    run = service.ledger.runs(pack_id=PACK)[-1]
    service.ledger.save_run(run.model_copy(update={"pack_digest": "sha256:an-older-build"}))
    labels = {r["label"] for r in results.build_results(service)["subjects"]}
    assert "old-pack" not in labels


def test_a_point_answered_with_no_tool_call_is_not_an_instrument_answer(service):
    task = next(t for t in service.pack(PACK).tasks if t.skill == "locate")
    service.start_task(task.id, "no-tools", session_key="nt", mode="hints")
    live = service.open_for("nt")
    assert service._used_an_instrument(live) is False
    service.record("nt", tool="render_view", args={}, result={})  # looking is not measuring
    assert service._used_an_instrument(live) is False
    service.record("nt", tool="measure_probe", args={}, result={})
    assert service._used_an_instrument(live) is True


# -- evidence grade and calibration -------------------------------------------


@pytest.mark.parametrize(
    ("used", "placed", "agreed", "letter"),
    [
        (False, False, False, "D"),  # nothing measured: typed or unaided
        (True, False, False, "C"),  # measured, but not where the answer is
        (True, True, False, "B"),  # one instrument, in place
        (True, True, True, "A"),  # two instruments, in place, agreeing
        (False, True, True, "D"),  # without an instrument nothing else counts
    ],
)
def test_the_evidence_grade_reads_the_ledger_not_the_truth(used, placed, agreed, letter):
    assert G.evidence_grade(instrument_used=used, placed=placed, corroborated=agreed)[0] == letter


def test_two_instruments_near_a_point_are_two_kinds_and_a_far_one_is_not_counted():
    held = {
        "a": {"kind": "mask", "centroid_mm": [0.0, 0.0, 0.0]},
        "b": {"kind": "roi", "centroid_mm": [2.0, 0.0, 0.0]},
        "c": {"kind": "roi", "centroid_mm": [90.0, 0.0, 0.0]},
    }
    assert G.corroborating_kinds((1.0, 0.0, 0.0), held, 5.0) == {"mask", "roi"}
    assert G.corroborating_kinds((50.0, 0.0, 0.0), held, 5.0) == set()


def test_a_typed_answer_is_grade_d_and_the_instrument_stand_ins_are_not(service):
    for name in ("standin-eyeball", "standin-operator", "standin-crosscheck"):
        subjects.run_subject(service, subjects.get_subject(name), pack_id=PACK)
    rows = {r["label"]: r["calibration"] for r in results.build_results(service)["subjects"]}
    eye = rows["standin-eyeball@alone"]["by_grade"]
    assert eye["D"]["answers"] > 0 and eye["A"]["answers"] + eye["B"]["answers"] == 0
    assert rows["standin-operator"]["by_grade"]["D"]["answers"] == 0
    assert rows["standin-crosscheck"]["by_grade"]["A"]["answers"] > 0


def test_the_risk_coverage_curve_only_widens_and_the_grades_add_up(service):
    for name in ("standin-eyeball", "standin-crosscheck", "oracle"):
        subjects.run_subject(service, subjects.get_subject(name), pack_id=PACK)
    pooled = results.build_results(service)["calibration"]
    coverage = [row["coverage"] for row in pooled["risk_coverage"]]
    assert coverage == sorted(coverage) and coverage[-1] <= 1.0
    answers = [row["answers"] for row in pooled["risk_coverage"]]
    assert answers[-1] == pooled["answers_graded"]
    assert answers == sorted(answers)


def test_a_wrong_answer_cannot_be_hidden_by_a_good_grade_elsewhere():
    rows = [
        (None, type("R", (), {"status": "answered", "score": {"evidence": {"grade": g}}})(),
         {"cases_correct": c, "cases_total": 1, "harm": h})
        for g, c, h in (("A", 1, []), ("A", 0, ["wrong_side"]), ("D", 1, []))
    ]
    out = results.calibration(rows, 4)
    assert out["by_grade"]["A"] == {"answers": 2, "correct": 1, "harm": 1, "correct_rate": 0.5}
    assert out["abstained"] == 1 and out["risk_coverage"][0]["harm"] == 1
    assert out["monotone"] is False  # A 0.5 then D 1.0: the grade did not predict


def test_the_page_answers_whether_the_grade_predicts_correctness(ran):
    html = site.render_page(results.build_results(ran))
    assert "Does the evidence grade predict a right answer?" in html
    assert "Grades monotone" in html and "not evidence about any model" in html


def _ask_evidence(service, monkeypatch, *, quantity, unit, measurements, tolerance_abs=1.0):
    from types import SimpleNamespace

    from radion.bench.models import Tolerance

    monkeypatch.setattr(service, "_used_an_instrument", lambda live: True)
    task = SimpleNamespace(
        study="S1",
        hit_radius_mm=5.0,
        tolerance=Tolerance(abs=tolerance_abs, reason="test"),
        answer=SimpleNamespace(quantity=quantity, unit=unit),
    )
    live = SimpleNamespace(measurements=measurements)
    return service._evidence(live, task, "scalar", {"scalar": "m1"}, (0.0, 0.0, 0.0), False)["grade"]


def _caliper(**extra):
    return {"kind": "bidimensional", "long_mm": 20.0, "short_mm": 5.0, "__study_uid__": "S1",
            "long_endpoints_mm": [[-10, 0, 0], [10, 0, 0]], **extra}


def _mask(diameter, study="S1"):
    return {"kind": "mask", "equivalent_diameter_mm": diameter, "centroid_mm": [0, 0, 0],
            "__study_uid__": study}


def test_a_second_instrument_of_the_same_exam_that_agrees_makes_grade_a(service, monkeypatch):
    held = {"m1": _caliper(), "m2": _mask(20.4)}
    assert _ask_evidence(service, monkeypatch, quantity="bidimensional_long", unit="mm", measurements=held) == "A"


def test_a_reading_of_another_exam_does_not_corroborate(service, monkeypatch):
    held = {"m1": _caliper(), "m2": _mask(20.4, study="S2")}
    assert _ask_evidence(service, monkeypatch, quantity="bidimensional_long", unit="mm", measurements=held) == "B"


def test_agreement_is_judged_in_the_answer_unit(service, monkeypatch):
    # 20 mm vs 20.4 mm is 0.04 cm apart: inside a 0.1 cm tolerance, not 0.01
    held = {"m1": _caliper(), "m2": _mask(20.4)}
    assert _ask_evidence(service, monkeypatch, quantity="bidimensional_long", unit="cm", measurements=held, tolerance_abs=0.1) == "A"
    assert _ask_evidence(service, monkeypatch, quantity="bidimensional_long", unit="cm", measurements=held, tolerance_abs=0.01) == "B"


def test_a_task_that_names_no_quantity_is_read_as_an_equivalent_diameter(service, monkeypatch):
    held = {"m1": _mask(20.0), "m2": {**_caliper(), "long_mm": 20.3}}
    assert _ask_evidence(service, monkeypatch, quantity=None, unit="mm", measurements=held) == "A"


def test_a_short_axis_answer_cannot_be_corroborated_by_a_long_reading(service, monkeypatch):
    held = {"m1": _caliper(), "m2": _mask(5.0)}
    assert _ask_evidence(service, monkeypatch, quantity="bidimensional_short", unit="mm", measurements=held) == "B"


def test_calibration_can_be_asked_for_one_mode_so_modes_are_never_pooled(service):
    for mode in ("hints", "no_hints"):
        subjects.run_subject(service, subjects.get_subject("standin-operator"), pack_id=PACK, mode=mode)
    both = results.build_results(service)["calibration"]["answers_graded"]
    one = results.build_results(service, mode="hints")
    assert both == 2 * one["calibration"]["answers_graded"]
    assert {r["mode"] for r in one["subjects"]} == {"hints"}


def test_a_call_that_measured_nothing_does_not_lift_an_unaided_answer_above_d(service, monkeypatch):
    from types import SimpleNamespace

    from radion.bench.models import Tolerance

    monkeypatch.setattr(service, "_used_an_instrument", lambda live: True)  # list_toolsets ran
    task = SimpleNamespace(study="S1", hit_radius_mm=5.0, tolerance=Tolerance(abs=1.0, reason="t"),
                           answer=SimpleNamespace(quantity="point", unit="mm"))
    live = SimpleNamespace(measurements={})
    out = service._evidence(live, task, "point", {"point": (0.0, 0.0, 0.0)}, None, False)
    assert out["grade"] == "D"
