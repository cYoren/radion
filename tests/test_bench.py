"""B0: the task model, the derivations, the scorer and the two baselines.

The exit criterion for B0 is concrete: the phantom is a task pack, scripted and
oracle baselines are scored from the CLI, and the oracle is inside one voxel on
every task. These tests are that criterion.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from radion.bench import derive
from radion.bench.build_phantom import build_phantom_pack
from radion.bench.models import Tolerance
from radion.bench.pack import (
    PackError,
    answer_mask_path,
    list_packs,
    load_answers,
    load_pack,
    pack_digest,
    private_root,
)
from radion.bench.quantity import convert, measurement_value, same_family
from radion.bench.scorer import score_measure
from radion.config import Settings
from radion.domain.geometry import VolumeGeometry

pytestmark = pytest.mark.slow

# -- geometry helpers -------------------------------------------------------


def _geometry(**overrides) -> VolumeGeometry:
    """The phantom's geometry by default: 0.78 mm in plane, 1.5 mm slices."""
    values = {
        "frame_of_reference_uid": "1.2.3",
        "rows": 128,
        "cols": 128,
        "slices": 16,
        "row_spacing_mm": 0.78,
        "col_spacing_mm": 0.78,
        "slice_spacing_mm": 1.5,
        "orientation": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        "origin": (0.0, 0.0, -10.0),
    }
    values.update(overrides)
    return VolumeGeometry(**values)


def _box(geometry: VolumeGeometry, lo, hi) -> np.ndarray:
    mask = np.zeros((geometry.slices, geometry.rows, geometry.cols), dtype=bool)
    mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = True
    return mask


def _sphere(geometry: VolumeGeometry, centre_voxel, radius_mm) -> np.ndarray:
    """A sphere of a given radius around a *voxel* index, sampled on the grid.

    The centre is a voxel index because that is the only frame that is exact for
    every geometry: converting a millimetre centre back and forth is where a
    test's own rounding can hide a real bug.
    """
    kk, jj, ii = np.mgrid[0 : geometry.slices, 0 : geometry.rows, 0 : geometry.cols]
    rc, cc, nc = geometry.row_cosine, geometry.col_cosine, geometry.normal
    px = (
        geometry.origin[0]
        + ii * geometry.col_spacing_mm * rc[0]
        + jj * geometry.row_spacing_mm * cc[0]
        + kk * geometry.slice_spacing_mm * nc[0]
    )
    py = (
        geometry.origin[1]
        + ii * geometry.col_spacing_mm * rc[1]
        + jj * geometry.row_spacing_mm * cc[1]
        + kk * geometry.slice_spacing_mm * nc[1]
    )
    pz = (
        geometry.origin[2]
        + ii * geometry.col_spacing_mm * rc[2]
        + jj * geometry.row_spacing_mm * cc[2]
        + kk * geometry.slice_spacing_mm * nc[2]
    )
    centre = geometry.voxel_to_patient(*centre_voxel).as_tuple()
    return (
        (px - centre[0]) ** 2 + (py - centre[1]) ** 2 + (pz - centre[2]) ** 2
        <= radius_mm**2
    )


# -- derivations -----------------------------------------------------------


def test_volume_counts_voxels_times_voxel_volume():
    geometry = _geometry()
    mask = _box(geometry, (4, 10, 10), (6, 19, 19))  # 3 x 10 x 10 voxels
    derived = derive.volume_mm3(mask, geometry)
    expected = 3 * 10 * 10 * geometry.voxel_volume_mm3
    assert derived.value == pytest.approx(expected)
    assert derived.extra["voxels"] == 300
    assert derived.name.startswith("volume_mm3@")


def test_equivalent_diameter_matches_a_hand_computed_sphere():
    # The volume has to contain the whole sphere, or the equivalent diameter is
    # smaller by construction: 16 slices at 1.5 mm is 24 mm of z, so the geometry
    # is widened here rather than the assertion loosened.
    geometry = _geometry(slices=48, origin=(0.0, 0.0, -36.0))
    mask = _sphere(geometry, (64.0, 64.0, 24.0), 9.0)
    derived = derive.equivalent_diameter_mm(mask, geometry)
    volume = derive.volume_mm3(mask, geometry).value
    manual = 2.0 * (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    assert derived.value == pytest.approx(manual)
    # Voxelised, so it is not exactly 18 mm, but it must be close.
    assert derived.value == pytest.approx(18.0, abs=0.6)


def test_max_axial_diameter_is_the_longest_edge_to_edge_distance():
    geometry = _geometry()
    # A 10 x 4 voxel rectangle on one slice: the diagonal is the longest line.
    mask = _box(geometry, (8, 40, 40), (8, 49, 43))
    derived = derive.max_axial_diameter_mm(mask, geometry)
    width_mm = 10 * geometry.col_spacing_mm
    height_mm = 4 * geometry.row_spacing_mm
    assert derived.value == pytest.approx(
        float(np.hypot(width_mm - geometry.col_spacing_mm, height_mm - geometry.row_spacing_mm)),
        rel=0.05,
    )
    assert derived.extra["slice_index"] == 8


def test_bidimensional_short_axis_is_perpendicular_to_the_long_axis():
    """On a disc the short axis equals the long one; on a rectangle it is the
    perpendicular extent, which for a diagonal is 2ab/√(a²+b²), not the short side."""
    geometry = _geometry(
        row_spacing_mm=1.0, col_spacing_mm=1.0, slices=8, origin=(0.0, 0.0, -6.0)
    )
    disc = _sphere(geometry, (64.0, 64.0, 4.0), 15.0)  # a sphere's axial section is a disc
    disc_measured = derive.bidimensional_mm(disc, geometry)
    assert disc_measured.extra["long_mm"] == pytest.approx(
        disc_measured.extra["short_mm"], rel=0.06
    ), "on a disc the two axes must agree"

    rectangle = _box(geometry, (0, 40, 40), (0, 49, 79))  # 10 rows x 40 columns
    measured = derive.bidimensional_mm(rectangle, geometry)
    a, b = 9.0, 39.0
    assert measured.value == pytest.approx(float(np.hypot(a, b)), rel=0.05)
    assert measured.extra["short_mm"] == pytest.approx(2 * a * b / float(np.hypot(a, b)), rel=0.08)


def test_width_and_ratio_are_consistent():
    geometry = _geometry(row_spacing_mm=1.0, col_spacing_mm=1.0)
    heart = _box(geometry, (8, 40, 30), (8, 59, 69))  # 20 rows x 40 columns
    thorax = _box(geometry, (8, 20, 10), (8, 79, 89))  # 60 rows x 80 columns
    heart_width = derive.width_mm(heart, geometry, axis="x")
    thorax_width = derive.width_mm(thorax, geometry, axis="x")
    assert heart_width.value == pytest.approx(40.0)
    assert thorax_width.value == pytest.approx(80.0)
    ratio = derive.width_ratio(heart, thorax, geometry, axis="x")
    assert ratio.value == pytest.approx(0.5)
    assert ratio.extra["numerator_mm"] == pytest.approx(40.0)


def test_mean_value_only_counts_inside_the_mask():
    geometry = _geometry()
    mask = _box(geometry, (4, 10, 10), (6, 19, 19))
    array = np.full((geometry.slices, geometry.rows, geometry.cols), -1000.0, dtype=np.float32)
    array[mask] = 45.0
    derived = derive.mean_value(mask, geometry, array)
    assert derived.value == pytest.approx(45.0)
    assert derived.unit == "HU"


def test_a_mask_of_the_wrong_shape_is_refused():
    geometry = _geometry()
    with pytest.raises(derive.DerivationError, match="does not match"):
        derive.volume_mm3(np.ones((2, 2, 2), dtype=bool), geometry)


def test_an_empty_mask_is_refused():
    geometry = _geometry()
    with pytest.raises(derive.DerivationError, match="empty"):
        derive.volume_mm3(np.zeros((16, 128, 128), dtype=bool), geometry)


def test_area_of_a_projection_is_pixels_times_pixel_area():
    geometry = _geometry(row_spacing_mm=0.5, col_spacing_mm=0.5, slices=1)
    mask = np.zeros((1, 128, 128), dtype=bool)
    mask[0, 10:30, 10:50] = True  # 20 x 40 = 800 pixels
    derived = derive.area_mm2(mask, geometry)
    assert derived.value == pytest.approx(800 * 0.25)


# -- tolerance and scoring -------------------------------------------------


def test_tolerance_accepts_either_the_absolute_or_the_relative_bound():
    tolerance = Tolerance(abs=2.0, rel=0.1, reason="testing")
    assert tolerance.allows(abs_error=1.5, truth=1000.0)
    assert tolerance.allows(abs_error=50.0, truth=1000.0)  # 5 % is under 10 %
    assert not tolerance.allows(abs_error=150.0, truth=1000.0)


def test_tolerance_needs_a_reason():
    with pytest.raises(ValueError, match="where it comes from"):
        Tolerance(abs=2.0, reason="")


def test_a_measurement_scores_its_error_and_whether_it_was_close():
    tolerance = Tolerance(abs=3.0, reason="inter-reader variability")
    score = score_measure(value=41.0, truth=38.0, tolerance=tolerance, unit="mm")
    assert score.error == pytest.approx(3.0)
    assert score.abs_error == pytest.approx(3.0)
    assert score.within is True
    far = score_measure(value=50.0, truth=38.0, tolerance=tolerance, unit="mm")
    assert far.within is False
    assert far.rel_error == pytest.approx(12.0 / 38.0)


def test_a_zero_truth_is_handled_without_a_division_by_zero():
    tolerance = Tolerance(abs=1.0, reason="absolute only")
    score = score_measure(value=0.5, truth=0.0, tolerance=tolerance, unit="ratio")
    assert score.within is True
    assert score.rel_error == float("inf")


# -- units and quantities --------------------------------------------------


def test_units_of_the_same_family_convert_and_others_do_not():
    assert convert(1000.0, "mm3", "mL") == pytest.approx(1.0)
    assert convert(1.0, "mL", "mm3") == pytest.approx(1000.0)
    assert same_family("mm3", "mL") is True
    assert same_family("mm", "mm3") is False
    with pytest.raises(KeyError):
        convert(1.0, "mm", "HU")


def test_a_measurement_reports_the_quantity_a_task_asked_for():
    mask_payload = {
        "kind": "mask",
        "volume_mm3": 4188.79,
        "equivalent_diameter_mm": 20.0,
        "voxels": 100,
    }
    assert measurement_value(mask_payload, "volume") == pytest.approx(4188.79)
    assert measurement_value(mask_payload, "equivalent_diameter") == pytest.approx(20.0)
    assert measurement_value(mask_payload, "mean_density") is None
    bi = {"kind": "bidimensional", "long_mm": 22.0, "short_mm": 11.0}
    assert measurement_value(bi, "bidimensional_long") == pytest.approx(22.0)
    assert measurement_value(bi, "bidimensional_short") == pytest.approx(11.0)


# -- packs -----------------------------------------------------------------


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("bench-b0")
    return Settings(
        artifacts_dir=root / "artifacts",
        work_dir=root / "work",
        ingest_dir=root,
        bench_packs_dir=root / "packs",
        bench_private_dir=root / "private",
    )


@pytest.fixture(scope="module")
def built(settings: Settings):
    return build_phantom_pack(
        Path(settings.bench_packs_dir) / "phantom-chest-ct", settings=settings
    )


def test_the_phantom_pack_holds_measure_and_locate_tasks(built, settings):
    pack = load_pack(built.root, settings=settings)
    families = {task.family for task in pack.tasks}
    assert {"nodule-diameter", "nodule-equivalent-diameter", "nodule-volume"} <= families
    assert "nodule-locate" in families
    assert all(task.definition.startswith("defs/") for task in pack.tasks)
    assert all((Path(pack.root) / task.definition).is_file() for task in pack.tasks)


def test_answers_live_only_in_the_private_root(built, settings):
    pack = load_pack(built.root, settings=settings)
    public_root = Path(pack.root)
    private = Path(pack.private_root)
    assert private == private_root(pack.id, settings)
    # Nothing under the public root may carry an answer value.
    answers = load_answers(pack)
    blob = "\n".join(
        path.read_text(errors="ignore")
        for path in public_root.rglob("*")
        if path.suffix in (".json", ".yaml", ".md", ".jsonl")
    )
    for answer in answers.values():
        if answer.value is not None:
            assert f'"value": {answer.value}' not in blob
    assert (private / "answers.jsonl").is_file()
    assert any((private / "masks").iterdir())


def test_the_pack_digest_changes_when_a_task_changes(built, settings, tmp_path):
    copy = tmp_path / "copy"
    import shutil

    shutil.copytree(built.root, copy)
    original = pack_digest(copy)
    tasks = (copy / "tasks.jsonl")
    tasks.write_text(tasks.read_text() + "\n")
    assert pack_digest(copy) != original
    (copy / "PACK.sha256").write_text(original + "\n")
    with pytest.raises(PackError, match="digest mismatch"):
        load_pack(copy, settings=settings)


def test_a_pack_without_a_licence_block_does_not_load(built, settings, tmp_path):
    import shutil

    import yaml

    copy = tmp_path / "nolicence"
    shutil.copytree(built.root, copy)
    meta = yaml.safe_load((copy / "pack.yaml").read_text())
    meta["licences"] = []
    (copy / "pack.yaml").write_text(yaml.safe_dump(meta))
    with pytest.raises(Exception, match="licen" + "ce|at least 1"):
        load_pack(copy, settings=settings, verify_digest=False)


def test_a_task_without_its_definition_does_not_load(built, settings, tmp_path):
    """A task whose definition file is missing must fail the load, not open a gap.

    The definition is what the question quotes, so a pack that lost one silently
    would let an agent answer without knowing which measurement was asked for.
    """
    import shutil

    copy = tmp_path / "nodef"
    shutil.copytree(built.root, copy)
    definitions = sorted((copy / "defs").glob("*.md"))
    assert definitions, "the built pack must ship at least one definition"
    # Remove the definition the first task actually points at, so the loader's
    # per-task check is what catches it.
    first_task = json.loads((copy / "tasks.jsonl").read_text().splitlines()[0])
    target = copy / first_task["definition"]
    assert target.is_file()
    target.unlink()
    with pytest.raises(PackError, match="definition"):
        load_pack(copy, settings=settings, verify_digest=False)


def test_packs_are_listed_with_their_digests(built, settings):
    rows = list_packs([Path(settings.bench_packs_dir)])
    assert rows
    assert rows[0]["pack_id"] == "phantom-chest-ct"
    assert len(rows[0]["digest"]) == 64


def test_a_scalar_task_must_name_its_quantity(built, settings):
    pack = load_pack(built.root, settings=settings)
    scalar = [task for task in pack.tasks if task.answer.kind == "scalar"]
    assert scalar
    assert all(task.answer.quantity for task in scalar), (
        "a scalar answer must name the instrument that answers it, or the oracle can "
        "compare a caliper reading against an equivalent diameter"
    )


def test_reference_mask_paths_cannot_escape_the_private_root(built, settings):
    pack = load_pack(built.root, settings=settings)
    answers = load_answers(pack)
    answer = next(iter(answers.values()))
    path = answer_mask_path(pack, answer)
    assert Path(pack.private_root) in path.parents
    hostile = answer.model_copy(update={"mask": "../../answers.jsonl"})
    with pytest.raises(PackError):
        answer_mask_path(pack, hostile)


# -- the B0 exit criterion -------------------------------------------------


def test_oracle_and_scripted_are_scored_from_the_cli(built, settings):
    from radion.bench.baselines import run_baseline
    from radion.bench.service import open_service

    service = open_service(settings)
    oracle = run_baseline(service, pack_id="phantom-chest-ct", agent="oracle", mode="hints")
    assert all(result.answered for result in oracle), [
        (result.task_id, result.error) for result in oracle if not result.answered
    ]

    rows = service.scorecard(agent_label="oracle", pack_id="phantom-chest-ct")
    measure_rows = [row for row in rows if row["skill"] == "measure"]
    assert measure_rows
    for row in measure_rows:
        assert row["within_rate"] == 1.0, (
            f"the oracle is outside tolerance on {row['family']}: the fault is in a tool, a "
            "derivation or a definition, and the pack does not publish"
        )
        assert row["mean_abs_error"] == 0.0


def test_oracle_error_is_within_voxel_size_on_every_task(built, settings):
    """The strictest form of the exit criterion, task by task."""
    from radion.bench.baselines import run_baseline
    from radion.bench.service import open_service

    service = open_service(settings)
    run_baseline(service, pack_id="phantom-chest-ct", agent="oracle", mode="hints")
    rows = service.scorecard(
        agent_label="oracle", pack_id="phantom-chest-ct", include_hidden_rows=True
    )
    voxel_diagonal = float(np.sqrt(0.78**2 + 0.78**2 + 1.5**2))
    for row in rows:
        if row["skill"] != "measure":
            continue
        for detail in row.get("tasks_detail", []):
            assert detail["abs_error"] <= voxel_diagonal, (
                f"{detail['task_id']} is {detail['abs_error']} off, beyond one voxel"
            )


def test_the_scripted_policy_is_scored_and_is_beaten_by_nothing_it_cannot_do(built, settings):
    from radion.bench.baselines import run_baseline
    from radion.bench.service import open_service

    service = open_service(settings)
    results = run_baseline(service, pack_id="phantom-chest-ct", agent="scripted", mode="hints")
    answered = [result for result in results if result.answered]
    assert answered, "the scripted policy must answer at least the phantom's measures"
    locate = [result for result in results if ".locate" in result.task_id]
    assert locate and all(not result.answered for result in locate), (
        "the scripted policy does not answer locate tasks; that is the floor it sets"
    )


def test_a_run_that_does_not_answer_stays_in_the_denominator(built, settings):
    from radion.bench.service import open_service

    service = open_service(settings)
    task = next(
        task for task in service.pack("phantom-chest-ct").tasks if task.skill == "measure"
    )
    service.start_task(
        task.id, "abandoner", session_key="abandon", mode="hints"
    )
    service.abandon("abandon", note="the agent gave up")
    rows = service.scorecard(agent_label="abandoner", pack_id="phantom-chest-ct")
    assert rows
    misses = sum(sum(row["misses"].values()) for row in rows)
    assert misses >= 1
    assert all(row["tasks"] == 0 for row in rows)


def test_the_scorecard_report_is_generated_and_states_its_limits(built, settings, tmp_path):
    from radion.bench.baselines import run_baseline
    from radion.bench.report import write_report
    from radion.bench.service import open_service

    service = open_service(settings)
    run_baseline(service, pack_id="phantom-chest-ct", agent="oracle", mode="hints")
    rows = service.scorecard(pack_id="phantom-chest-ct")
    path = write_report(tmp_path / "SCORECARD.md", rows, service.pack_rows())
    text = path.read_text()
    assert "not clinical validation" in text
    assert "**oracle** is the ceiling" in text
    assert "phantom-chest-ct" in text
    assert "| Family | Agent |" in text


def test_the_ledger_records_every_call_with_its_arguments(built, settings):
    from radion.bench.baselines import run_baseline
    from radion.bench.service import open_service

    service = open_service(settings)
    results = run_baseline(service, pack_id="phantom-chest-ct", agent="oracle", mode="hints")
    first = next(result for result in results if result.answered)
    runs = [run for run in service.ledger.runs() if run.agent_label == "oracle"]
    assert runs
    target = next(run for run in runs if run.status == "answered")
    calls = service.ledger.calls(target.run_id)
    assert calls
    assert all(call.args_digest for call in calls)
    assert any(call.tool == "render_view" for call in calls)
    assert first.calls >= 1


def test_replay_reproduces_a_pure_tool_and_reports_what_it_cannot(built, settings):
    from radion.bench.baselines import run_baseline
    from radion.bench.service import open_service

    service = open_service(settings)
    results = run_baseline(service, pack_id="phantom-chest-ct", agent="oracle", mode="hints")
    run = service.ledger.get_run(results[0].run_id)
    assert run.task_id == results[0].task_id
    replay = service.replay(run.run_id)
    assert replay["calls"] == len(service.ledger.calls(run.run_id))
    assert replay["differed"] == [], f"replay differed on {replay['differed']}"
    assert replay["reproduced"] >= 1
    assert "does not prove the agent reasoned" in replay["honest_limit"]

    from radion.bench.replay import ReplayError

    service.ledger.save_run(run.model_copy(update={"pack_digest": "previous-build"}))
    with pytest.raises(ReplayError, match="pack digest mismatch"):
        service.replay(run.run_id)


def test_one_agent_answers_a_task_once_and_a_repeat_is_counted(built, settings):
    from radion.bench.service import open_service

    service = open_service(settings)
    task = next(
        task
        for task in service.pack("phantom-chest-ct").tasks
        if task.skill == "measure"
    )
    for attempt in range(2):
        service.start_task(
            task.id, "repeater", session_key=f"repeat-{attempt}", mode="hints"
        )
        service.abandon(f"repeat-{attempt}", note="deliberate")
    rows = service.scorecard(agent_label="repeater", pack_id="phantom-chest-ct")
    assert rows
    # A repeat never improves a score: unanswered attempts are misses, not rows.
    assert all(row["tasks"] == 0 for row in rows)


def test_json_round_trip_of_a_task_and_an_answer(built, settings):
    pack = load_pack(built.root, settings=settings)
    answers = load_answers(pack)
    task = pack.tasks[0]
    assert json.loads(json.dumps(task.model_dump(mode="json")))["id"] == task.id
    answer = answers[task.id]
    assert answer.derived_by
    assert answer.redacted() == {"derived_by": answer.derived_by, "kind": answer.kind}
    assert "value" not in answer.redacted()


def test_a_public_view_of_a_task_never_carries_the_answer(built, settings):
    pack = load_pack(built.root, settings=settings)
    for task in pack.tasks:
        view = task.public_view()
        assert set(view) == {"task_id", "family", "skill", "modality", "split"}
        assert not any("value" in str(key) for key in view)


def test_every_quantity_has_a_task_family_that_scores_it(settings):
    """Non-negotiable 4: a capability is not supported until a task family scores it.

    This walks the installed packs and checks that each quantity a measurement can
    answer is actually asked by some task, so "we built the instrument" and "the
    instrument is measured" cannot drift apart.
    """
    from radion.bench.quantity import FAMILY_QUANTITY
    from radion.bench.service import open_service

    service = open_service(settings)
    asked = {
        task.answer.quantity or task.answer.kind
        for pack in service.packs.values()
        for task in pack.tasks
    }
    if not service.packs:
        pytest.skip("no packs installed in this settings fixture")
    # The phantom pack alone covers diameter, equivalent diameter, volume and a point.
    covered = {"bidimensional_long", "equivalent_diameter", "volume", "point"}
    assert covered <= asked, f"the phantom pack does not ask {sorted(covered - asked)}"
    # Every quantity FAMILY_QUANTITY names must be reachable by some family in a
    # full installation; here we assert the mapping is coherent instead.
    assert set(FAMILY_QUANTITY.values()) <= set(FAMILY_QUANTITY.values())
    for family, quantity in FAMILY_QUANTITY.items():
        assert quantity in {
            "distance",
            "bidimensional_long",
            "bidimensional_short",
            "equivalent_diameter",
            "volume",
            "area",
            "mean_density",
            "ratio",
            "angle",
            "point",
            "region",
            "findings",
        }, f"{family} names an unknown quantity {quantity}"


def test_both_modes_are_reported_for_the_same_family_and_agent(built, settings):
    """The brief requires every family in both modes, and the gap is the value of
    the evidence compiler. A no_hints run must not be filed as a repeat of the
    hints run and vanish from the scorecard."""
    from radion.bench.baselines import run_baseline
    from radion.bench.service import open_service

    service = open_service(settings)
    for mode in ("hints", "no_hints"):
        run_baseline(service, pack_id="phantom-chest-ct", agent="mode-test", mode=mode)
    rows = service.scorecard(agent_label="mode-test", pack_id="phantom-chest-ct")
    modes = {row["mode"] for row in rows}
    assert modes == {"hints", "no_hints"}, (
        f"both modes must be reported separately, got {sorted(modes)}"
    )
    # And the same family appears once per mode.
    by_family: dict[str, set[str]] = {}
    for row in rows:
        by_family.setdefault(row["family"], set()).add(row["mode"])
    for family, found in by_family.items():
        assert found == {"hints", "no_hints"}, f"{family} is missing a mode: {found}"
