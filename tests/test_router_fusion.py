"""Router and fusion tests.

These cover the two claims the architecture makes about multi-model reasoning:
tools are selected conditionally (and the reasons are recorded), and
disagreement is preserved instead of averaged away.
"""

from __future__ import annotations

import pytest

from radion.domain.codes import C
from radion.domain.enums import (
    ConfidenceKind,
    Derivation,
    FindingStatus,
    Laterality,
    ObservationKind,
    Presence,
    Severity,
)
from radion.domain.evidence import Confidence, Measurement, Observation, Quantity, ToolRun
from radion.domain.geometry import GeometryRef, InstanceRef, PatientPoint
from radion.pipeline.hardware import detect_hardware
from radion.reasoning.fusion import fuse
from radion.tools.manifest import Maturity
from radion.tools.router import HardwareProfile, RoutingPolicy, route


def _obs(
    *,
    tool: str,
    concept=C.pulmonary_nodule,
    point=(0.0, 0.0, 0.0),
    presence=Presence.PRESENT,
    value=8.0,
    kind=ObservationKind.FINDING,
    derivation=Derivation.PREDICTED,
    confidence=None,
    severity=None,
    study_uid="1.2.3",
):
    geometry = GeometryRef(
        frame_of_reference_uid="1.2.3.4",
        point=PatientPoint(x=point[0], y=point[1], z=point[2]),
        instances=(InstanceRef(sop_instance_uid="1.2.3.4.5", series_uid="1.2.3.6"),),
    )
    return Observation(
        id=f"obs_{tool}_{point}_{value}",
        study_uid=study_uid,
        tool_run_id=f"run_{tool}",
        tool_id=tool,
        kind=kind,
        derivation=derivation,
        concept=concept,
        presence=presence,
        laterality=Laterality.LEFT,
        geometry=geometry,
        measurements=(
            Measurement(
                concept=C.diameter, quantity=Quantity(value=value, unit="mm", method="test")
            ),
        )
        if value is not None
        else (),
        confidence=confidence or Confidence.absent(),
        severity=severity,
    )


def _run(tool: str, study_uid="1.2.3") -> ToolRun:
    from datetime import UTC, datetime

    from radion.domain.evidence import InputRef, Provenance, ResourceUsage

    now = datetime.now(UTC)
    return ToolRun(
        id=f"run_{tool}",
        study_uid=study_uid,
        tool_id=tool,
        tool_version="1.0.0",
        status="succeeded",
        provenance=Provenance(
            tool_id=tool,
            tool_version="1.0.0",
            adapter="x:Y",
            adapter_version="1",
            platform_version="test",
            code_license="Apache-2.0",
            input=InputRef(study_uid=study_uid, series_uid="1.2.3.6", num_instances=100),
            started_at=now,
            finished_at=now,
            resource=ResourceUsage(wall_time_s=1.0),
        ),
    )


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def test_router_selects_tools_for_a_chest_ct(study_context, registry):
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16))
    assert plan.selected
    assert all(decision.score > 0 for decision in plan.selected)
    for decision in plan.skipped:
        assert plan.reason_for(decision.tool_id) != "not registered"


def test_router_explains_every_decision(study_context, registry):
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16))
    assert len(plan.decisions) == len(registry.all())
    for decision in plan.decisions:
        reason = plan.reason_for(decision.tool_id)
        assert reason and reason != "not registered"


def test_router_skips_tools_needing_a_gpu(study_context):
    from radion.domain.enums import BodyRegion, Modality, TaskKind
    from radion.tools.base import BaseAdapter, ToolResult
    from radion.tools.manifest import Capability, ResourceRequirement, ToolManifest
    from radion.tools.registry import ToolRegistry

    class GpuHungry(BaseAdapter):
        manifest = ToolManifest(
            id="test.gpu-hungry",
            name="GPU hungry",
            version="1.0.0",
            description="needs more VRAM than the host has",
            adapter="tests:GpuHungry",
            capabilities=(
                Capability(task=TaskKind.SEGMENTATION, modalities=(Modality.CT,), body_regions=(BodyRegion.CHEST,)),
            ),
            code_license="Apache-2.0",
            commercial_use=True,
            resources=ResourceRequirement(needs_gpu=True, min_vram_gb=24.0, estimated_gpu_seconds=30),
        )

        def analyze(self, ctx):  # noqa: ANN001, ANN201
            return ToolResult()

    registry = ToolRegistry()
    registry.register(GpuHungry)
    plan = route(study_context, registry, HardwareProfile(device="cuda", vram_gb=4.0, ram_gb=16))
    decision = plan.decisions[0]
    assert not decision.selected
    assert "VRAM" in plan.reason_for(decision.tool_id)


def test_router_skips_gpu_tools_on_a_cpu_only_host(study_context):
    from radion.domain.enums import BodyRegion, Modality, TaskKind
    from radion.tools.base import BaseAdapter, ToolResult
    from radion.tools.manifest import Capability, ResourceRequirement, ToolManifest
    from radion.tools.registry import ToolRegistry

    class NeedsGpu(BaseAdapter):
        manifest = ToolManifest(
            id="test.needs-gpu",
            name="Needs GPU",
            version="1.0.0",
            description="gpu only",
            adapter="tests:NeedsGpu",
            capabilities=(
                Capability(task=TaskKind.DETECTION, modalities=(Modality.CT,), body_regions=(BodyRegion.CHEST,)),
            ),
            code_license="Apache-2.0",
            commercial_use=True,
            resources=ResourceRequirement(needs_gpu=True, min_vram_gb=4.0),
        )

        def analyze(self, ctx):  # noqa: ANN001, ANN201
            return ToolResult()

    registry = ToolRegistry()
    registry.register(NeedsGpu)
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16))
    assert "requires a GPU" in plan.reason_for("test.needs-gpu")


def test_router_respects_disabled_tools(study_context, registry):
    policy = RoutingPolicy(disabled_tools=("radion.nodule-candidates",))
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16), policy)
    assert "radion.nodule-candidates" not in [d.tool_id for d in plan.selected]
    assert "disabled by policy" in plan.reason_for("radion.nodule-candidates")


def test_router_respects_allowlist(study_context, registry):
    policy = RoutingPolicy(enabled_tools=("radion.lung-density",))
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16), policy)
    assert [d.tool_id for d in plan.selected] == ["radion.lung-density"]
    assert "allowlist" in plan.reason_for("radion.nodule-candidates")


def test_router_caps_redundant_coverage(study_context, registry):
    """Two nodule detectors must not both run when redundancy is capped at 1."""
    policy = RoutingPolicy(max_per_concept=1)
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16), policy)
    selected = [decision.tool_id for decision in plan.selected]
    nodule_tools = {"radion.nodule-candidates", "radion.nodule-blob"}
    assert len(nodule_tools & set(selected)) == 1
    skipped = nodule_tools - set(selected)
    assert skipped
    reason = plan.reason_for(next(iter(skipped)))
    assert "coverage already satisfied" in reason


def test_router_allows_two_tools_on_one_concept_by_default(study_context, registry):
    """Default max_per_concept=2 exists precisely to enable disagreement."""
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16))
    selected = {decision.tool_id for decision in plan.selected}
    assert {"radion.nodule-candidates", "radion.nodule-blob"} <= selected


def test_router_respects_maturity_policy(study_context, registry):
    policy = RoutingPolicy(allow_maturity=(Maturity.CLINICALLY_VALIDATED,))
    plan = route(study_context, registry, HardwareProfile(device="cpu", ram_gb=16), policy)
    assert plan.selected == ()
    assert "maturity" in plan.reason_for("radion.lung-density")


def test_router_only_runs_region_specific_tools_where_they_apply(study_context, registry):
    """A non-chest study must not run chest tools, but generic ones still apply."""
    from radion.domain.enums import BodyRegion

    classification = study_context.classification.model_copy(update={"body_region": BodyRegion.BREAST})
    modified = study_context.model_copy(update={"classification": classification})
    plan = route(modified, registry, HardwareProfile(device="cpu", ram_gb=16))

    selected = {decision.tool_id for decision in plan.selected}
    assert "radion.nodule-candidates" not in selected
    assert "radion.lung-density" not in selected
    # Acquisition quality is region-agnostic by design.
    assert "radion.acquisition-quality" in selected
    assert any("body region" in " ".join(d.support.blocking) for d in plan.skipped)


def test_hardware_detection_returns_a_profile():
    profile = detect_hardware("cpu")
    assert profile.device == "cpu"
    assert profile.cpu_cores >= 1


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def test_two_agreeing_tools_produce_a_supported_finding():
    observed = [
        _obs(tool="tool.a", value=8.0, confidence=Confidence.probability(0.9, "platt-2024")),
        _obs(tool="tool.b", value=8.2, confidence=Confidence.probability(0.8, "platt-2024")),
    ]
    findings, conflicts = fuse(
        study_uid="1.2.3",
        observations=observed,
        runs=[_run("tool.a"), _run("tool.b")],
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.status is FindingStatus.SUPPORTED
    assert finding.presence is Presence.PRESENT
    assert finding.grade.value == "A"
    assert finding.consensus_confidence.kind is ConfidenceKind.PROBABILITY
    assert "noisy_or" in (finding.consolidation_method or "")
    assert conflicts == []


def test_presence_disagreement_is_preserved_as_a_conflict():
    observed = [
        _obs(tool="tool.a", presence=Presence.PRESENT),
        _obs(tool="tool.b", presence=Presence.ABSENT),
    ]
    findings, conflicts = fuse(
        study_uid="1.2.3", observations=observed, runs=[_run("tool.a"), _run("tool.b")]
    )
    assert findings[0].status is FindingStatus.CONFLICTING
    assert findings[0].presence is Presence.INDETERMINATE
    assert any(c.kind.value == "presence" for c in conflicts)
    # Both original observations survive.
    assert len(findings[0].observation_ids) == 2


def test_measurement_disagreement_is_quantified():
    observed = [
        _obs(tool="tool.a", value=6.0),
        _obs(tool="tool.b", value=12.0),
    ]
    findings, conflicts = fuse(
        study_uid="1.2.3", observations=observed, runs=[_run("tool.a"), _run("tool.b")]
    )
    measurement_conflicts = [c for c in conflicts if c.kind.value == "measurement"]
    assert measurement_conflicts
    assert measurement_conflicts[0].magnitude is not None
    assert measurement_conflicts[0].magnitude > 0.25
    # Conflicting measurements must not be silently averaged into one number.
    assert len(findings[0].measurements) == 2


def test_close_measurements_are_merged():
    observed = [_obs(tool="tool.a", value=8.0), _obs(tool="tool.b", value=8.4)]
    findings, conflicts = fuse(
        study_uid="1.2.3", observations=observed, runs=[_run("tool.a"), _run("tool.b")]
    )
    assert len(findings[0].measurements) == 1
    assert findings[0].measurements[0].quantity.value == pytest.approx(8.2, abs=0.01)
    assert not [c for c in conflicts if c.kind.value == "measurement"]


def test_distant_lesions_are_separate_findings():
    observed = [
        _obs(tool="tool.a", point=(0.0, 0.0, 0.0), value=8.0),
        _obs(tool="tool.a", point=(60.0, 0.0, 0.0), value=9.0),
    ]
    findings, _ = fuse(study_uid="1.2.3", observations=observed, runs=[_run("tool.a")])
    assert len(findings) == 2


def test_single_observation_is_labelled_single_source():
    findings, _ = fuse(
        study_uid="1.2.3", observations=[_obs(tool="tool.a")], runs=[_run("tool.a")]
    )
    assert findings[0].status is FindingStatus.SINGLE_SOURCE


def test_localised_and_global_observations_of_one_concept_corroborate():
    """Regression: a tool that localises and one that does not must still merge.

    The first clustering implementation bucketed localised and study-level
    observations separately, which turned "two tools agree" into "two findings,
    each from a single tool" - silently destroying corroboration.
    """
    localised = _obs(tool="tool.a", concept=C.pulmonary_emphysema, value=48.0, severity=Severity.SEVERE)
    global_ = _obs(
        tool="tool.b",
        concept=C.pulmonary_emphysema,
        value=55.0,
        severity=Severity.SEVERE,
        kind=ObservationKind.FINDING,
    )
    # Remove geometry from the second observation to model a study-level claim.
    global_ = global_.model_copy(update={"geometry": None})

    findings, conflicts = fuse(
        study_uid="1.2.3",
        observations=[localised, global_],
        runs=[_run("tool.a"), _run("tool.b")],
    )
    assert len(findings) == 1, "same concept must produce one finding, not two"
    assert findings[0].status is FindingStatus.SUPPORTED
    assert findings[0].grade.value in {"B", "C"}
    assert not [c for c in conflicts if c.kind.value == "presence"]


def test_two_global_claims_still_merge():
    a = _obs(tool="tool.a", concept=C.pulmonary_emphysema, value=48.0).model_copy(update={"geometry": None})
    b = _obs(tool="tool.b", concept=C.pulmonary_emphysema, value=48.0).model_copy(update={"geometry": None})
    findings, _ = fuse(study_uid="1.2.3", observations=[a, b], runs=[_run("tool.a"), _run("tool.b")])
    assert len(findings) == 1
    assert findings[0].status is FindingStatus.SUPPORTED


def test_measured_evidence_reaches_grade_b_without_calibration():
    observed = [
        _obs(tool="tool.a", derivation=Derivation.MEASURED, value=1291.0),
    ]
    findings, _ = fuse(study_uid="1.2.3", observations=observed, runs=[_run("tool.a")])
    assert findings[0].grade.value == "B"


def test_rule_based_evidence_caps_at_grade_c():
    observed = [
        _obs(tool="tool.a", derivation=Derivation.MEASURED, value=1291.0),
        _obs(tool="tool.b", derivation=Derivation.RULE_BASED, value=1291.0),
    ]
    findings, _ = fuse(
        study_uid="1.2.3", observations=observed, runs=[_run("tool.a"), _run("tool.b")]
    )
    assert findings[0].grade.value == "C"


def test_severity_disagreement_is_recorded():
    observed = [
        _obs(tool="tool.a", concept=C.pulmonary_emphysema, severity=Severity.MILD),
        _obs(tool="tool.b", concept=C.pulmonary_emphysema, severity=Severity.SEVERE),
    ]
    findings, conflicts = fuse(
        study_uid="1.2.3", observations=observed, runs=[_run("tool.a"), _run("tool.b")]
    )
    assert findings[0].severity is Severity.SEVERE
    assert any(c.kind.value == "severity" for c in conflicts)


def test_measurement_observations_do_not_become_findings():
    observed = [
        _obs(
            tool="tool.a",
            concept=C.laa_950,
            kind=ObservationKind.MEASUREMENT,
            derivation=Derivation.MEASURED,
            value=14.8,
        )
    ]
    findings, _ = fuse(study_uid="1.2.3", observations=observed, runs=[_run("tool.a")])
    assert findings == []


def test_finding_ids_are_stable_across_runs():
    observed = [_obs(tool="tool.a", point=(1.0, 2.0, 3.0))]
    first, _ = fuse(study_uid="1.2.3", observations=observed, runs=[_run("tool.a")])
    second, _ = fuse(study_uid="1.2.3", observations=observed, runs=[_run("tool.a")])
    assert first[0].id == second[0].id


def test_absent_findings_are_reported():
    observed = [_obs(tool="tool.a", presence=Presence.ABSENT, value=None)]
    findings, _ = fuse(study_uid="1.2.3", observations=observed, runs=[_run("tool.a")])
    assert findings[0].presence is Presence.ABSENT
    assert "No" in findings[0].summary
