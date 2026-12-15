"""Conditional tool routing.

The router answers three questions, and records its answer to all three:

1. *May* this tool run here (modality, anatomy, protocol, hardware)?
2. *Should* it run for this study (clinical task, cost, redundancy)?
3. Why did it not run? Every skipped tool keeps a reason, because "the AI found
   nothing" and "the AI was never asked" must never look the same in a report.

Cost control is explicit: tools are ranked, redundant coverage of the same
concept is capped, and GPU/wall-clock budgets are enforced before dispatch.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from radion.domain.codes import CodedConcept
from radion.domain.enums import Modality
from radion.domain.study import StudyContext
from radion.tools.manifest import Maturity, SupportDecision, ToolManifest
from radion.tools.registry import ToolEntry, ToolRegistry


class HardwareProfile(BaseModel):
    """What the host can actually do right now."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: str = "cpu"
    gpu_name: str | None = None
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    cpu_cores: int = 1

    @property
    def has_gpu(self) -> bool:
        return self.device == "cuda" and self.vram_gb > 0


class RoutingPolicy(BaseModel):
    """Deployment-level rules. Defaults are conservative."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled_tools: tuple[str, ...] | None = None
    disabled_tools: tuple[str, ...] = ()
    max_tools: int = Field(default=6, ge=1, le=32)
    max_per_concept: int = Field(
        default=2,
        ge=1,
        le=4,
        description="How many tools may cover the same (task, concept). 2 enables disagreement detection.",
    )
    max_gpu_seconds: float = Field(default=900.0, gt=0)
    max_wall_seconds: float = Field(default=1800.0, gt=0)
    max_vram_gb: float | None = None
    allow_maturity: tuple[Maturity, ...] = (Maturity.EXPERIMENTAL, Maturity.RESEARCH, Maturity.CLINICALLY_VALIDATED)
    require_commercial_use: bool = False
    clinical_task: str | None = None


class RoutingDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_id: str
    tool_version: str
    selected: bool
    score: float
    support: SupportDecision
    reasons: tuple[str, ...] = ()
    estimated_seconds: float | None = None
    estimated_gpu_seconds: float | None = None


class RoutingPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    study_uid: str
    modality: Modality
    body_region: str
    decisions: tuple[RoutingDecision, ...]
    policy: RoutingPolicy
    hardware: HardwareProfile

    @property
    def selected(self) -> tuple[RoutingDecision, ...]:
        return tuple(d for d in self.decisions if d.selected)

    @property
    def skipped(self) -> tuple[RoutingDecision, ...]:
        return tuple(d for d in self.decisions if not d.selected)

    def reason_for(self, tool_id: str) -> str:
        for d in self.decisions:
            if d.tool_id == tool_id:
                if d.selected:
                    return "selected: " + "; ".join(d.reasons or d.support.reasons) or "selected"
                if d.support.blocking:
                    return "ineligible: " + "; ".join(d.support.blocking)
                return "not selected: " + ("; ".join(d.reasons) or "outranked")
        return "not registered"


def _concept_key(manifest: ToolManifest) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    for cap in manifest.capabilities:
        for concept in cap.concepts:
            keys.append((cap.task.value, concept.urn))
    return keys


def _task_bonus(manifest: ToolManifest, policy: RoutingPolicy) -> float:
    """Prefer tools that match an explicitly requested clinical task."""
    if not policy.clinical_task:
        return 0.0
    task = policy.clinical_task.lower()
    if any(task in tag.lower() for tag in manifest.tags):
        return 0.1
    if task in manifest.description.lower():
        return 0.05
    return 0.0


def route(
    study: StudyContext,
    registry: ToolRegistry,
    hardware: HardwareProfile,
    policy: RoutingPolicy | None = None,
) -> RoutingPlan:
    policy = policy or RoutingPolicy()

    decisions: list[RoutingDecision] = []
    ranked: list[tuple[float, ToolEntry, SupportDecision]] = []

    for entry in registry.all():
        manifest = entry.manifest
        support = entry.instantiate().supports(study)
        reasons: list[str] = list(support.reasons)

        # -- hard gates ---------------------------------------------------
        if policy.enabled_tools is not None and manifest.id not in policy.enabled_tools:
            decisions.append(_reject(manifest, support, "not in enabled_tools allowlist"))
            continue
        if manifest.id in policy.disabled_tools:
            decisions.append(_reject(manifest, support, "disabled by policy"))
            continue
        if manifest.maturity not in policy.allow_maturity:
            decisions.append(_reject(manifest, support, f"maturity {manifest.maturity.value} not allowed by policy"))
            continue
        if policy.require_commercial_use and not manifest.commercial_use:
            decisions.append(_reject(manifest, support, "licence does not permit commercial use"))
            continue
        if not support.supported:
            decisions.append(_reject(manifest, support, None))
            continue

        req = manifest.resources
        if req.needs_gpu and not hardware.has_gpu:
            decisions.append(_reject(manifest, support, "requires a GPU; none available"))
            continue
        max_vram = policy.max_vram_gb if policy.max_vram_gb is not None else hardware.vram_gb
        if req.needs_gpu and req.min_vram_gb > max_vram:
            decisions.append(
                _reject(manifest, support, f"needs {req.min_vram_gb:.1f} GB VRAM, host allows {max_vram:.1f} GB")
            )
            continue
        if req.min_ram_gb and req.min_ram_gb > hardware.ram_gb > 0:
            decisions.append(_reject(manifest, support, f"needs {req.min_ram_gb:.1f} GB RAM"))
            continue

        score = support.score + _task_bonus(manifest, policy)
        # Slight preference for pixel-level evidence and validated tools.
        if any(c.produces_geometry for c in manifest.capabilities):
            score += 0.05
        if manifest.maturity is Maturity.CLINICALLY_VALIDATED:
            score += 0.03
        ranked.append((min(score, 1.0), entry, support))

    ranked.sort(key=lambda item: (-item[0], item[1].manifest.id))

    chosen: list[tuple[float, ToolEntry, SupportDecision]] = []
    coverage: dict[tuple[str, str], int] = {}
    gpu_budget = policy.max_gpu_seconds
    wall_budget = policy.max_wall_seconds

    for score, entry, support in ranked:
        manifest = entry.manifest
        reasons: list[str] = []
        if len(chosen) >= policy.max_tools:
            decisions.append(_reject(manifest, support, f"max_tools={policy.max_tools} reached"))
            continue

        keys = _concept_key(manifest)
        saturated = [k for k in keys if coverage.get(k, 0) >= policy.max_per_concept]
        if keys and len(saturated) == len(keys):
            decisions.append(
                _reject(manifest, support, f"concept coverage already satisfied ({saturated[0][1]})")
            )
            continue

        gpu_cost = manifest.resources.estimated_gpu_seconds or 0.0
        wall_cost = manifest.resources.estimated_seconds
        if gpu_cost > gpu_budget:
            decisions.append(_reject(manifest, support, "GPU-second budget exhausted"))
            continue
        if wall_cost > wall_budget:
            decisions.append(_reject(manifest, support, "wall-clock budget exhausted"))
            continue

        for k in keys:
            coverage[k] = coverage.get(k, 0) + 1
        gpu_budget -= gpu_cost
        wall_budget -= wall_cost
        chosen.append((score, entry, support))
        reasons.append(f"score {score:.2f}")
        if manifest.resources.needs_gpu:
            reasons.append(f"~{gpu_cost:.0f} GPU-s")
        decisions.append(
            RoutingDecision(
                tool_id=manifest.id,
                tool_version=manifest.version,
                selected=True,
                score=round(score, 3),
                support=support,
                reasons=tuple(reasons),
                estimated_seconds=manifest.resources.estimated_seconds,
                estimated_gpu_seconds=manifest.resources.estimated_gpu_seconds,
            )
        )

    order = {d.tool_id: i for i, d in enumerate(decisions)}
    decisions.sort(key=lambda d: (not d.selected, -d.score, order[d.tool_id]))

    return RoutingPlan(
        study_uid=study.study_uid,
        modality=study.classification.modality,
        body_region=study.classification.body_region.value,
        decisions=tuple(decisions),
        policy=policy,
        hardware=hardware,
    )


def _reject(manifest: ToolManifest, support: SupportDecision, reason: str | None) -> RoutingDecision:
    reasons = (reason,) if reason else tuple()
    return RoutingDecision(
        tool_id=manifest.id,
        tool_version=manifest.version,
        selected=False,
        score=0.0,
        support=support,
        reasons=reasons,
    )


def concepts_of(plan: RoutingPlan, registry: ToolRegistry) -> set[CodedConcept]:
    """Union of concepts the selected tools can speak about."""
    concepts: set[CodedConcept] = set()
    for decision in plan.selected:
        for cap in registry.get(decision.tool_id).manifest.capabilities:
            concepts.update(cap.concepts)
    return concepts
