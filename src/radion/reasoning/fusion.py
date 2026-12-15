"""Fusion: turning independent observations into findings, without hiding disagreement.

A finding is a *view* over observations, not a replacement for them. The rules
are deliberately conservative and deterministic:

* Observations are clustered by concept, anatomy and (for localised findings)
  proximity. Distant lesions stay separate even if their concept matches.
* Presence is decided by counting, not by averaging: "present" and "absent" from
  two tools is a conflict, and a conflict is a first-class output.
* Consensus confidence is a noisy-OR over calibrated probabilities, and it is
  labelled as such. Mixing calibrated and heuristic confidence never produces a
  probability - it produces a heuristic consensus with the spread recorded.
* Measurement disagreement is reported with a magnitude, because "6 mm vs 12 mm"
  matters more clinically than "two models disagreed".

Nothing here invents evidence. If only one tool spoke, the finding says so.
"""

from __future__ import annotations

import itertools

from radion.domain.enums import (
    ConfidenceKind,
    ConflictKind,
    FindingStatus,
    Laterality,
    ObservationKind,
    Presence,
    Severity,
    UncertaintyKind,
)
from radion.domain.evidence import (
    Confidence,
    Conflict,
    Finding,
    Measurement,
    Observation,
    PipelineMetrics,
    ToolRun,
    content_id,
)
from radion.reasoning.grading import grade_finding

# Two observations of the same concept closer than this are the same lesion.
LOCATION_MERGE_MM = 15.0
# Relative difference in a measurement above which we call it a disagreement.
MEASUREMENT_TOLERANCE = 0.25
# Radius beyond which a cluster is internally inconsistent about location.
LOCATION_CONFLICT_MM = 15.0

MEASUREMENT_PRIORITY = ("SCT:81827009", "SCT:118565006", "SCT:42798000", "DCM:112181")


def fuse(
    *,
    study_uid: str,
    observations: list[Observation],
    runs: list[ToolRun],
) -> tuple[list[Finding], list[Conflict]]:
    runs_by_id = {r.id: r for r in runs}
    # A measurement is a quantity, not an assertion about the patient. Standalone
    # measurements stay in the evidence graph and appear in the report's
    # quantitative section, but they do not become "findings" - otherwise every
    # histogram statistic would look like a pathology.
    reported = [
        o
        for o in observations
        if o.kind not in (ObservationKind.TEXT, ObservationKind.MEASUREMENT)
    ]

    groups = _cluster_all(reported)

    findings: list[Finding] = []
    conflicts: list[Conflict] = []

    for group in groups:
        finding, finding_conflicts = _build_finding(study_uid, group, runs_by_id)
        findings.append(finding)
        conflicts.extend(finding_conflicts)

    findings.sort(key=lambda f: (f.presence is not Presence.PRESENT, f.concept.display))
    return findings, conflicts


def _cluster_all(observations: list[Observation]) -> list[list[Observation]]:
    """Cluster observations into candidate findings.

    Observations are first grouped by (concept, anatomy, laterality). Within a
    group, *localised* observations are sub-clustered by proximity so two
    separate lesions never merge. Observations that carry no location join the
    single proximity cluster when there is exactly one - a study-level "emphysema
    present" statement corroborates a localised one.

    Splitting localised and study-level observations into separate buckets (the
    first implementation) silently turned corroboration into "two findings, each
    from one tool". That is the opposite of what this module exists to do, so it
    is covered by a regression test.
    """
    groups: dict[tuple[str, str, str], list[Observation]] = {}
    for obs in observations:
        if obs.kind is ObservationKind.QUALITY:
            # Technical quality is about the acquisition, not a lesion; keep it
            # in its own concept group rather than letting it cluster spatially.
            key = (obs.concept.urn, "quality", "n/a")
        else:
            key = (
                obs.concept.urn,
                obs.anatomy.urn if obs.anatomy else "",
                obs.laterality.value,
            )
        groups.setdefault(key, []).append(obs)

    clusters: list[list[Observation]] = []
    for _, items in groups.items():
        localised = [o for o in items if o.geometry is not None and o.geometry.point is not None]
        unlocalised = [o for o in items if o not in localised]

        proximity: list[list[Observation]] = []
        if localised:
            groups_uf = _UnionFind(len(localised))
            for i, j in itertools.combinations(range(len(localised)), 2):
                point_i = localised[i].geometry.point if localised[i].geometry else None
                point_j = localised[j].geometry.point if localised[j].geometry else None
                if (
                    point_i is not None
                    and point_j is not None
                    and point_i.distance_to(point_j) <= LOCATION_MERGE_MM
                ):
                    groups_uf.union(i, j)
            buckets: dict[int, list[Observation]] = {}
            for index, obs in enumerate(localised):
                buckets.setdefault(groups_uf.find(index), []).append(obs)
            proximity = list(buckets.values())

        if len(proximity) == 1 and unlocalised:
            proximity[0].extend(unlocalised)
            clusters.extend(proximity)
        elif proximity:
            clusters.extend(proximity)
            if unlocalised:
                # Several lesions and no way to attribute the global statement:
                # keep it separate rather than guessing which lesion it means.
                clusters.append(unlocalised)
        elif unlocalised:
            clusters.append(unlocalised)
    return clusters


class _UnionFind:
    """Small, explicit union-find. No closures over loop variables."""

    __slots__ = ("_parent",)

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, index: int) -> int:
        parent = self._parent
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self._parent[root_b] = root_a


def _build_finding(
    study_uid: str,
    group: list[Observation],
    runs_by_id: dict[str, ToolRun],
) -> tuple[Finding, list[Conflict]]:
    group = sorted(group, key=lambda o: (o.tool_id, o.id))
    concept = group[0].concept
    anatomy = next((o.anatomy for o in group if o.anatomy), None)
    laterality = _majority_laterality(group)

    present = [o for o in group if o.presence is Presence.PRESENT]
    absent = [o for o in group if o.presence is Presence.ABSENT]
    indeterminate = [o for o in group if o.presence is Presence.INDETERMINATE]
    tools_present = {o.tool_id for o in present}
    tools_absent = {o.tool_id for o in absent}

    conflicts: list[Conflict] = []
    finding_id = content_id(
        "fnd",
        study_uid,
        concept.urn,
        anatomy.urn if anatomy else None,
        laterality.value,
        _anchor(group),
    )

    # -- presence ---------------------------------------------------------
    if present and absent:
        status = FindingStatus.CONFLICTING
        presence = Presence.INDETERMINATE
    elif indeterminate and not present and not absent:
        status = FindingStatus.UNCERTAIN
        presence = Presence.INDETERMINATE
    elif present:
        presence = Presence.PRESENT
        status = FindingStatus.SUPPORTED if len(tools_present) >= 2 else FindingStatus.SINGLE_SOURCE
    elif absent:
        presence = Presence.ABSENT
        status = FindingStatus.SUPPORTED if len(tools_absent) >= 2 else FindingStatus.SINGLE_SOURCE
    else:
        presence = Presence.INDETERMINATE
        status = FindingStatus.UNCERTAIN

    if present and absent:
        conflicts.append(
            Conflict(
                id=content_id("cfl", finding_id, "presence"),
                finding_id=finding_id,
                kind=ConflictKind.PRESENCE,
                observation_ids=tuple(o.id for o in present + absent),
                description=(
                    f"{_tool_list(present)} reported present; {_tool_list(absent)} reported absent"
                ),
                magnitude=1.0,
            )
        )

    # -- confidence -------------------------------------------------------
    consensus, method = _consensus_confidence(present or absent or group)

    # -- measurements -----------------------------------------------------
    measurements = _merge_measurements(group)
    conflicts.extend(_measurement_conflicts(finding_id, group, measurements))

    # -- severity ---------------------------------------------------------
    severities = {o.severity for o in group if o.severity is not None}
    severity = None
    if len(severities) == 1:
        severity = next(iter(severities))
    elif len(severities) > 1:
        severity = max(severities, key=_severity_rank)
        conflicts.append(
            Conflict(
                id=content_id("cfl", finding_id, "severity"),
                finding_id=finding_id,
                kind=ConflictKind.SEVERITY,
                observation_ids=tuple(o.id for o in group if o.severity is not None),
                description="severity grading disagrees: " + ", ".join(
                    f"{o.tool_id}={o.severity.value}" for o in group if o.severity is not None
                ),
                magnitude=None,
            )
        )

    # -- location ---------------------------------------------------------
    location_conflict = _location_conflict(finding_id, group)
    if location_conflict:
        conflicts.append(location_conflict)

    primary = _primary_observation(group)

    draft = Finding(
        id=finding_id,
        study_uid=study_uid,
        concept=concept,
        anatomy=anatomy,
        laterality=laterality,
        presence=presence,
        status=status,
        observation_ids=tuple(o.id for o in group),
        primary_observation_id=primary.id if primary else None,
        consensus_confidence=consensus,
        consolidation_method=method,
        measurements=measurements,
        severity=severity,
        conflicts=tuple(c.id for c in conflicts),
        summary="",
    )

    grade, rationale = grade_finding(draft, group, runs_by_id, conflicts)
    summary = _summary(draft, group, grade)

    finding = draft.model_copy(update={"grade": grade, "grade_rationale": rationale, "summary": summary})
    return finding, conflicts


def _majority_laterality(group: list[Observation]) -> Laterality:
    votes: dict[Laterality, int] = {}
    for obs in group:
        if obs.laterality is not Laterality.NOT_APPLICABLE:
            votes[obs.laterality] = votes.get(obs.laterality, 0) + 1
    if not votes:
        return Laterality.NOT_APPLICABLE
    return max(votes.items(), key=lambda kv: kv[1])[0]


def _anchor(group: list[Observation]) -> tuple[int, int, int] | None:
    for obs in group:
        if obs.geometry and obs.geometry.point:
            point = obs.geometry.point
            return (round(point.x / 5), round(point.y / 5), round(point.z / 5))
    return None


def _tool_list(observations: list[Observation]) -> str:
    tools = sorted({o.tool_id for o in observations})
    return ", ".join(tools) if tools else "no tool"


def _severity_rank(severity: Severity) -> int:
    order = [
        Severity.NONE,
        Severity.MINIMAL,
        Severity.MILD,
        Severity.MODERATE,
        Severity.SEVERE,
        Severity.UNKNOWN,
    ]
    return order.index(severity)


def _consensus_confidence(observations: list[Observation]) -> tuple[Confidence, str]:
    """Combine confidence honestly.

    All-probability evidence uses a noisy-OR, which assumes conditional
    independence - an assumption that is stated in the method name because it is
    often false for models trained on overlapping data.

    Anything else yields a heuristic consensus: the mean of the available values,
    with the spread reported and *no* probability semantics.
    """
    if not observations:
        return Confidence.absent(), "none"

    kinds = {o.confidence.kind for o in observations}
    values = [o.confidence.value for o in observations if o.confidence.value is not None]

    if kinds == {ConfidenceKind.PROBABILITY} and values:
        complement = 1.0
        for value in values:
            complement *= 1.0 - min(max(value, 0.0), 1.0)
        return (
            Confidence.probability(round(1.0 - complement, 4), calibration="noisy_or_independence_assumed"),
            f"noisy_or over {len(values)} calibrated probabilities (independence assumed)",
        )

    if not values:
        return Confidence.heuristic(None, "no quantitative confidence reported"), "none"

    mean = sum(values) / len(values)
    spread = max(values) - min(values)
    return (
        Confidence.heuristic(
            round(mean, 4),
            f"mean of {len(values)} non-probabilistic scores; spread {spread:.2f}; not a probability",
        ),
        f"mean_of_scores (kinds={sorted(k.value for k in kinds)})",
    )


def _merge_measurements(group: list[Observation]) -> tuple[Measurement, ...]:
    by_concept: dict[str, list[Measurement]] = {}
    for obs in group:
        for measurement in obs.measurements:
            by_concept.setdefault(measurement.concept.urn, []).append(measurement)

    merged: list[Measurement] = []
    for _urn, items in by_concept.items():
        if len(items) == 1:
            merged.append(items[0])
            continue
        units = {m.quantity.unit for m in items}
        if len(units) != 1:
            # Different units: keep them all, do not pretend to aggregate.
            merged.extend(items)
            continue
        values = [m.quantity.value for m in items]
        mean = sum(values) / len(values)
        if all(abs(v - mean) <= MEASUREMENT_TOLERANCE * max(abs(mean), 1e-9) for v in values):
            # Report the spread between tools as the uncertainty, widened if a
            # single tool already claimed a larger one. Hiding the spread would
            # make agreement look tighter than it is.
            spread = (max(values) - min(values)) / 2.0
            existing = max((m.quantity.uncertainty or 0.0) for m in items)
            merged.append(
                Measurement(
                    concept=items[0].concept,
                    quantity=items[0].quantity.model_copy(
                        update={
                            "value": round(mean, 3),
                            "uncertainty": round(max(spread, existing), 3),
                            "uncertainty_kind": UncertaintyKind.RANGE,
                            "method": f"mean_of_{len(items)}_tools",
                        }
                    ),
                    region=items[0].region,
                )
            )
        else:
            merged.extend(items)

    def sort_key(measurement: Measurement) -> tuple[int, float]:
        urn = measurement.concept.urn
        rank = MEASUREMENT_PRIORITY.index(urn) if urn in MEASUREMENT_PRIORITY else len(MEASUREMENT_PRIORITY)
        return (rank, -measurement.quantity.value)

    return tuple(sorted(merged, key=sort_key))


def _measurement_conflicts(
    finding_id: str,
    group: list[Observation],
    merged: tuple[Measurement, ...],
) -> list[Conflict]:
    conflicts: list[Conflict] = []
    by_concept: dict[str, list[Observation]] = {}
    for obs in group:
        for measurement in obs.measurements:
            by_concept.setdefault(measurement.concept.urn, []).append(obs)

    for urn, obs_list in by_concept.items():
        tools = {o.tool_id for o in obs_list}
        if len(tools) < 2:
            continue
        values = [
            m.quantity.value
            for o in obs_list
            for m in o.measurements
            if m.concept.urn == urn
        ]
        if len(values) < 2:
            continue
        lo, hi = min(values), max(values)
        baseline = max(abs(sum(values) / len(values)), 1e-9)
        relative = (hi - lo) / baseline
        if relative > MEASUREMENT_TOLERANCE:
            conflicts.append(
                Conflict(
                    id=content_id("cfl", finding_id, "measurement", urn),
                    finding_id=finding_id,
                    kind=ConflictKind.MEASUREMENT,
                    observation_ids=tuple(o.id for o in obs_list),
                    description=(
                        f"measurement disagreement for {urn}: "
                        + ", ".join(f"{o.tool_id}={v:.2f}" for o, v in zip(obs_list, values, strict=False))
                    ),
                    magnitude=round(min(relative, 1.0), 3),
                )
            )
    return conflicts


def _location_conflict(finding_id: str, group: list[Observation]) -> Conflict | None:
    points = [(o.tool_id, o.geometry.point) for o in group if o.geometry and o.geometry.point]
    if len(points) < 2:
        return None
    worst = 0.0
    ids: list[str] = []
    for (tool_a, point_a), (tool_b, point_b) in itertools.combinations(points, 2):
        if point_a is None or point_b is None:
            continue
        distance = point_a.distance_to(point_b)
        if distance > worst:
            worst = distance
            ids = [
                o.id
                for o in group
                if o.tool_id in (tool_a, tool_b) and o.geometry and o.geometry.point
            ]
    if worst <= LOCATION_CONFLICT_MM:
        return None
    return Conflict(
        id=content_id("cfl", finding_id, "location"),
        finding_id=finding_id,
        kind=ConflictKind.LOCATION,
        observation_ids=tuple(ids),
        description=f"tools place the same finding {worst:.1f} mm apart (threshold {LOCATION_CONFLICT_MM:.0f} mm)",
        magnitude=round(min(worst / 100.0, 1.0), 3),
    )


def _primary_observation(group: list[Observation]) -> Observation | None:
    def score(obs: Observation) -> tuple:
        return (
            obs.presence is not Presence.PRESENT,
            not obs.has_pixel_evidence,
            obs.confidence.kind is not ConfidenceKind.PROBABILITY,
            -(obs.confidence.value or 0.0),
            obs.kind is not ObservationKind.SEGMENTATION,
        )

    return sorted(group, key=score)[0] if group else None


def _summary(finding: Finding, group: list[Observation], grade) -> str:
    # A quality observation ("suitable for 3-D analysis: no") is not a clinical
    # negative. Rendering it as "No technical suitability identified" reads like
    # a finding, so quality findings keep the tool's own wording.
    if group and all(o.kind is ObservationKind.QUALITY for o in group):
        text = next((o.text for o in group if o.text), finding.concept.display)
        return f"{text} [evidence grade {grade.value}]"

    concept = finding.concept.display
    concept_lower = concept[0].lower() + concept[1:] if concept else concept
    location = _location_phrase(finding)

    if finding.presence is Presence.ABSENT:
        if group and all(o.kind is ObservationKind.CLASSIFICATION for o in group):
            head = f"{concept} not reported as present by the classifiers"
        else:
            head = f"No {concept_lower} identified"
    elif finding.presence is Presence.INDETERMINATE:
        head = f"Indeterminate {concept_lower}"
    else:
        head = concept
    if location:
        head += f" in the {location}"

    parts = [head]

    # Quality observations carry technical numbers (coverage, thickness), not a
    # clinical size; quoting one as "the" measurement confuses the reader.
    key = None if any(o.kind is ObservationKind.QUALITY for o in group) else _key_measurement(finding)
    if key is not None and finding.presence is Presence.PRESENT:
        parts.append(f"- {key.quantity.value:g} {key.quantity.unit}")
        if key.quantity.uncertainty is not None:
            parts.append(f"+/- {key.quantity.uncertainty:g}")

    if finding.severity is not None:
        parts.append(f"- severity {finding.severity.value}")

    tools = sorted({o.tool_id for o in group})
    derivations = sorted({o.derivation.value for o in group})
    parts.append(
        f"[{'measured' if derivations == ['measured'] else '/'.join(derivations)}; "
        f"{len(tools)} tool{'s' if len(tools) != 1 else ''}: {', '.join(tools)}]"
    )
    if finding.status is FindingStatus.CONFLICTING:
        parts.append("- TOOLS DISAGREE")
    parts.append(f"evidence grade {grade.value}")
    return " ".join(parts)


def _location_phrase(finding: Finding) -> str:
    if finding.anatomy is None:
        return ""
    if finding.concept.urn == finding.anatomy.urn:
        # The concept *is* the anatomy (e.g. a lung segmentation): repeating it
        # would produce "Left lung structure in the left lung".
        return ""
    text = finding.anatomy.display
    for suffix in (" (body structure)", " structure"):
        text = text.replace(suffix, "")
    text = text.strip().lower()
    if finding.laterality in (Laterality.LEFT, Laterality.RIGHT) and not text.startswith(
        ("left", "right")
    ):
        text = f"{finding.laterality.value} {text}"
    return text


def _key_measurement(finding: Finding):
    for measurement in finding.measurements:
        if measurement.concept.urn == "SCT:81827009":  # Diameter
            return measurement
    return finding.measurements[0] if finding.measurements else None


def metrics_from_runs(runs: list[ToolRun]) -> PipelineMetrics:
    """Roll per-run resource usage into study-level metrics."""
    gpu_seconds = 0.0
    peak_vram = 0.0
    wall = 0.0
    for run in runs:
        if run.provenance is None:
            continue
        resource = run.provenance.resource
        gpu_seconds += resource.gpu_time_s or 0.0
        peak_vram = max(peak_vram, resource.peak_vram_mb or 0.0)
        wall += resource.wall_time_s
    return PipelineMetrics(
        inference_time_s=round(wall, 3),
        gpu_seconds=round(gpu_seconds, 3),
        peak_vram_mb=round(peak_vram, 1),
    )
