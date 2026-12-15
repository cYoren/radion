"""Toolset membership: which tools an agent sees, and which a run may use.

Design rule from ``docs/TOOL-CATALOGUE.md``: about 45 tools in total, at most 25
visible at once. An agent picks badly from a hundred tools, so toolsets are how
the surface stays short. ``core`` is always on and cannot be switched off.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

#: Every tool, by the toolset that owns it. A tool in two sets belongs to both.
TOOLSETS: dict[str, tuple[str, ...]] = {
    "core": (
        "list_studies",
        "get_study",
        "list_series",
        "get_acquisition",
        "classify_series",
        "get_dose",
        "check_quality",
        "find_landmarks",
        "render_view",
        "map_point",
        "find_extreme",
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
        "propose_finding",
        "draft_report",
        "list_measurements",
        "get_template",
        "save_key_image",
        "export_annotations",
        "list_toolsets",
        "enable_toolset",
        "get_job",
    ),
    "anatomy": (
        "list_structures",
        "locate_anatomy",
        "label_vertebrae",
        "segment_anatomy",
        "segment_point",
        "lookup_reference",
    ),
    "vascular": (
        "trace_centerline",
        "measure_vessel",
        "measure_length_curved",
    ),
    "compare": (
        "register_studies",
        "match_lesions",
    ),
    "functional": (
        "measure_profile",
        "measure_histogram",
        "calculate",
    ),
    "benchmark": (
        "list_tasks",
        "start_task",
        "submit_answer",
        "get_scorecard",
    ),
}

#: A tool can be in several toolsets; this inverts the table.
TOOL_TO_TOOLSETS: dict[str, tuple[str, ...]] = {}
for _name, _members in TOOLSETS.items():
    for _tool in _members:
        TOOL_TO_TOOLSETS[_tool] = (*TOOL_TO_TOOLSETS.get(_tool, ()), _name)

ALWAYS_ON = "core"


class ToolsetState(BaseModel):
    """Which toolsets are enabled in this session."""

    model_config = ConfigDict(extra="forbid")

    enabled: tuple[str, ...] = (ALWAYS_ON,)

    @classmethod
    def from_setting(cls, value: str) -> ToolsetState:
        names = [part.strip() for part in value.split(",") if part.strip()]
        unknown = [name for name in names if name not in TOOLSETS]
        if unknown:
            raise ValueError(f"unknown toolset(s) {unknown}; known: {sorted(TOOLSETS)}")
        ordered = [ALWAYS_ON, *(name for name in names if name != ALWAYS_ON)]
        return cls(enabled=tuple(dict.fromkeys(ordered)))

    def has(self, tool: str) -> bool:
        """Is this tool visible? An unlisted tool is treated as core."""
        owners = TOOL_TO_TOOLSETS.get(tool)
        if owners is None:
            return True
        return any(name in self.enabled for name in owners)

    def visible(self, tools: list[str]) -> list[str]:
        return [tool for tool in tools if self.has(tool)]

    def enable(self, name: str) -> ToolsetState:
        if name not in TOOLSETS:
            raise ValueError(f"unknown toolset {name!r}; known: {sorted(TOOLSETS)}")
        if name in self.enabled:
            return self
        return ToolsetState(enabled=(*self.enabled, name))

    def disable(self, name: str) -> ToolsetState:
        if name == ALWAYS_ON:
            raise ValueError("the core toolset cannot be disabled")
        return ToolsetState(enabled=tuple(item for item in self.enabled if item != name))

    def rows(self) -> list[dict]:
        return [
            {
                "name": name,
                "tools": list(members),
                "enabled": name in self.enabled,
                "always_on": name == ALWAYS_ON,
            }
            for name, members in TOOLSETS.items()
        ]


__all__ = ["ALWAYS_ON", "TOOLSETS", "TOOL_TO_TOOLSETS", "ToolsetState"]
