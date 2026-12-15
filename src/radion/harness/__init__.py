"""Deterministic tools for radiology agents: eyes, a ruler, an evidence ledger.

See ``docs/AGENT-HARNESS-BRIEF.md``. The harness renders views, navigates to
findings, measures in patient space, and refuses a claim that cannot point at
something.
"""

from __future__ import annotations

from .evidence import (
    GroundingError,
    Proposal,
    latest_evidence,
    mask_measurement,
    observation_mask,
    propose,
)
from .measure import (
    AngleMeasurement,
    AreaMeasurement,
    DistanceMeasurement,
    MaskMeasurement,
    RatioMeasurement,
    RoiStats,
    angle,
    area,
    distance,
    measure_mask,
    ratio,
    roi_stats,
)
from .navigate import Landmark, landmarks
from .render import ViewDescriptor, ViewRequest, render
from .report import DraftReport, ReportLine, ReportSection, draft_report
from .segment import SegmentationResult, SegmentRequest, segment_region
from .target import HarnessError, HarnessTarget, load_target

__all__ = [
    "AngleMeasurement",
    "AreaMeasurement",
    "DistanceMeasurement",
    "DraftReport",
    "GroundingError",
    "HarnessError",
    "HarnessTarget",
    "Landmark",
    "MaskMeasurement",
    "Proposal",
    "RatioMeasurement",
    "ReportLine",
    "ReportSection",
    "RoiStats",
    "ViewDescriptor",
    "SegmentationResult",
    "SegmentRequest",
    "ViewRequest",
    "angle",
    "area",
    "distance",
    "draft_report",
    "landmarks",
    "latest_evidence",
    "load_target",
    "mask_measurement",
    "observation_mask",
    "measure_mask",
    "propose",
    "ratio",
    "render",
    "roi_stats",
    "segment_region",
]
