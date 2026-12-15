"""Provenance construction.

Every run records enough to answer: which code, which weights, which input
pixels, which parameters, which device, how long, how much memory. If a field
cannot be determined it is left empty - an absent digest is honest, a fabricated
one is not.
"""

from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass
from typing import Any

from radion.config import PLATFORM_VERSION, git_digest
from radion.domain.evidence import (
    InputRef,
    PreprocessingStep,
    Provenance,
    ResourceUsage,
)
from radion.domain.geometry import VolumeGeometry
from radion.domain.study import SeriesMeta
from radion.platform import process
from radion.tools.base import BaseAdapter, ToolContext
from radion.tools.manifest import ToolManifest


@dataclass
class ResourceTracker:
    """Wall/CPU/RSS measurement around one tool invocation.

    Peak RSS is a high-water mark for the whole process, so the reported peak is
    "process peak during this run", not "this tool's own peak". That is stated
    rather than glossed over: a worker that runs tools sequentially gets a
    monotonic, still-useful number, and the field name says what it is.

    The measurement itself lives in :mod:`radion.platform.process`, which knows
    how to ask each OS. Where an OS cannot answer, the value is ``None``.
    """

    device: str = "cpu"
    _started_wall: float = 0.0
    _started_cpu: float = 0.0

    def start(self) -> None:
        self._started_wall = time.monotonic()
        self._started_cpu = process.cpu_and_peak_rss().cpu_time_s

    def stop(self) -> ResourceUsage:
        wall = time.monotonic() - self._started_wall
        usage = process.cpu_and_peak_rss()
        cpu = usage.cpu_time_s - self._started_cpu
        peak_rss_mb = usage.peak_rss_mb  # None when this OS cannot say
        gpu_time = wall if self.device == "cuda" else None
        peak_vram = _torch_peak_vram_mb() if self.device == "cuda" else None
        return ResourceUsage(
            wall_time_s=round(wall, 3),
            cpu_time_s=round(max(cpu, 0.0), 3),
            gpu_time_s=round(gpu_time, 3) if gpu_time is not None else None,
            peak_rss_mb=round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
            peak_vram_mb=peak_vram,
            device=self.device,
        )


def _torch_peak_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    except Exception:  # noqa: BLE001 - torch is optional
        return None
    return None


def build_provenance(
    *,
    manifest: ToolManifest,
    adapter: BaseAdapter,
    ctx: ToolContext,
    series: SeriesMeta,
    geometry: VolumeGeometry,
    resource: ResourceUsage,
    started_at,
    finished_at,
    extras: dict[str, Any] | None = None,
) -> Provenance:
    extras = extras or {}
    input_ref = InputRef(
        study_uid=ctx.study.study_uid,
        series_uid=series.series_uid,
        num_instances=len(ctx.instances),
        volume_shape=(int(ctx.volume.shape[0]), int(ctx.volume.shape[1]), int(ctx.volume.shape[2])),
        spacing_mm=(
            geometry.slice_spacing_mm,
            geometry.row_spacing_mm,
            geometry.col_spacing_mm,
        ),
        pixel_digest=extras.get("pixel_digest"),
    )

    preprocessing = tuple(
        PreprocessingStep(**step) if isinstance(step, dict) else step
        for step in extras.get("preprocessing", ())
    )

    return Provenance(
        tool_id=manifest.id,
        tool_version=manifest.version,
        adapter=manifest.adapter,
        adapter_version=getattr(adapter, "adapter_version", "1.0"),
        platform_version=PLATFORM_VERSION,
        code_digest=git_digest(),
        weights_digest=extras.get("weights_digest") or manifest.weights_digest,
        weights_source=manifest.weights_source,
        weights_license=manifest.weights_license,
        code_license=manifest.code_license,
        citation=manifest.citation,
        parameters={**manifest.parameters, **ctx.params, **extras.get("parameters", {})},
        preprocessing=preprocessing,
        input=input_ref,
        device=resource.device,
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": resource.device,
        },
        started_at=started_at,
        finished_at=finished_at,
        resource=resource,
        deterministic=extras.get("deterministic", True),
        seed=extras.get("seed"),
    )
