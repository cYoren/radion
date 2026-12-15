"""Hardware detection.

The router must be able to say "this tool needs 8 GB VRAM and this host has 4",
so capability checks are based on what the machine actually reports, not on an
assumption baked into configuration.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from radion.platform import process as platform_process
from radion.tools.router import HardwareProfile

logger = logging.getLogger(__name__)


def _nvidia_smi() -> tuple[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        first = out.stdout.strip().splitlines()[0]
        name, _, memory = first.partition(",")
        return name.strip(), float(memory.strip()) / 1024.0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi probe failed: %s", exc)
        return None


def _ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return float(line.split()[1]) / (1024**2)
    except OSError:
        pass
    return 0.0


@lru_cache(maxsize=1)
def detect_hardware(prefer: str = "auto") -> HardwareProfile:
    ram = _ram_gb()
    cores = _cpu_cores()

    if prefer == "cpu":
        return HardwareProfile(device="cpu", ram_gb=ram, cpu_cores=cores)

    gpu = _nvidia_smi()
    if gpu is not None:
        name, vram = gpu
        return HardwareProfile(device="cuda", gpu_name=name, vram_gb=vram, ram_gb=ram, cpu_cores=cores)

    # torch may know about a GPU that nvidia-smi does not (e.g. in a container).
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return HardwareProfile(
                device="cuda",
                gpu_name=props.name,
                vram_gb=props.total_memory / (1024**3),
                ram_gb=ram,
                cpu_cores=cores,
            )
    except Exception:  # noqa: BLE001 - torch is optional
        pass

    return HardwareProfile(device="cpu", ram_gb=ram, cpu_cores=cores)


def _cpu_cores() -> int:
    return platform_process.effective_cpu_count()


def reset_hardware_cache() -> None:
    detect_hardware.cache_clear()
