"""Small, auditable vision-model adapter for benchmark tasks.

The first live path deliberately scores the model in the ``alone`` condition:
the model receives the study pixels and task definition, then submits a typed
number or point. It does not receive reference masks or measurements. Tool-use
scoring remains a separate adapter because it needs the benchmark session's
instrument protocol.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pydicom
from PIL import Image, ImageOps

from radion.agent.providers import Endpoint


class LiveProviderError(RuntimeError):
    """A provider response cannot be used as a benchmark answer."""


def _study_files(pack_root: Path, study: str) -> list[Path]:
    root = pack_root / "studies" / study
    if not root.is_dir():
        raise LiveProviderError(f"study {study!r} is not present in pack {pack_root}")
    files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".dcm")
    if not files:
        raise LiveProviderError(f"study {study!r} has no DICOM images")
    return files


def _to_image(path: Path) -> Image.Image:
    dataset = pydicom.dcmread(path, force=True)
    pixels = dataset.pixel_array.astype(np.float32)
    if pixels.ndim > 2:
        pixels = pixels[0]
    pixels = pixels * float(getattr(dataset, "RescaleSlope", 1.0)) + float(
        getattr(dataset, "RescaleIntercept", 0.0)
    )
    low, high = np.percentile(pixels, [1.0, 99.0])
    if high <= low:
        low, high = float(pixels.min()), float(pixels.max() or 1.0)
    pixels = np.clip((pixels - low) / max(high - low, 1e-6), 0, 1)
    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixels = 1.0 - pixels
    return Image.fromarray((pixels * 255).astype(np.uint8), mode="L")


def study_image(pack_root: str | Path, study: str, *, max_images: int = 9) -> str:
    """Return a bounded PNG montage as a data URL."""
    files = _study_files(Path(pack_root), study)
    indexes = np.linspace(0, len(files) - 1, min(max_images, len(files)), dtype=int)
    tiles = [ImageOps.contain(_to_image(files[int(index)]), (512, 512)) for index in indexes]
    columns = min(3, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    montage = Image.new("L", (columns * 512, rows * 512), color=0)
    for position, tile in enumerate(tiles):
        x = (position % columns) * 512 + (512 - tile.width) // 2
        y = (position // columns) * 512 + (512 - tile.height) // 2
        montage.paste(tile, (x, y))
    stream = io.BytesIO()
    montage.save(stream, format="PNG", optimize=True)
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _url(endpoint: Endpoint) -> str:
    base = endpoint.base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"


def answer_task(
    endpoint: Endpoint,
    *,
    task: Any,
    definition: str,
    image_url: str,
    timeout: float,
    mode: str = "hints",
) -> dict:
    """Ask an OpenAI-compatible vision endpoint for one typed benchmark answer."""
    answer = task.answer
    schema: dict[str, Any]
    if answer.kind == "scalar":
        schema = {"type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]}
    elif answer.kind == "point":
        schema = {
            "type": "object",
            "properties": {"point_mm": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
            "required": ["point_mm"],
        }
    else:
        raise LiveProviderError(f"live alone scoring does not support answer kind {answer.kind!r}")
    hint = (
        task.target_hint.model_dump(mode="json")
        if mode == "hints" and task.split == "public"
        else {"kind": "none"}
    )
    prompt = (
        "Answer one radiology benchmark task from the attached image montage. "
        "Use the requested unit and return only JSON matching the schema. Do not invent a mask, "
        "measurement id, or clinical diagnosis. The image montage may contain several slices.\n\n"
        f"Question: {task.question}\nDefinition: {definition}\n"
        f"Answer kind: {answer.kind}; unit: {answer.unit}; quantity: {answer.quantity}\n"
        f"Permitted public target hint: {json.dumps(hint, separators=(',', ':'))}"
    )
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"
    response = httpx.post(
        _url(endpoint),
        headers=headers,
        json={
            "model": endpoint.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You are a precise medical image measurement assistant."},
                {"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": image_url}}]},
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "benchmark_answer", "strict": True, "schema": schema}},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    message = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
    if isinstance(message, list):
        message = "".join(str(part.get("text", "")) for part in message if isinstance(part, dict))
    if not isinstance(message, str):
        raise LiveProviderError("provider returned no message content")
    try:
        parsed = json.loads(message)
    except json.JSONDecodeError as exc:
        raise LiveProviderError("provider returned non-JSON answer") from exc
    if not isinstance(parsed, dict):
        raise LiveProviderError("provider answer must be a JSON object")
    if answer.kind == "scalar" and not isinstance(parsed.get("value"), int | float):
        raise LiveProviderError("provider answer has no numeric value")
    if answer.kind == "point" and not (
        isinstance(parsed.get("point_mm"), list)
        and len(parsed["point_mm"]) == 3
        and all(isinstance(value, int | float) for value in parsed["point_mm"])
    ):
        raise LiveProviderError("provider answer has no three-coordinate point_mm")
    return {"answer": parsed, "usage": body.get("usage") or {}}
