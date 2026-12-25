"""Provider-independent narrative generation.

The platform must run with no LLM at all, and must never quietly send medical
data to a third party. So:

* the default provider is ``none`` - the rules-based report is complete on its
  own;
* local providers (Ollama, llama.cpp server) are allowed by default because
  nothing leaves the machine;
* remote providers require **two** independent opt-ins: a configured provider
  *and* ``allow_external_transmission=True``. Absence of the latter is a hard
  failure, not a warning.

Even when a provider is used, it only writes prose. Findings, measurements and
grades are never delegated to it, and its text is rejected if it introduces
numbers that are absent from the evidence payload.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You assist a radiologist by summarising structured AI evidence. "
    "Rules: use ONLY the provided findings and measurements; do not add, infer or "
    "repeat any finding that is not listed; do not state or imply a diagnosis; "
    "mention explicitly when tools disagreed or when evidence grade is C or D; "
    "do not include numbers that are not in the input; write at most 3 sentences; "
    "output plain text only."
)


@dataclass(frozen=True)
class NarrativeConfig:
    enabled: bool = False
    provider: str = "none"  # none | ollama | openai_compatible
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    allow_external_transmission: bool = False
    timeout_s: float = 45.0
    temperature: float = 0.1
    max_tokens: int = 350

    @property
    def is_local(self) -> bool:
        """A local provider kind *and* an endpoint on this machine.

        An Ollama server on another host receives the evidence just as a cloud
        API does, so the provider name alone does not make a call local.
        """
        if self.provider not in ("ollama", "llamacpp", "local"):
            return False
        if not self.base_url:
            return True
        from urllib.parse import urlparse

        host = (urlparse(self.base_url).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


@dataclass
class NarrativeResult:
    text: str
    provider: str
    model: str
    accepted: bool
    rejection_reason: str = ""
    transmitted_offsite: bool = False
    latency_s: float = 0.0
    raw: dict = field(default_factory=dict)


class NarrativeProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class OllamaProvider:
    """Local Ollama server (default http://localhost:11434). Nothing leaves the host."""

    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout_s: float, temperature: float, max_tokens: int) -> None:
        self.base_url = base_url.rstrip("/") or "http://localhost:11434"
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload.get("message", {}).get("content", "")).strip()


class OpenAICompatibleProvider:
    """Any OpenAI-compatible endpoint. Requires explicit external-transmission opt-in."""

    name = "openai_compatible"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float, temperature: float, max_tokens: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload["choices"][0]["message"]["content"]).strip()


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def validate_narrative(text: str, payload: dict) -> tuple[bool, str]:
    """Reject narratives that introduce numbers absent from the evidence."""
    allowed = numbers_in(_serialise_numbers(payload))
    introduced = numbers_in(text) - allowed
    if introduced:
        return False, f"narrative introduced values not present in the evidence: {sorted(introduced)}"
    if len(text) > 1200:
        return False, "narrative is too long"
    return True, ""


def _serialise_numbers(payload: dict) -> str:
    parts: list[str] = []
    for finding in payload.get("findings", []):
        for measurement in finding.get("measurements", []):
            parts.append(str(measurement.get("value")))
    return " ".join(parts)


def _provider(config: NarrativeConfig) -> NarrativeProvider:
    if config.provider == "ollama":
        return OllamaProvider(config.base_url, config.model, config.timeout_s, config.temperature, config.max_tokens)
    if config.provider == "openai_compatible":
        if not config.allow_external_transmission:
            raise PermissionError(
                "refusing to send evidence to a remote provider: set "
                "RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION=true to acknowledge that "
                "de-identified evidence will leave this machine"
            )
        if not config.api_key:
            raise PermissionError("remote provider configured without an API key")
        return OpenAICompatibleProvider(
            config.base_url, config.api_key, config.model, config.timeout_s, config.temperature, config.max_tokens
        )
    raise ValueError(f"unknown narrative provider {config.provider!r}")


def generate_narrative(payload: dict, config: NarrativeConfig) -> NarrativeResult | None:
    """Generate and validate an impression. Never raises: reporting must not fail."""
    if not config.enabled or config.provider == "none":
        return None

    try:
        provider = _provider(config)
    except (PermissionError, ValueError) as exc:
        logger.warning("narrative provider rejected: %s", exc)
        return NarrativeResult(
            text="",
            provider=config.provider,
            model=config.model,
            accepted=False,
            rejection_reason=str(exc),
        )

    user = (
        "Structured evidence (JSON):\n"
        + json.dumps(payload, indent=2)
        + "\n\nWrite the impression."
    )
    started = time.monotonic()
    try:
        text = provider.complete(SYSTEM_PROMPT, user)
    except Exception as exc:  # noqa: BLE001 - provider failures must degrade, not crash
        logger.warning("narrative provider failed: %s", exc)
        return NarrativeResult(
            text="",
            provider=config.provider,
            model=config.model,
            accepted=False,
            rejection_reason=f"provider error: {type(exc).__name__}: {exc}",
            transmitted_offsite=not config.is_local,
        )

    ok, reason = validate_narrative(text, payload)
    return NarrativeResult(
        text=text,
        provider=config.provider,
        model=config.model,
        accepted=ok,
        rejection_reason=reason,
        transmitted_offsite=not config.is_local,
        latency_s=round(time.monotonic() - started, 3),
    )
