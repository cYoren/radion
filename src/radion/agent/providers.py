"""Which model the built-in runner talks to, and through which provider.

One hand-editable file in the data root, in the same folder as ``plugins/``
(``docs/HARNESS-PLAN.md`` package 3.1)::

    # <data root>/providers.yaml            RADION_PROVIDERS_FILE overrides
    - id: ollama
      label: Ollama (this machine)
      kind: local
      base_url: http://localhost:11434
      models: [qwen3-vl:8b, qwen3-vl:32b]
    - id: deepseek
      label: DeepSeek (remote)
      kind: remote
      base_url: https://api.deepseek.com
      models: [deepseek-v4.1-flash]
      api_key_env: RADION_DEEPSEEK_API_KEY

Three rules, none of them negotiable here:

* **No key is ever read from this file.** A provider names the *environment
  variable* that holds its key (``FOO`` or ``FOO_FILE``, the Docker secret
  convention). An entry that carries anything key-shaped is refused with a
  reason, so the mistake is visible instead of silently unused.
* **``kind: local`` must be a loopback URL.** A provider that claims to be
  local while pointing at a public host is refused: that declaration is what a
  reader relies on to know nothing leaves the machine.
* **Nothing is sent to a browser but ids, labels, kinds and model ids.** The
  picker calls :meth:`ProviderCatalog.public`, which cannot carry a key.

With no file, the picker shows the endpoint ``Settings`` already configures
(``RADION_LLM_BASE_URL`` / ``RADION_LLM_MODEL``) as a single provider, so an
install that predates this file keeps working and the picker is never empty.

ADR 0012/0014 stand unchanged: a remote provider is still only usable with
``RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION=true``, and the restricted-study gate
in :mod:`radion.agent.runner` still refuses.
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from radion.config import Settings, _secret_from_env, get_settings
from radion.platform import paths as platform_paths

PROVIDERS_FILE = "providers.yaml"

# Loopback and container-internal names: a request to one of these never leaves
# the machine the console runs on.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"})

KINDS = ("local", "remote")
_FIELDS = ("id", "label", "kind", "base_url", "models", "api_key_env")


class ProviderError(RuntimeError):
    """A provider can not be used, with a reason the reader can act on."""


def is_local_url(url: str) -> bool:
    """True only for an ``http(s)`` URL on a loopback/container host."""
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in _LOCAL_HOSTS


@dataclass(frozen=True)
class Provider:
    """One endpoint a reader can pick, and the models it offers."""

    id: str
    label: str
    kind: str
    base_url: str
    models: tuple[str, ...]
    api_key_env: str = ""

    @property
    def is_local(self) -> bool:
        return is_local_url(self.base_url)

    def public(self) -> dict[str, Any]:
        """What the browser is allowed to see. Deliberately not ``asdict``."""
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "models": list(self.models),
            "local": self.is_local,
            # A remote provider is unusable until the operator sets the opt-in;
            # the picker says so instead of letting the run fail later.
            "opt_in_required": not self.is_local,
        }


@dataclass(frozen=True)
class ProviderCatalog:
    path: Path
    providers: tuple[Provider, ...]
    errors: tuple[str, ...] = ()
    default_id: str = ""
    default_model: str = ""

    def get(self, provider_id: str) -> Provider | None:
        wanted = (provider_id or "").strip().lower()
        return next((p for p in self.providers if p.id.lower() == wanted), None)

    def public(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "providers": [p.public() for p in self.providers],
            "default_provider": self.default_id,
            "default_model": self.default_model,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class Endpoint:
    """A resolved chat endpoint: what ``_run_llm_loop`` posts to."""

    model: str
    base_url: str
    api_key: str
    provider_id: str | None = None
    label: str = ""

    @property
    def is_local(self) -> bool:
        return is_local_url(self.base_url)


def providers_file(settings: Settings | None = None) -> Path:
    """``<data root>/providers.yaml``, or whatever ``RADION_PROVIDERS_FILE`` says."""
    settings = settings or get_settings()
    if settings.providers_file is not None:
        return Path(settings.providers_file)
    # Settings fills this in at construction; the fallback keeps the function
    # honest for a Settings built by hand in a test.
    return Path(settings.desktop_root or platform_paths.data_root()) / PROVIDERS_FILE


def _configured_provider(settings: Settings) -> Provider:
    """The endpoint ``Settings`` already describes, shown as a provider."""
    base_url = (settings.llm_base_url or "").strip()
    model = (settings.llm_model or "").strip()
    return Provider(
        id="default",
        label="Configured endpoint",
        kind="local" if is_local_url(base_url) else "remote",
        base_url=base_url,
        models=(model,) if model else (),
        # Settings reads RADION_LLM_API_KEY itself (or RADION_LLM_API_KEY_FILE).
        api_key_env="",
    )


def _parse_provider(
    index: int, raw: Any, errors: list[str], path: Path
) -> Provider | None:
    where = f"{path} entry {index + 1}"
    if not isinstance(raw, dict):
        errors.append(f"{where}: expected a mapping, got {type(raw).__name__}")
        return None
    unknown = sorted(set(raw) - set(_FIELDS))
    if unknown:
        hint = (
            " (keys never live in providers.yaml: name the environment variable "
            "in api_key_env instead)"
            if any("key" in str(k).lower() or "token" in str(k).lower() for k in unknown)
            else ""
        )
        errors.append(f"{where}: unknown field(s) {', '.join(map(str, unknown))}{hint}")
        return None

    pid = str(raw.get("id") or "").strip()
    if not pid:
        errors.append(f"{where}: id is required")
        return None
    base_url = str(raw.get("base_url") or "").strip()
    if not base_url:
        errors.append(f"{where} ({pid}): base_url is required")
        return None
    kind = str(raw.get("kind") or "").strip().lower()
    if kind not in KINDS:
        errors.append(f"{where} ({pid}): kind must be one of {', '.join(KINDS)}")
        return None
    if kind == "local" and not is_local_url(base_url):
        errors.append(
            f"{where} ({pid}): kind is 'local' but base_url {base_url!r} is not a "
            "loopback address; use kind: remote for an endpoint off this machine"
        )
        return None
    models_raw = raw.get("models")
    if not isinstance(models_raw, list) or not models_raw:
        errors.append(f"{where} ({pid}): models must be a non-empty list of model ids")
        return None
    models = tuple(str(m).strip() for m in models_raw if str(m).strip())
    if not models:
        errors.append(f"{where} ({pid}): models must contain at least one model id")
        return None
    return Provider(
        id=pid,
        label=str(raw.get("label") or pid).strip() or pid,
        kind=kind,
        base_url=base_url,
        models=models,
        api_key_env=str(raw.get("api_key_env") or "").strip(),
    )


def load_catalog(settings: Settings | None = None) -> ProviderCatalog:
    """Read the providers file. A bad entry is reported, never fatal.

    One malformed provider must not take the reading room down, so parse errors
    come back as ``errors`` and the good entries still work. With nothing usable
    the configured endpoint is offered, so the picker always has a choice.
    """
    settings = settings or get_settings()
    path = providers_file(settings)
    errors: list[str] = []
    providers: list[Provider] = []

    if path.is_file():
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
            raw = None
        if raw is not None and not isinstance(raw, list):
            errors.append(f"{path}: expected a list of providers")
            raw = None
        for index, entry in enumerate(raw or []):
            provider = _parse_provider(index, entry, errors, path)
            if provider is None:
                continue
            if any(p.id.lower() == provider.id.lower() for p in providers):
                errors.append(f"{path}: duplicate provider id {provider.id!r} ignored")
                continue
            providers.append(provider)

    if not providers:
        providers = [_configured_provider(settings)]

    wanted_url = (settings.llm_base_url or "").rstrip("/")
    default = next(
        (p for p in providers if p.base_url.rstrip("/") == wanted_url), providers[0]
    )
    configured_model = (settings.llm_model or "").strip()
    default_model = (
        configured_model
        if configured_model and configured_model in default.models
        else (default.models[0] if default.models else configured_model)
    )
    return ProviderCatalog(
        path=path,
        providers=tuple(providers),
        errors=tuple(errors),
        default_id=default.id,
        default_model=default_model,
    )


def resolve_endpoint(
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> Endpoint:
    """Turn the picker's choice into a URL, a model id and a key.

    No provider chosen keeps the pre-3.1 behaviour exactly: the endpoint in
    ``Settings`` and ``RADION_LLM_API_KEY``. Unknown provider or model, or an
    unreadable file, is a :class:`ProviderError` naming what to fix.
    """
    settings = settings or get_settings()
    wanted = (model or "").strip()
    if provider:
        catalog = load_catalog(settings)
        chosen = catalog.get(provider)
        if chosen is None:
            known = ", ".join(p.id for p in catalog.providers) or "none"
            detail = f" ({'; '.join(catalog.errors)})" if catalog.errors else ""
            raise ProviderError(
                f"unknown provider {provider!r}; available: {known}{detail}"
            )
        if wanted and chosen.models and wanted not in chosen.models:
            raise ProviderError(
                f"provider {chosen.id!r} does not offer model {wanted!r}; "
                f"it offers: {', '.join(chosen.models)}"
            )
        return Endpoint(
            model=wanted or (chosen.models[0] if chosen.models else ""),
            base_url=chosen.base_url,
            api_key=_secret_from_env(chosen.api_key_env) if chosen.api_key_env else "",
            provider_id=chosen.id,
            label=chosen.label,
        )
    return Endpoint(
        model=wanted or (settings.llm_model or "").strip(),
        base_url=settings.llm_base_url,
        api_key=settings.llm_credentials,
        provider_id=None,
        label="configured endpoint",
    )


def run_label(settings: Settings | None = None, *, provider: str | None = None, model: str | None = None) -> str:
    """The ``agent_label`` a run records: which provider and model read it.

    ``runner:<model>`` stays the label when no provider was picked, so existing
    traces keep reading the same; a picked provider adds itself in front.
    """
    settings = settings or get_settings()
    try:
        endpoint = resolve_endpoint(settings, provider=provider, model=model)
    except ProviderError:
        # The run will fail with the same reason; the label still says what was
        # asked for instead of pretending a provider was resolved.
        return f"{provider}/{model or 'builtin'}" if provider else (model or settings.llm_model or "builtin")
    chosen = endpoint.model or "builtin"
    return f"{endpoint.provider_id}/{chosen}" if endpoint.provider_id else chosen


__all__ = [
    "KINDS",
    "PROVIDERS_FILE",
    "Endpoint",
    "Provider",
    "ProviderCatalog",
    "ProviderError",
    "is_local_url",
    "load_catalog",
    "providers_file",
    "resolve_endpoint",
    "run_label",
]
