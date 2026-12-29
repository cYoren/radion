"""Deployment configuration.

Secrets are read from the environment (or a mounted file via ``*_FILE``), never
from the repository. Every setting that could cause data to leave the machine is
off by default and named so that turning it on is a deliberate act.
"""

from __future__ import annotations

import contextlib
import ipaddress
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from radion.platform import paths as platform_paths

PLATFORM_VERSION = "0.1.1"
# Evidence and report changes need a new content key even if the tool set is unchanged.
PIPELINE_VERSION = "radion-pipeline-0.1.2"
PREFERENCES_FILE = "preferences.yaml"


def _secret_from_env(name: str, default: str = "") -> str:
    """Support ``FOO`` or ``FOO_FILE`` (Docker/K8s secret convention)."""
    direct = os.environ.get(name)
    if direct:
        return direct
    path = os.environ.get(f"{name}_FILE")
    if path and Path(path).exists():
        return Path(path).read_text(encoding="utf-8").strip()
    return default


def host_name(value: str) -> str:
    """A host name or address in the one spelling that comparisons use."""
    return value.strip().strip("[]").rstrip(".").lower()


def git_digest() -> str | None:
    """Best-effort code identity, recorded in provenance."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            cwd=Path(__file__).resolve().parents[2],
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RADION_", env_file=".env", extra="ignore")

    # -- storage ----------------------------------------------------------
    database_url: str = "postgresql+psycopg://radion:radion@localhost:55432/radion"
    # Defaults come from radion.platform.paths, which returns the frozen Linux
    # paths everywhere deploy/ and the Dockerfile look, and each OS's own root
    # on Windows and macOS. An environment variable still wins on all three.
    artifacts_dir: Path = platform_paths.default_artifacts_dir()
    ingest_dir: Path = platform_paths.default_ingest_dir()
    work_dir: Path = platform_paths.default_work_dir()
    # Set by `radion desktop` only: the one folder a workstation install writes
    # to. The worklist shows it and `radion doctor` checks it. Empty on a server.
    desktop_root: Path | None = None
    # Tool plugins: one unpacked wheel per folder. On a workstation it lives in
    # the data root the user owns; a server gets the platform data dir. Resolved
    # in the validator below, because the default depends on ``desktop_root``.
    plugins_dir: Path | None = None

    # -- upstream DICOM archive -------------------------------------------
    dicomweb_url: str = "http://localhost:8810/dicom-web"
    dicomweb_token: str = ""
    dicomweb_username: str = ""
    dicomweb_password: str = ""
    orthanc_url: str = "http://localhost:8810"

    # -- watched inbox folder (batch import) ------------------------------
    # Where a radiologist drops many exams at once. Defaulted below: the
    # desktop root when there is one, otherwise next to the ingest directory,
    # so the same folder the server already mounts is the one being watched.
    inbox_dir: Path | None = None
    # Unset means "workstation only": a desktop install watches its inbox, a
    # server does not unless it is asked to. RADION_INBOX_WATCH_ENABLED overrides.
    inbox_watch_enabled: bool | None = None
    inbox_scan_interval_s: float = 15.0
    # An entry is imported once nothing in it has changed for this long, so a
    # copy in progress is not imported half-written. 0 imports on the next scan.
    inbox_settle_s: float = 10.0

    # -- routing ----------------------------------------------------------
    max_tools: int = 6
    max_per_concept: int = 2
    max_gpu_seconds: float = 900.0
    allow_maturity: str = "experimental,research,clinically_validated"
    require_commercial_use: bool = False
    enabled_tools: str = ""  # comma separated; empty = all

    # -- hardware ---------------------------------------------------------
    device: str = "auto"  # auto | cpu | cuda
    max_vram_gb: float | None = None

    # -- cost model (for the metrics, not billing) ------------------------
    gpu_hour_usd: float = 0.35
    cpu_hour_usd: float = 0.04

    # -- narrative LLM ----------------------------------------------------
    llm_enabled: bool = False
    llm_provider: str = "none"
    llm_model: str = ""
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_allow_external_transmission: bool = False
    llm_timeout_s: float = 45.0
    # Providers the reader can pick from (docs/HARNESS-PLAN.md 3.1). One file in
    # the data root, next to ``plugins/``; resolved in the validator below so a
    # desktop install and a server both put it where they keep everything else.
    # The file never holds a key: each provider names the environment variable
    # that does. RADION_PROVIDERS_FILE overrides the path.
    providers_file: Path | None = None

    # -- server -----------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8811
    # Names and addresses, separated by commas, that browsers use to reach this
    # server from other machines. Loopback names, ``host`` and the name in
    # ``public_base_url`` are always accepted; anything else is refused, so that
    # a web page cannot read the console through DNS rebinding.
    allowed_hosts: str = ""
    # -- MCP --------------------------------------------------------------
    mcp_allow_writes: bool = False
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8812
    # Toolsets that are on at startup (``core`` is always on).
    mcp_toolsets: str = "core"
    # How a rendered view reaches the model: ``inline`` image content, a
    # ``resource`` link, or a ``path`` the client reads. One size cap for all.
    mcp_image_mode: str = "inline"
    mcp_image_max_bytes: int = 262_144
    # ADR 0014: serving a study that is not public over MCP needs this opt-in.
    mcp_allow_restricted: bool = False

    # -- benchmark --------------------------------------------------------
    # Packs and answers live under the work directory by default, not the current
    # working directory: a packaged deployment runs as an unprivileged user in
    # /app, which is root-owned, so a relative default would make Settings()
    # itself fail at import and take the server down before it served anything.
    bench_packs_dir: Path = platform_paths.default_packs_dir()
    # Never reachable from the harness, the artifact store or an MCP resource.
    bench_private_dir: Path = platform_paths.default_private_dir()
    bench_default_budget_calls: int = 40
    bench_default_budget_images: int = 16
    bench_default_budget_seconds: float = 600.0
    # -- reading room & built-in runner -----------------------------------
    runner_max_calls: int = 24
    runner_max_images: int = 10
    runner_max_tokens: int = 60_000
    runner_max_seconds: float = 180.0
    upload_max_bytes: int = 536_870_912
    # Bundled public demo cases for a fresh install (public NIH ChestX-ray14
    # radiographs with truth metadata). Empty falls back to the repo copy.
    demo_data_dir: Path | None = None
    viewer_url: str = "http://localhost:3000"
    # Required. /api/* answers 503 until this is set, and the MCP HTTP transport
    # refuses to start without it. Never serve this application over a network
    # with an empty key.
    api_key: str = ""
    # Optional HTTP Basic password for the evidence console (the HTML pages).
    # Leave empty for a loopback-only workstation; set it whenever the console
    # can be reached from another machine.
    console_password: str = ""
    public_base_url: str = "http://localhost:8811"
    audit_log_enabled: bool = True
    export_dicom: bool = True
    # A study whose files could not all be read (corrupt or conflicting
    # duplicate instances, series past the per-study cap) is refused for
    # analysis. Set true to analyse what was read anyway; the dropped files and
    # series are still listed in the report and the job ends "partial".
    ingest_allow_partial: bool = False
    # A job's lease is renewed while it runs, so a slow analysis is not
    # reclaimed. Past this many seconds the renewals stop: a job that hangs
    # its worker is then reclaimed (and failed on its last attempt) instead
    # of holding its study for ever.
    job_max_runtime_s: float = 6 * 3600.0
    # Name written as the verifying organization of a signed (FINAL) SR.
    report_organization: str = "Radion reading room"

    @model_validator(mode="after")
    def _default_inbox_dir(self) -> Settings:
        # A path is resolved once, from the settings already in force, rather
        # than at every read: `radion doctor` and the watcher must agree on the
        # folder, and an explicit RADION_INBOX_DIR must win on every platform.
        if self.inbox_dir is None:
            base = self.desktop_root if self.desktop_root is not None else self.ingest_dir.parent
            self.inbox_dir = Path(base) / "inbox"
        return self

    @property
    def inbox_watching(self) -> bool:
        """Whether this install imports its inbox without being asked.

        A workstation install has one user, one folder and no click to spare, so
        it watches by default. A server may be pointing that folder at an
        archive mount, where an automatic import is not what the operator meant.
        """
        if self.inbox_watch_enabled is not None:
            return self.inbox_watch_enabled
        return self.desktop_root is not None

    @field_validator("bench_packs_dir", "bench_private_dir", mode="after")
    @classmethod
    def _ensure_bench_dir(cls, value: Path) -> Path:
        # Best effort: a deployment where these live on a read-only mount, or a
        # test process that has no business creating them yet, must not fail at
        # import. The benchmark build creates a pack's directory when it writes
        # one, and a missing packs directory simply means "no packs installed".
        with contextlib.suppress(OSError):
            value.mkdir(parents=True, exist_ok=True)
        return value

    @model_validator(mode="after")
    def _resolve_plugins_dir(self) -> Settings:
        # A wheel dropped here is discovered on the next start (ADR 0009). The
        # directory itself is created lazily by `radion plugin add`, so a
        # read-only data root or a test with no plugin still starts cleanly.
        if self.plugins_dir is None:
            self.plugins_dir = (self.desktop_root or platform_paths.data_root()) / "plugins"
        return self

    @model_validator(mode="after")
    def _resolve_providers_file(self) -> Settings:
        # Same resolution as ``plugins_dir``: one folder the user owns on a
        # workstation install, the platform data root on a server. Missing is
        # normal (the picker then shows the endpoint this Settings describes).
        if self.providers_file is None:
            self.providers_file = (self.desktop_root or platform_paths.data_root()) / "providers.yaml"
        return self

    @model_validator(mode="after")
    def _apply_saved_preferences(self) -> Settings:
        # A preference saved from the local UI applies unless an environment
        # variable explicitly wins (deployments/config stay authoritative).
        if "RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION" in os.environ:
            return self
        saved = _read_preferences(Path(self.providers_file).parent / PREFERENCES_FILE)
        if isinstance(saved.get("llm_allow_external_transmission"), bool):
            object.__setattr__(
                self,
                "llm_allow_external_transmission",
                saved["llm_allow_external_transmission"],
            )
        return self

    @field_validator("artifacts_dir", "work_dir", "ingest_dir", mode="after")
    @classmethod
    def _ensure_dir(cls, value: Path) -> Path:
        # Creating these early is a convenience for a workstation, not a
        # requirement: a read-only artifacts mount and a test process that only
        # needs the defaults are both legitimate. The component that writes does
        # its own check and can then say which path failed, with context.
        with contextlib.suppress(OSError):
            value.mkdir(parents=True, exist_ok=True)
        return value

    @field_validator("allowed_hosts", mode="after")
    @classmethod
    def _names_only(cls, value: str) -> str:
        # A wildcard or a pasted URL would otherwise match nothing in silence.
        for entry in filter(None, map(host_name, value.split(","))):
            if re.fullmatch(r"[a-z0-9._-]+", entry):
                continue
            try:
                ipaddress.IPv6Address(entry)
            except ValueError:
                raise ValueError(
                    "RADION_ALLOWED_HOSTS takes names or addresses such as reading-room.example "
                    f"or 192.168.1.20, without scheme, port or wildcard; got {entry!r}"
                ) from None
        return value

    @property
    def allowed_host_names(self) -> frozenset[str]:
        return frozenset(filter(None, map(host_name, self.allowed_hosts.split(","))))

    @property
    def llm_credentials(self) -> str:
        return _secret_from_env("RADION_LLM_API_KEY") or self.llm_api_key

    @property
    def api_credentials(self) -> str:
        """The API key, from ``RADION_API_KEY`` or ``RADION_API_KEY_FILE``."""
        return _secret_from_env("RADION_API_KEY", self.api_key)

    @property
    def console_credentials(self) -> str:
        """The console password, from ``RADION_CONSOLE_PASSWORD`` or its ``_FILE``."""
        return _secret_from_env("RADION_CONSOLE_PASSWORD", self.console_password)

    def routing_policy(self, clinical_task: str | None = None):
        from radion.tools.manifest import Maturity
        from radion.tools.router import RoutingPolicy

        enabled = tuple(t.strip() for t in self.enabled_tools.split(",") if t.strip()) or None
        maturity = tuple(Maturity(m.strip()) for m in self.allow_maturity.split(",") if m.strip())
        return RoutingPolicy(
            enabled_tools=enabled,
            max_tools=self.max_tools,
            max_per_concept=self.max_per_concept,
            max_gpu_seconds=self.max_gpu_seconds,
            allow_maturity=maturity,
            require_commercial_use=self.require_commercial_use,
            max_vram_gb=self.max_vram_gb,
            clinical_task=clinical_task,
        )


def preferences_file(settings: Settings) -> Path:
    """Local UI preferences next to providers.yaml (never contains secrets)."""
    return Path(settings.providers_file).parent / PREFERENCES_FILE


def _read_preferences(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return raw if isinstance(raw, dict) else {}


def load_preferences(settings: Settings) -> dict:
    return _read_preferences(preferences_file(settings))


def save_preferences(settings: Settings, updates: dict) -> dict:
    """Merge explicit UI preferences into the local data-root file (mode 0600)."""
    path = preferences_file(settings)
    data = _read_preferences(path)
    data.update(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(yaml.safe_dump(data, sort_keys=True))
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
