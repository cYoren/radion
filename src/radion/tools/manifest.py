"""Tool manifests: the declarative half of a plugin.

A manifest is what the router reads and what the UI/API displays. It must be
complete enough to answer, without importing the model code:

* what the tool can see (modality, body region, needs a volume),
* what it can assert (concepts, task kind),
* what it costs (GPU, VRAM, RAM, seconds),
* what it is legally (code license, **weights license**, source, digest),
* how mature it is (research vs validated), which feeds the evidence grade.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from radion.domain.codes import CodedConcept
from radion.domain.enums import BodyRegion, Modality, StrEnum, TaskKind


class Maturity(StrEnum):
    """Honest labelling. A 'validated' tool has external, published validation."""

    EXPERIMENTAL = "experimental"
    RESEARCH = "research"
    CLINICALLY_VALIDATED = "clinically_validated"


class Capability(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task: TaskKind
    modalities: tuple[Modality, ...]
    body_regions: tuple[BodyRegion, ...]
    concepts: tuple[CodedConcept, ...] = Field(
        default=(),
        description="Entities this tool can assert something about",
    )
    requires_volumetric: bool = True
    requires_contrast: bool | None = None
    min_slice_count: int = Field(default=1, ge=1)
    max_slice_thickness_mm: float | None = Field(default=None, gt=0)
    produces_mask: bool = False
    produces_measurements: bool = False
    produces_geometry: bool = False


class ResourceRequirement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    needs_gpu: bool = False
    min_vram_gb: float = Field(default=0.0, ge=0)
    min_ram_gb: float = Field(default=0.0, ge=0)
    estimated_seconds: float = Field(default=5.0, gt=0, description="reference workload, CPU")
    estimated_gpu_seconds: float | None = Field(default=None, ge=0)
    weights_bytes: int | None = Field(default=None, ge=0)


class ToolManifest(BaseModel):
    """Everything the platform knows about a tool before running it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{1,63}$")
    name: str
    version: str
    description: str
    adapter: str = Field(description="import path: radion.tools.builtin.nodules:NoduleDetector")
    capabilities: tuple[Capability, ...]

    maturity: Maturity = Maturity.EXPERIMENTAL
    citation: str | None = None
    homepage: str | None = None

    code_license: str
    weights_license: str | None = None
    weights_source: str | None = None
    weights_digest: str | None = None
    commercial_use: bool | None = Field(
        default=None,
        description="Whether *both* code and weights permit commercial use",
    )

    resources: ResourceRequirement = Field(default_factory=lambda: ResourceRequirement())
    parameters: dict = Field(default_factory=dict)
    defaults_enabled: bool = True
    tags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _licenses_are_declared(self) -> ToolManifest:
        if not self.code_license:
            raise ValueError("code_license is mandatory")
        if self.weights_source and not self.weights_license:
            raise ValueError(
                f"{self.id}: a tool that downloads weights must declare the *weights* "
                "license separately from the code license"
            )
        if self.commercial_use is None:
            # Derive conservatively: unknown weights license => not cleared.
            object.__setattr__(
                self,
                "commercial_use",
                _permissive(self.code_license) and (self.weights_license is None or _permissive(self.weights_license)),
            )
        return self

    @property
    def tier(self) -> str:
        return f"{self.id}@{self.version}"


_PERMISSIVE = ("apache", "mit", "bsd", "isc", "cc0", "cc-by-4.0", "public domain")


def _permissive(license_id: str) -> bool:
    low = license_id.lower()
    if any(bad in low for bad in ("non-commercial", "noncommercial", "nc-", "research only", "gpl", "agpl")):
        return False
    return any(good in low for good in _PERMISSIVE)


class SupportDecision(BaseModel):
    """Whether a tool wants a study, and why. Reasons are user-visible."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    supported: bool
    score: float = Field(ge=0, le=1)
    reasons: tuple[str, ...] = ()
    blocking: tuple[str, ...] = ()


class HealthStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"  # e.g. CPU-only fallback, weights present but slow
    UNAVAILABLE = "unavailable"


class HealthReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_id: str
    status: HealthStatus
    detail: str = ""
    device: str | None = None
    checked_at_seconds: float | None = None
    check_duration_s: float | None = None
