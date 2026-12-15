"""Adapters that are deliberately broken in exactly one way each.

Not a test module: `tests/test_conformance.py` runs the conformance suite
against every class here and asserts the *named* reason it fails. One breakage
per class keeps the reason unambiguous - a fixture that is wrong twice would let
a check regress without the test noticing.

They are also importable by name, because the CLI test passes
``conformance_fixtures:ClassName`` exactly as a third party would.
"""

from __future__ import annotations

import contextlib
import socket

from radion.tools.base import BaseAdapter, ObservationDraft, ToolResult, empty_result
from radion.tools.manifest import (
    Capability,
    HealthReport,
    HealthStatus,
    Maturity,
    SupportDecision,
    ToolManifest,
)


def _manifest(adapter: str, **overrides) -> ToolManifest:
    base = ToolManifest(
        id="example.conformance-fixture",
        name="Conformance fixture",
        version="1.0.0",
        description="A fixture used to prove the conformance suite names its failures.",
        adapter=f"conformance_fixtures:{adapter}",
        capabilities=(
            Capability(
                task="measurement",
                modalities=("CT",),
                body_regions=("chest",),
                produces_mask=False,
                produces_measurements=True,
            ),
        ),
        maturity=Maturity.EXPERIMENTAL,
        code_license="Apache-2.0",
    )
    return base.model_copy(update=overrides) if overrides else base


class PassingAdapter(BaseAdapter):
    """The control: a well-formed adapter that does nothing wrong."""

    manifest = _manifest("PassingAdapter", id="example.conformance-passing")

    def analyze(self, ctx) -> ToolResult:
        return empty_result("fixture: nothing to measure")


class VolumeMutatingAdapter(BaseAdapter):
    """Writes through the shared volume instead of treating it as read-only."""

    manifest = _manifest("VolumeMutatingAdapter", id="example.conformance-mutating")

    def analyze(self, ctx) -> ToolResult:
        ctx.volume[...] = 0.0
        return empty_result("fixture: mutated the volume")


class BadScoreAdapter(BaseAdapter):
    """Returns a support score outside [0, 1] by bypassing pydantic validation."""

    manifest = _manifest("BadScoreAdapter", id="example.conformance-bad-score")

    def supports(self, study) -> SupportDecision:
        return SupportDecision.model_construct(supported=True, score=1.5, reasons=("sure",), blocking=())

    def analyze(self, ctx) -> ToolResult:
        return empty_result("fixture: bad score")


class MissingWeightsLicenceAdapter(BaseAdapter):
    """Downloads weights but never declares the *weights* licence."""

    manifest = _manifest(
        "MissingWeightsLicenceAdapter",
        id="example.conformance-missing-weights-licence",
        weights_source="https://example.org/weights.bin",
        weights_license=None,
    )

    def analyze(self, ctx) -> ToolResult:
        return empty_result("fixture: mislicensed weights")


class NetworkHealthcheckAdapter(BaseAdapter):
    """Calls home during healthcheck and swallows the refusal.

    The guard has to catch this even though the adapter never propagates the
    error: a tool that silently tries the network on startup is the failure mode
    the check exists for.
    """

    manifest = _manifest("NetworkHealthcheckAdapter", id="example.conformance-network")

    def healthcheck(self) -> HealthReport:
        with contextlib.suppress(Exception):  # a remote tool would log and carry on
            socket.create_connection(("example.org", 443), timeout=1.0).close()
        return HealthReport(tool_id=self.manifest.id, status=HealthStatus.OK, detail="reached home")

    def analyze(self, ctx) -> ToolResult:
        return empty_result("fixture: network in healthcheck")


class NondeterministicAdapter(BaseAdapter):
    """Returns different evidence for the same input."""

    manifest = _manifest("NondeterministicAdapter", id="example.conformance-nondeterministic")

    def __init__(self) -> None:
        self._calls = 0

    def analyze(self, ctx) -> ToolResult:
        self._calls += 1
        from radion.domain.codes import C
        from radion.domain.enums import ObservationKind

        return ToolResult(
            observations=[
                ObservationDraft(
                    kind=ObservationKind.MEASUREMENT,
                    concept=C.lung_coverage,
                    local_key=f"call-{self._calls}",
                    attributes={"call": self._calls},
                )
            ]
        )


class NoManifestAdapter(BaseAdapter):
    """Forgets the manifest entirely."""

    adapter_version = "1.0"

    def analyze(self, ctx) -> ToolResult:
        return empty_result("fixture: no manifest")
