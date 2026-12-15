"""Third-party plugin conformance.

Runs only when the example package is installed (`pip install -e
examples/radion-tool-laa910`). It proves the promise in ADR 0009: a tool that
lives outside the repository is discovered, validated and runnable without any
change to the core.
"""

from __future__ import annotations

import importlib.util

import pytest

from radion.tools.manifest import HealthStatus

EXAMPLE_INSTALLED = importlib.util.find_spec("radion_laa910") is not None

pytestmark = pytest.mark.skipif(
    not EXAMPLE_INSTALLED,
    reason="install examples/radion-tool-laa910 to run plugin conformance",
)


def test_example_plugin_is_discovered_via_entry_point(registry):
    ids = [entry.manifest.id for entry in registry.all()]
    assert "example.laa910-emphysema" in ids


def test_example_plugin_declares_its_licences(registry):
    manifest = registry.get("example.laa910-emphysema").manifest
    assert manifest.code_license == "Apache-2.0"
    assert manifest.maturity.value in {"experimental", "research"}


def test_example_plugin_satisfies_the_adapter_contract(registry, study_context, tool_ctx):
    entry = registry.get("example.laa910-emphysema")
    adapter = entry.instantiate()

    assert adapter.healthcheck().status is HealthStatus.OK
    decision = adapter.supports(study_context)
    assert decision.supported

    before = tool_ctx.volume.copy()
    result = adapter.run(tool_ctx)
    assert result.observations, "example tool produced no observations"
    assert (before == tool_ctx.volume).all(), "plugin must not mutate the input volume"

    observation = result.observations[0]
    assert observation.concept.code == "87433001"  # pulmonary emphysema
    assert observation.confidence.kind.value == "heuristic"
    assert observation.attributes["index"] == "LAA-910"
