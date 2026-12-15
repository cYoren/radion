"""The conformance suite itself: passing builtins, named failures, CLI contract.

The exit test for package 2.2 is "the builtin tools pass it; a deliberately
broken adapter fails with a named reason". Both halves are here: the builtins go
through the same session fixture as ``tests/test_tools.py``, and each broken
fixture in ``conformance_fixtures.py`` is asserted to fail on one specific check
id (never on "something went wrong").
"""

from __future__ import annotations

import re

import pytest
from conformance_fixtures import (
    BadScoreAdapter,
    MissingWeightsLicenceAdapter,
    NetworkHealthcheckAdapter,
    NoManifestAdapter,
    NondeterministicAdapter,
    PassingAdapter,
    VolumeMutatingAdapter,
)

from radion.cli import main
from radion.tools.conformance import Finding, load_adapter, run_conformance

pytestmark = pytest.mark.slow

#: Every check a well-formed adapter must be judged by. Stable ids: a rename here
#: is a breaking change for anyone reading conformance output in CI.
EXPECTED_CHECKS = {
    "manifest.id",
    "manifest.version",
    "manifest.capabilities",
    "manifest.code-licence",
    "manifest.weights-licence",
    "manifest.maturity",
    "manifest.adapter-agreement",
    "healthcheck.shape",
    "healthcheck.network",
    "supports.score",
    "supports.reason",
    "supports.network",
    "run.result",
    "run.volume-mutation",
    "run.observation-codes",
    "determinism.two-runs",
}

LINE = re.compile(r"^(PASS|FAIL) (\S+) (\S+): (.+)$")


def _failures(findings: list[Finding]) -> dict[str, str]:
    return {finding.check: finding.detail for finding in findings if not finding.ok}


# ---------------------------------------------------------------------------
# The builtins pass
# ---------------------------------------------------------------------------


def test_every_registered_tool_runs_the_whole_suite(conformance_findings):
    assert conformance_findings, "no tools registered"
    for tool_id, findings in conformance_findings.items():
        assert {finding.check for finding in findings} == EXPECTED_CHECKS, tool_id
        assert all(finding.tool_id == tool_id for finding in findings)


def test_builtin_tools_pass_the_conformance_suite(conformance_findings):
    failures = [
        finding
        for findings in conformance_findings.values()
        for finding in findings
        if not finding.ok
    ]
    assert not failures, "\n".join(finding.line() for finding in failures)


def test_builtin_manifests_declare_their_weights_licence(conformance_findings):
    """The licence trap: no builtin may download weights without a weights licence."""
    for tool_id, findings in conformance_findings.items():
        detail = next(f.detail for f in findings if f.check == "manifest.weights-licence")
        assert detail, tool_id


# ---------------------------------------------------------------------------
# Each broken fixture fails for its own named reason
# ---------------------------------------------------------------------------


def test_a_well_formed_fixture_passes_every_check(study_context, tool_ctx):
    findings = run_conformance(PassingAdapter, study_context, tool_ctx)
    assert len(findings) == len(EXPECTED_CHECKS)
    assert not _failures(findings), "\n".join(f.line() for f in findings if not f.ok)


def test_missing_weights_licence_is_named(study_context, tool_ctx):
    failures = _failures(run_conformance(MissingWeightsLicenceAdapter, study_context, tool_ctx))
    assert set(failures) == {"manifest.weights-licence"}
    assert "weights_license" in failures["manifest.weights-licence"]
    assert "https://example.org/weights.bin" in failures["manifest.weights-licence"]


def test_volume_mutation_is_named_and_the_volume_is_restored(study_context, tool_ctx):
    before = tool_ctx.volume.copy()
    failures = _failures(run_conformance(VolumeMutatingAdapter, study_context, tool_ctx))
    assert "run.volume-mutation" in failures
    assert "modified the shared input volume" in failures["run.volume-mutation"]
    # The suite must leave the caller's fixture as it found it.
    assert (before == tool_ctx.volume).all()


def test_out_of_range_support_score_is_named(study_context, tool_ctx):
    failures = _failures(run_conformance(BadScoreAdapter, study_context, tool_ctx))
    assert set(failures) == {"supports.score"}
    assert "1.5" in failures["supports.score"]


def test_network_in_healthcheck_is_named_even_when_swallowed(study_context, tool_ctx):
    failures = _failures(run_conformance(NetworkHealthcheckAdapter, study_context, tool_ctx))
    assert set(failures) == {"healthcheck.network"}
    assert "example.org" in failures["healthcheck.network"]


def test_nondeterministic_output_is_named(study_context, tool_ctx):
    failures = _failures(run_conformance(NondeterministicAdapter, study_context, tool_ctx))
    assert set(failures) == {"determinism.two-runs"}
    assert "two runs on the same input differ" in failures["determinism.two-runs"]


def test_a_class_without_a_manifest_fails_immediately(study_context, tool_ctx):
    findings = run_conformance(NoManifestAdapter, study_context, tool_ctx)
    assert [(f.check, f.ok) for f in findings] == [("manifest.id", False)]
    assert "no ToolManifest" in findings[0].detail


def test_an_unresolvable_manifest_adapter_path_is_named(study_context, tool_ctx):
    """A manifest that cites a class the module never binds cannot be imported."""
    broken = type(
        "BrokenAgreement",
        (PassingAdapter,),
        {"manifest": PassingAdapter.manifest.model_copy(update={"adapter": "conformance_fixtures:Absent"})},
    )
    failures = _failures(run_conformance(broken, study_context, tool_ctx))
    assert set(failures) == {"manifest.adapter-agreement"}
    assert "does not import" in failures["manifest.adapter-agreement"]


# ---------------------------------------------------------------------------
# Loading a spec
# ---------------------------------------------------------------------------


def test_load_adapter_resolves_a_class():
    assert load_adapter("conformance_fixtures:PassingAdapter") is PassingAdapter


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        ("not-a-spec", "is not a module:Class import path"),
        ("no_such_module_xyz:Thing", "cannot import no_such_module_xyz"),
        ("conformance_fixtures:Absent", "has no attribute Absent"),
        ("radion.tools.manifest:HealthStatus", "is not a BaseAdapter subclass"),
    ],
)
def test_load_adapter_names_what_is_wrong(spec: str, reason: str):
    from radion.tools.conformance import ConformanceError

    with pytest.raises(ConformanceError, match=reason):
        load_adapter(spec)


# ---------------------------------------------------------------------------
# The CLI: one line per check, exit 0 only when everything passes
# ---------------------------------------------------------------------------


def _run_cli(capsys, *args: str) -> tuple[int, str]:
    code = main(["plugin", "test", *args])
    return code, capsys.readouterr().out


def test_cli_exits_zero_when_every_check_passes(capsys, phantom_dir):
    code, out = _run_cli(capsys, "conformance_fixtures:PassingAdapter", "--dir", str(phantom_dir))
    assert code == 0
    check_lines = [line for line in out.splitlines() if LINE.match(line)]
    assert len(check_lines) == len(EXPECTED_CHECKS)
    assert all(line.startswith("PASS ") for line in check_lines)
    assert "0 failed" in out


def test_cli_exits_one_and_names_the_failing_check(capsys, phantom_dir):
    code, out = _run_cli(
        capsys, "conformance_fixtures:MissingWeightsLicenceAdapter", "--dir", str(phantom_dir)
    )
    assert code == 1
    failures = [line for line in out.splitlines() if line.startswith("FAIL ")]
    assert len(failures) == 1
    assert "manifest.weights-licence" in failures[0]
    assert "weights_license" in failures[0]
    assert "1 failed" in out
    assert "failed: example.conformance-missing-weights-licence" in out


def test_cli_reports_a_broken_import_as_a_named_failure(capsys):
    code, out = _run_cli(capsys, "no_such_module_xyz:Thing")
    assert code == 1
    assert out.startswith("FAIL no_such_module_xyz:Thing plugin.import: "), out
    assert "Traceback" not in out
    assert "1 failed" in out


def test_cli_reports_an_unreadable_study_as_a_named_failure(capsys, tmp_path):
    code, out = _run_cli(capsys, "conformance_fixtures:PassingAdapter", "--dir", str(tmp_path))
    assert code == 1
    assert "study.context" in out
    assert "Traceback" not in out


def test_cli_without_arguments_tests_every_registered_tool(capsys, monkeypatch, phantom_dir):
    """The default target list is the registry, so a new tool is never skipped."""
    from types import SimpleNamespace

    from radion.tools import registry as registry_module

    entry = SimpleNamespace(manifest=PassingAdapter.manifest, adapter_cls=PassingAdapter)
    fake = SimpleNamespace(all=lambda: [entry], failures=lambda: {})
    monkeypatch.setattr(registry_module, "get_registry", lambda: fake)

    code, out = _run_cli(capsys, "--dir", str(phantom_dir))
    assert code == 0
    assert "PASS example.conformance-passing manifest.id" in out
    assert "1 tool(s)" in out


def test_cli_output_format_is_one_line_per_check(capsys, phantom_dir):
    _, out = _run_cli(
        capsys,
        "conformance_fixtures:PassingAdapter",
        "conformance_fixtures:VolumeMutatingAdapter",
        "--dir",
        str(phantom_dir),
    )
    check_lines = [line for line in out.splitlines() if LINE.match(line)]
    assert len(check_lines) == 2 * len(EXPECTED_CHECKS)
    for line in check_lines:
        status, tool_id, check, detail = LINE.match(line).groups()
        assert status in {"PASS", "FAIL"}
        assert check in EXPECTED_CHECKS, check
        assert detail.strip()
        assert not detail.endswith(".")
    assert "2 tool(s)" in out
