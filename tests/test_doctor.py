"""``radion doctor``: a check that cannot be answered says so.

The interesting assertion is not that it prints paths - it is that a broken
install is reported as broken, with an exit code a script can read, and that
nothing is fabricated when a fact is unavailable.
"""

from __future__ import annotations

from radion.config import Settings
from radion.doctor import FAIL, OK, WARN, Check, format_checks, run_doctor


def _settings(tmp_path, database_url: str = "postgresql+psycopg://x:y@127.0.0.1:1/x") -> Settings:
    return Settings(
        database_url=database_url,
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path / "inbox",
        bench_packs_dir=tmp_path / "packs",
        bench_private_dir=tmp_path / "packs-private",
    )


def test_doctor_reports_every_group(tmp_path):
    code, checks = run_doctor(_settings(tmp_path))
    names = [check.name for check in checks]
    assert "python" in names
    assert "data root" in names
    assert "database" in names
    assert any(name.startswith("decode ") for name in names)
    assert "long paths" in names
    assert "case sensitivity" in names
    assert any(name.startswith("port ") for name in names)
    assert code in (0, 1)


def test_doctor_fails_on_an_unreachable_database(tmp_path):
    code, checks = run_doctor(_settings(tmp_path))
    database = next(check for check in checks if check.name == "database")
    assert database.status == FAIL
    assert "unreachable" in database.detail
    # An unreachable database is what makes the exit code non-zero.
    assert code == 1


def test_doctor_does_not_fabricate_the_codec_list(tmp_path):
    _code, checks = run_doctor(_settings(tmp_path))
    codecs = next(check for check in checks if check.name == "dicom codecs")
    assert codecs.status in (OK, FAIL)
    assert "pydicom" in codecs.detail


def test_doctor_reports_a_writable_work_dir_as_ok(tmp_path):
    _code, checks = run_doctor(_settings(tmp_path))
    work = next(check for check in checks if check.name == "work")
    assert work.status == OK


def test_format_checks_counts_what_it_printed():
    rendered = format_checks(
        [Check("a", OK, "fine"), Check("b", WARN, "look at it"), Check("c", FAIL, "broken")]
    )
    assert "1 ok, 1 warning(s), 1 failure(s)" in rendered
    assert "broken" in rendered
