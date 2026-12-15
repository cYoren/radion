"""Report templates: what a complete read of an exam type must cover.

A template is not prose. It lists the sections a report of this exam type has,
and for each section the checks it requires. ``draft_report`` uses it to state
what was **not** checked, which is the only honest way to avoid the word
"normal": a quiet study lists what nobody looked at.

Templates live in ``src/radion/templates/<exam_type>.<lang>.yaml`` so a site can
add its own without touching code, and so a reviewer can read the whole set in one
place.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
FALLBACK_LANGUAGE = "en"


class TemplateSection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    title: str
    required_checks: tuple[str, ...] = ()
    not_checked: str = Field(
        default="Not checked in this draft.",
        description="the wording used when a required check has no finding behind it",
    )


class ReportTemplate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    exam_type: str
    language: str
    title: str
    sections: tuple[TemplateSection, ...]
    review_note: str = (
        "Preliminary. An agent drafted this and a human must review it before it is used."
    )

    def as_dict(self) -> dict:
        return self.model_dump(mode="json")


def available(language: str | None = None) -> list[str]:
    """Exam types with a template, optionally in one language."""
    names: list[str] = []
    for path in sorted(TEMPLATE_DIR.glob("*.yaml")):
        stem = path.stem
        if "." not in stem:
            continue
        exam_type, _, lang = stem.rpartition(".")
        if language and lang != language:
            continue
        names.append(exam_type)
    return names


def get_template(exam_type: str, *, language: str = "en") -> dict:
    """Load a template, falling back to English and saying so."""
    candidates = [
        TEMPLATE_DIR / f"{exam_type}.{language}.yaml",
        TEMPLATE_DIR / f"{exam_type}.{FALLBACK_LANGUAGE}.yaml",
    ]
    for path in candidates:
        if path.is_file():
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            template = ReportTemplate.model_validate(payload)
            result = template.as_dict()
            result["resolved"] = path.stem.rpartition(".")[2]
            if path is not candidates[0]:
                result["fallback"] = (
                    f"no {language!r} template for {exam_type!r}; served the English one"
                )
            return result
    known = ", ".join(sorted(set(available()))) or "(none installed)"
    raise ValueError(
        f"no template for exam type {exam_type!r}; known exam types: {known}"
    )


__all__ = [
    "ReportTemplate",
    "TemplateSection",
    "TEMPLATE_DIR",
    "available",
    "get_template",
]
