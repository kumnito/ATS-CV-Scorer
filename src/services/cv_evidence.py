"""CV evidence index: where each term of a CV appears, and in what role.

Lot 4. The rewrite verifier (`rewrite_verifier.py`) checks AI suggestions
against this index instead of trusting the LLM's own judgement: a term can
only be presented as practiced if it sits on an experience or project line.

Sections are grouped by origin:
  practice — experience, projects: what the candidate did
  training — education, certifications: what the candidate learned
  listed   — skills, languages: what the candidate lists
  profile  — header, summary: what the candidate claims about themselves
  other    — interests, contact, unknown: never counts as practice
"""

from __future__ import annotations

from typing import Literal

from src.core.schemas import CVLine, NormalizedCV

Origin = Literal["practice", "training", "listed", "profile", "other"]

SECTION_ORIGIN: dict[str, Origin] = {
    "experience": "practice",
    "projects": "practice",
    "education": "training",
    "certifications": "training",
    "skills": "listed",
    "languages": "listed",
    "summary": "profile",
    "header": "profile",
}

# Strongest evidence first: a term found in practice and in training is practiced.
ORIGIN_RANK: tuple[Origin, ...] = ("practice", "training", "listed", "profile", "other")


def origin_of(section: str) -> Origin:
    return SECTION_ORIGIN.get(section, "other")


def section_lines_from_structured(cv: NormalizedCV) -> list[CVLine]:
    """Build section lines from the structured fields of a NormalizedCV.

    Used for Vision LLM extractions (no positional lines) and as a fallback
    for CVs built without `section_lines`. Contact details (email, phone) are
    left out: they are not evidence and their digits would pollute numbers.
    """
    rows: list[tuple[str, str, int | None]] = []

    def add(section: str, text: object, entry: int | None = None) -> None:
        t = str(text).strip() if text is not None else ""
        if t:
            rows.append((section, t, entry))

    h = cv.header
    add("header", h.name, 0)
    add("header", h.title, 0)
    add("header", h.location, 0)
    if cv.summary:
        add("summary", cv.summary, 0)

    for i, e in enumerate(cv.experience):
        add("experience", " — ".join(p for p in (e.title, e.company) if p), i)
        add("experience", e.period or _date_span(e.date_start, e.date_end), i)
        for b in e.bullets:
            add("experience", b, i)

    for i, p in enumerate(cv.projects):
        add("projects", p.name, i)
        add("projects", p.description, i)
        if p.stack:
            add("projects", ", ".join(p.stack), i)
        for m in p.metrics:
            add("projects", m, i)

    for i, ed in enumerate(cv.education):
        add("education", " — ".join(p for p in (ed.degree, ed.school) if p), i)
        add("education", ed.year or _date_span(ed.date_start, ed.date_end), i)
        for d in ed.details:
            add("education", d, i)
        if ed.skills:
            add("education", ", ".join(ed.skills), i)

    skills = cv.skills.flat()
    if skills:
        add("skills", ", ".join(skills), 0)
    if cv.languages:
        add("languages", ", ".join(cv.languages), 0)

    return [
        CVLine(id=f"L{n:02d}", text=text, section=section, entry=entry)
        for n, (section, text, entry) in enumerate(rows, start=1)
    ]


def get_section_lines(cv: NormalizedCV) -> list[CVLine]:
    """The CV's section lines, rebuilt from structured fields when missing."""
    return cv.section_lines or section_lines_from_structured(cv)


def _date_span(start: str | None, end: str | None) -> str:
    return " – ".join(p for p in (start, end) if p)
