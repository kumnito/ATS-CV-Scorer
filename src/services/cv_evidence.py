"""CV evidence index: where each term of a CV appears, and in what role.

Lot 4. The rewrite verifier (`rewrite_verifier.py`) checks AI suggestions
against this index instead of trusting the LLM's own judgement: a term can
only be presented as practiced if it sits on an experience or project line.

Sections are grouped by origin:
  practice — experience, projects: what the candidate did
  training — education, certifications: what the candidate learned
  listed   — skills, languages: what the candidate lists
  profile  — header, summary: what the candidate claims about themselves
  planned  — any line that explicitly says it is not done ("non codée",
             "prévu", "not yet"): never counts as practice (lot 4c)
  other    — interests, contact, unknown: never counts as practice
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import snowballstemmer
from pydantic import BaseModel, Field
from spacy.lang.en.stop_words import STOP_WORDS as EN_STOP_WORDS
from spacy.lang.fr.stop_words import STOP_WORDS as FR_STOP_WORDS

from src.core import pii
from src.core.schemas import CVLine, NormalizedCV
from src.core.text_norm import WORD_RE, fold

Origin = Literal["practice", "training", "listed", "profile", "planned", "other"]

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
ORIGIN_RANK: tuple[Origin, ...] = ("practice", "training", "listed", "profile", "planned", "other")


def origin_of(section: str) -> Origin:
    """Origin of a section: where a rewrite anchored there will be displayed."""
    return SECTION_ORIGIN.get(section, "other")


def line_origin(line: CVLine) -> Origin:
    """Origin of the evidence a line gives: a planned line proves nothing done."""
    return "planned" if line.status == "planned" else origin_of(line.section)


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


# ── Pseudonymisation (audit RGPD 2026-12-08) ─────────────────────────────────
#
# The lines sent to Claude, and checked by the verifier: the feedback needs the
# experience, not the identity. Header and contact lines are dropped, except
# the line holding the job title; e-mails, phone numbers, URLs, addresses and
# the name are replaced by placeholders in every other line.

_IDENTITY_SECTIONS = frozenset({"header", "contact"})


def _title_line(
    lines: list[CVLine], title: str | None, name_re: re.Pattern | None, location: str | None
) -> tuple[str, str] | None:
    """(line id, text to keep) of the header line holding the job title.

    The line is the first header line holding the cleaned job title (or held
    by it: "Cuisinier" for "Cuisinier, chef de partie"). Failing that, and only
    when header.name is a real name (so the header was parsed), the first
    header line without the name nor contact details. Only its segments free of
    personal data are kept (city, country, name, e-mail… dropped).
    """
    header = [ln for ln in lines if ln.section in _IDENTITY_SECTIONS]
    chosen: CVLine | None = None
    if title:
        ft = fold(title)
        for ln in header:
            fl = fold(ln.text)
            if re.search(rf"(?<!\w){re.escape(ft)}(?!\w)", fl) or (
                len(fl) >= 3 and re.search(rf"(?<!\w){re.escape(fl)}(?!\w)", ft)
            ):
                chosen = ln
                break
    if chosen is None and name_re is not None:
        chosen = next(
            (ln for ln in header if pii.scrub(ln.text, name_re) == ln.text and len(ln.text.split()) <= 10),
            None,
        )
    if chosen is None:
        return None
    text = pii.identity_free_segments(chosen.text, name_re, location)
    return (chosen.id, text) if pii.has_content(text) else None


def pseudonymize_lines(lines: list[CVLine], cv: NormalizedCV) -> list[CVLine]:
    """CV lines without identity: what is sent to Claude and verified.

    Pure function. Line ids are kept (gaps where lines are dropped), so the
    rewrites Claude anchors on them are checked against the same text.
    ``cv`` must be the parsed CV: its ``job_title`` is already cleaned.
    """
    name_re = pii.name_pattern(cv.header.name)
    # cv.location may come from spaCy NER and be wrong ("IA" on the lot-4
    # fixture): only a city read in the header or confirmed by a postal code.
    city = cv.header.location or (cv.location if cv.postal_code else None)
    title = _title_line(lines, cv.job_title, name_re, city)
    out: list[CVLine] = []
    for ln in lines:
        if ln.section in _IDENTITY_SECTIONS:
            if title is not None and ln.id == title[0]:
                out.append(ln.model_copy(update={"text": title[1]}))
            continue
        text = pii.scrub(ln.text, name_re)
        if text != ln.text and not pii.has_content(text):
            continue  # a line that held nothing but contact details
        out.append(ln if text == ln.text else ln.model_copy(update={"text": text}))
    return out


def _date_span(start: str | None, end: str | None) -> str:
    return " – ".join(p for p in (start, end) if p)


# ── Term index ───────────────────────────────────────────────────────────────
#
# A term is matched on its folded form, its plural-stripped form, and its
# French / English Snowball stems. Short stems merge unrelated words and are
# not used: "data" / "date" ("dat"), "ragas" / "rag" ("rag"), and — measured
# on the lot-4 fixture — "générative" / "génération" ("géner"), which made
# "IA générative" look practiced in a project whose generation is not coded.
# Cost: "évaluation" / "évaluer" ("évalu") no longer match (a false block,
# never a false pass).

_MIN_STEM_LEN = 6
_FR_STEMMER = snowballstemmer.stemmer("french")
_EN_STEMMER = snowballstemmer.stemmer("english")
# French elisions: WORD_RE splits "qu'il" into "qu" + "il", and spaCy lists
# "qu'" but not "qu" (nor "lorsqu", "puisqu"). Counted as words, they made
# "lorsqu'il" a NEW_TERM (recette 4c).
_ELISIONS = frozenset({"qu", "jusqu", "lorsqu", "puisqu"})
_STOP_WORDS = frozenset(fold(w) for w in FR_STOP_WORDS | EN_STOP_WORDS) | _ELISIONS
# Bilingual spellings of the same term.
_EQUIVALENTS = {"ia": "ai", "ai": "ai", "tal": "nlp", "nlp": "nlp"}
# Numbers outside words: "396", "1,5", "2024", "30" in "30 %" — not "3" in "bge-m3".
_NUMBER_RE = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class Term:
    surface: str
    keys: frozenset[str]

    def matches(self, keys: set[str] | frozenset[str]) -> bool:
        return not self.keys.isdisjoint(keys)


def _word_keys(word: str) -> set[str]:
    low = word.casefold()
    folded = fold(low)
    keys = {f"w:{folded}"}
    if folded in _EQUIVALENTS:
        keys.add(f"w:{_EQUIVALENTS[folded]}")
    if len(folded) >= 4 and folded[-1] in "sx":
        keys.add(f"w:{folded[:-1]}")
    for tag, stemmer in (("fr", _FR_STEMMER), ("en", _EN_STEMMER)):
        stem = fold(stemmer.stemWord(low))
        if len(stem) >= _MIN_STEM_LEN:
            keys.add(f"{tag}:{stem}")
    return keys


def terms(text: str, extra_stop: frozenset[str] = frozenset()) -> list[Term]:
    """Content words of a text (stop words and single letters left out)."""
    out: list[Term] = []
    for word in WORD_RE.findall(text or ""):
        folded = fold(word)
        if len(folded) < 2 or folded in _STOP_WORDS or folded in extra_stop:
            continue
        out.append(Term(word, frozenset(_word_keys(word))))
    return out


def term(word: str) -> Term:
    return Term(word, frozenset(_word_keys(word)))


def numbers(text: str) -> set[str]:
    return {m.replace(",", ".") for m in _NUMBER_RE.findall(text or "")}


def _index_keys(text: str) -> set[str]:
    """Keys of every word of a line, and of each part of compound words."""
    keys: set[str] = set()
    for word in WORD_RE.findall(text or ""):
        keys |= _word_keys(word)
        parts = re.split(r"[.\-]", word)
        if len(parts) > 1:
            for part in parts:
                if part:
                    keys |= _word_keys(part)
    return keys


EntryKey = tuple[str, object]


@dataclass
class CVEvidence:
    """Where each term and number of a CV appears: line, entry, origin."""

    lines: dict[str, CVLine]
    keys_by_line: dict[str, set[str]] = field(default_factory=dict)
    numbers_by_line: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def from_lines(cls, lines: list[CVLine]) -> "CVEvidence":
        ev = cls(lines={ln.id: ln for ln in lines})
        for ln in lines:
            ev.keys_by_line[ln.id] = _index_keys(ln.text)
            ev.numbers_by_line[ln.id] = numbers(ln.text)
        return ev

    @classmethod
    def from_cv(cls, cv: NormalizedCV) -> "CVEvidence":
        return cls.from_lines(get_section_lines(cv))

    def entry_of(self, line_id: str) -> EntryKey:
        ln = self.lines[line_id]
        # A line without entry is its own entry.
        return (ln.section, ln.entry if ln.entry is not None else line_id)

    def entry_lines(self, line_ids: list[str]) -> list[str]:
        """Every line of the entries the given lines belong to."""
        wanted = {self.entry_of(i) for i in line_ids if i in self.lines}
        return [i for i in self.lines if self.entry_of(i) in wanted]

    def has(self, t: Term) -> bool:
        return any(t.matches(keys) for keys in self.keys_by_line.values())

    def lines_with(self, t: Term) -> list[str]:
        return [i for i, keys in self.keys_by_line.items() if t.matches(keys)]

    def origins(self, t: Term) -> set[Origin]:
        return {line_origin(self.lines[i]) for i in self.lines_with(t)}

    def is_planned(self, line_id: str) -> bool:
        return self.lines[line_id].status == "planned"

    def phrase_lines(self, phrase: str) -> list[str]:
        """Lines holding every content word of a phrase ("machine learning")."""
        words = terms(phrase) or [term(phrase)]
        return [i for i, keys in self.keys_by_line.items() if all(w.matches(keys) for w in words)]

    def in_lines(self, t: Term, line_ids: list[str]) -> bool:
        return any(t.matches(self.keys_by_line.get(i, set())) for i in line_ids)

    def numbers_in(self, line_ids: list[str]) -> set[str]:
        out: set[str] = set()
        for i in line_ids:
            out |= self.numbers_by_line.get(i, set())
        return out


# ── Job-offer keyword evidence ───────────────────────────────────────────────


class KeywordEvidence(BaseModel):
    """Where a keyword of the job offer appears in the CV, if anywhere."""

    keyword: str
    status: Origin | Literal["absent"]   # strongest origin found
    sections: list[str] = Field(default_factory=list)
    line_ids: list[str] = Field(default_factory=list)  # first two lines


def keyword_evidence(keywords: list[str], evidence: CVEvidence) -> list[KeywordEvidence]:
    out: list[KeywordEvidence] = []
    for kw in keywords:
        ids = evidence.lines_with(term(kw)) if len(kw.split()) == 1 else evidence.phrase_lines(kw)
        origins = {line_origin(evidence.lines[i]) for i in ids}
        status = next((o for o in ORIGIN_RANK if o in origins), "absent")
        sections = sorted({evidence.lines[i].section for i in ids})
        out.append(KeywordEvidence(keyword=kw, status=status, sections=sections, line_ids=ids[:2]))
    return out
