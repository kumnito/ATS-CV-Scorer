"""French locations validated against the official commune list.

Only a validated location is sent to the job boards (audit RGPD 2026-12-08):
a postal code that exists, a department number, or a commune of the official
list (geo.api.gouv.fr, Licence Ouverte 2.0; ``make update-communes``). A value
that matches the candidate's name is rejected. In doubt — an unknown word, a
city name shared by several communes with no department to tell them apart —
there is no location: the search covers the whole of France.

Pure functions; the reference tables are read once, on first use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from src.core.text_norm import fold

_DATA = Path(__file__).parent / "data"

# Department in parentheses after a city: "Croix (59)", "Ajaccio (2A)", "Le Port (974)".
_DEPT_TOKEN = r"(?:0[1-9]|[1-8]\d|9[0-5]|2[AaBb]|97[1-6])"
# Up to 5 words; the commune is then the longest tail (city before the code or
# department) or prefix (city after the postal code) found in the official list.
_CITY = r"(?<![\w'’-])([A-ZÀ-Ý][\wà-öù-ÿ'’-]*(?:[ \t-]+[A-ZÀ-Ýa-zà-öù-ÿ][\wà-öù-ÿ'’-]*){0,4})"
CITY_DEPT_RE = re.compile(rf"{_CITY}[ \t]*\([ \t]*({_DEPT_TOKEN})[ \t]*\)")
# "Lille, France" / "Lille - France".
CITY_COUNTRY_RE = re.compile(rf"{_CITY}[ \t]*[,–—-][ \t]*France\b")
_PC = r"(?<!\d)(\d{5})(?!\d)"
POSTAL_FIRST_RE = re.compile(rf"{_PC}[ \t,–—-]*{_CITY}")
CITY_POSTAL_RE = re.compile(rf"{_CITY}[ \t]*,?[ \t]*{_PC}")
# A department number alone (no city): "(59)" or "59" as a whole token.
_DEPT_ONLY_RE = re.compile(rf"^\(?[ \t]*({_DEPT_TOKEN})[ \t]*\)?$")
# Place qualifiers written next to a city ("métropole lilloise"), on folded text.
_PLACE_WORDS_RE = re.compile(r"\b(?:metropole|agglomeration|banlieue|environs|alentours)\b")


@dataclass(frozen=True)
class Commune:
    insee: str
    name: str
    department: str
    postal_codes: tuple[str, ...]


@dataclass(frozen=True)
class ValidatedLocation:
    """A location the job boards may receive. ``department`` is always set."""

    department: str
    city: Optional[str] = None          # official commune name
    postal_code: Optional[str] = None
    insee_code: Optional[str] = None    # France Travail ``commune`` parameter

    @property
    def label(self) -> str:
        """Free-text place for Adzuna / Jooble ("59170 Croix", "59170", "Nord")."""
        if self.postal_code:
            return f"{self.postal_code} {self.city}" if self.city else self.postal_code
        return department_name(self.department) or self.department


# The 13 metropolitan regions offered in the UI, with their INSEE code
# (France Travail ``region`` parameter).
REGION_CODES: dict[str, str] = {
    "Auvergne-Rhône-Alpes": "84",
    "Bourgogne-Franche-Comté": "27",
    "Bretagne": "53",
    "Centre-Val de Loire": "24",
    "Corse": "94",
    "Grand Est": "44",
    "Hauts-de-France": "32",
    "Île-de-France": "11",
    "Normandie": "28",
    "Nouvelle-Aquitaine": "75",
    "Occitanie": "76",
    "Pays de la Loire": "52",
    "Provence-Alpes-Côte d'Azur": "93",
}


# ── Reference tables ─────────────────────────────────────────────────────────


def _key(name: str) -> str:
    """Comparison key of a place name: no case, accents, hyphens; "St" = "Saint"."""
    words = re.findall(r"[a-z0-9]+", fold(name).replace("œ", "oe"))
    expanded = {"st": "saint", "ste": "sainte"}
    return " ".join(expanded.get(w, w) for w in words)


def _rows(name: str) -> Iterable[list[str]]:
    with open(_DATA / name, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            yield line.rstrip("\n").split("\t")


@lru_cache(maxsize=1)
def _departments() -> dict[str, str]:
    return {code: name for code, name in _rows("departements_fr.tsv")}


@lru_cache(maxsize=1)
def _communes() -> tuple[dict[str, list[Commune]], dict[str, list[Commune]]]:
    """(communes by name key, communes by postal code), metropolitan + DROM only."""
    departments = _departments()
    by_name: dict[str, list[Commune]] = {}
    by_pc: dict[str, list[Commune]] = {}
    for insee, name, dept, pcs in _rows("communes_fr.tsv"):
        if dept not in departments:
            continue  # overseas collectivities: not French departments
        commune = Commune(insee, name, dept, tuple(p for p in pcs.split(",") if p))
        by_name.setdefault(_key(name), []).append(commune)
        for pc in commune.postal_codes:
            by_pc.setdefault(pc, []).append(commune)
    return by_name, by_pc


def department_name(code: str) -> Optional[str]:
    return _departments().get(code)


def is_department(code: Optional[str]) -> bool:
    return bool(code) and code.upper() in _departments()


def is_postal_code(code: Optional[str]) -> bool:
    return bool(code) and code in _communes()[1]


# ── Validation ───────────────────────────────────────────────────────────────


def _name_words(person_name: Optional[str]) -> set[str]:
    return {w for w in _key(person_name or "").split() if len(w) >= 3}


def _matches_name(city: str, name_words: set[str]) -> bool:
    return bool(name_words) and bool(set(_key(city).split()) & name_words)


def _full(commune: Commune, postal_code: Optional[str] = None) -> ValidatedLocation:
    pc = postal_code if postal_code in commune.postal_codes else (commune.postal_codes or (None,))[0]
    return ValidatedLocation(
        department=commune.department, city=commune.name, postal_code=pc, insee_code=commune.insee
    )


def validate(
    city: Optional[str] = None,
    postal_code: Optional[str] = None,
    department: Optional[str] = None,
    *,
    person_name: Optional[str] = None,
) -> Optional[ValidatedLocation]:
    """The validated location for these fields, or None when in doubt.

    ``city`` is rejected when one of its words is a word of ``person_name``
    (header name), whatever else is given. A postal code alone is valid; a
    city alone only when exactly one commune bears that name (within
    ``department`` if given).
    """
    by_name, by_pc = _communes()
    name_words = _name_words(person_name)
    city = (city or "").strip() or None
    if city and _matches_name(city, name_words):
        city = None
    pc = (postal_code or "").strip() or None
    if pc and not pc.isdigit():
        pc = None
    if pc and len(pc) in (2, 3) and department is None:
        department, pc = pc, None  # "59" read as a postal code by a loose parser
    dept = department.upper() if department and is_department(department.upper()) else None

    if pc and pc in by_pc:
        candidates = by_pc[pc]
        if city:
            named = [c for c in candidates if _key(c.name) == _key(city)]
            if len(named) == 1:
                return _full(named[0], pc)
        if len(candidates) == 1 and not _matches_name(candidates[0].name, name_words):
            return _full(candidates[0], pc)
        return ValidatedLocation(department=candidates[0].department, postal_code=pc)

    if city:
        candidates = by_name.get(_key(city), [])
        if dept:
            candidates = [c for c in candidates if c.department == dept]
        if len(candidates) == 1:
            return _full(candidates[0])
    if dept:
        return ValidatedLocation(department=dept)
    return None


def find_in_text(text: str, *, person_name: Optional[str] = None) -> Optional[ValidatedLocation]:
    """First validated location written in ``text``, by decreasing reliability.

    Postal code + city ("59170 Croix", "Croix, 59170"), then city +
    department ("Croix (59)"), then "City, France". Street names never match
    a postal code + city pair whose city is not the commune of that code.
    """
    if not text:
        return None
    for regex, build in (
        (POSTAL_FIRST_RE, lambda m: validate(_city_prefix(m.group(2)), m.group(1), person_name=person_name)),
        (CITY_POSTAL_RE, lambda m: validate(_trim_city(m.group(1)), m.group(2), person_name=person_name)),
        (CITY_DEPT_RE, lambda m: validate(_trim_city(m.group(1)), department=m.group(2), person_name=person_name)),
        (CITY_COUNTRY_RE, lambda m: validate(_trim_city(m.group(1)), person_name=person_name)),
    ):
        for m in regex.finditer(text):
            found = build(m)
            # A postal code next to a street name ("Jean Jaurès, 59170") is
            # kept if the code is real: the city then comes from the list.
            if found is not None:
                return found
    return None


def _trim_city(raw: str) -> str:
    """Longest tail of ``raw`` that names a commune ("Résidence Croix" → "Croix")."""
    words = raw.split()
    by_name = _communes()[0]
    for i in range(len(words)):
        tail = " ".join(words[i:])
        if _key(tail) in by_name:
            return tail
    return raw


def _city_prefix(raw: str) -> str:
    """Longest head of ``raw`` that names a commune ("Croix Métropole" → "Croix")."""
    words = raw.split()
    by_name = _communes()[0]
    for i in range(len(words), 0, -1):
        head = " ".join(words[:i])
        if _key(head) in by_name:
            return head
    return raw


def mentions_location(segment: str) -> bool:
    """True when a short text segment names a place: "Croix (59)", "59170", "(59)",
    "métropole lilloise".

    Used to drop such segments from the header line kept for Claude.
    """
    s = segment.strip()
    if not s:
        return False
    return bool(
        _DEPT_ONLY_RE.match(s)
        or CITY_DEPT_RE.search(s)
        or re.search(_PC, s)
        or _PLACE_WORDS_RE.search(fold(s))
    )
