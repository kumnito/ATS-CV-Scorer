"""Job titles sent to the job sources: the title(s) of the CV and a few equivalents.

Lot 5 (docs/lot5_elargissement_requetes.md). The French market often posts
under French or neighbouring titles ("Ingénieur IA" rather than "AI Engineer"),
so a search may add equivalent titles taken from the alias list of the profile
closest to the title (sector_registry), never from the CV text.

- primary titles: the title aimed for, split when it holds two ("Cuisinier,
  chef de partie"), or a title the user typed; always searched;
- equivalents: aliases of the profile closest to the first title (MiniLM,
  similarity >= TITLE_MATCH_MIN), French first, English only for IT and
  digital jobs, searched adaptively by job_matcher.

Pure functions apart from the injected `nearest` callable
(SectorDetector.nearest_profile_by_title).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from src.core import lexicons
from src.core.sector_profiles import SectorProfile
from src.core.sector_registry import ALL_PROFILES, GENERIC_PROFILE, SECTOR_DISPLAY_NAMES
from src.core.text_norm import fold

# Titles sent for one search, primary and equivalents together.
MAX_SEARCH_TITLES = 4
# A title split on its separators gives at most this many primary titles.
MAX_PRIMARY_TITLES = 2
# Similarity title ↔ closest alias above which the profile's aliases are
# suggested. Calibrated on 65 labelled titles (benchmarks/calibrate_title_threshold.py,
# tests/fixtures/title_calibration.json): 0.60 suggested 10 wrong profiles
# ("Pilote de ligne" → conducteur de ligne, "Architecte DPLG" → architecte
# logiciel); 0.70 to 0.74: 42 right, 2 wrong (0.81, no threshold removes
# them), 9 missed (no equivalent, as before lot 5). Middle of that plateau.
TITLE_MATCH_MIN = 0.72

# English aliases are suggested for these sectors only: elsewhere they bring
# no offer on the French market (measured: accountant, cook, registered nurse).
_ENGLISH_SECTORS = {SECTOR_DISPLAY_NAMES["informatique_digital"]}

# Seniority qualifiers narrow Adzuna's `what` search too aggressively
# (e.g. "ML Engineer Junior" returns 0 results where "ML Engineer" returns many).
SENIORITY_RE = re.compile(
    r"\b(junior|senior|lead|principal|staff|intern|associate"
    r"|confirm[ée]e?|exp[ée]riment[ée]e?|d[ée]butante?)\b",
    re.IGNORECASE,
)
_SPLIT_RE = re.compile(r"\s*[,/|;]\s*|\s+[-–—&+]\s+|\s+(?:ou|or)\s+", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_FR_MARKERS = {
    "de", "des", "du", "d", "la", "le", "les", "l", "en", "et", "au", "aux", "a",
    "ingenieur", "ingenieure", "charge", "chargee", "chef", "responsable", "agent",
    "conseiller", "conseillere", "employe", "employee", "technicien", "technicienne",
    "directeur", "directrice", "analyste", "developpeur", "developpeuse",
    "infirmier", "infirmiere", "comptable", "vendeur", "vendeuse", "ouvrier",
    "apprentissage", "donnees", "scientifique", "chercheur", "logiciel", "etudes",
    "soignant", "soignante", "cuisinier", "cuisiniere", "sociale",
    "formateur", "formatrice", "avocat", "administratif", "rayon",
    "graphique", "voyage", "commis", "serveur", "serveuse", "magasinier", "caissier",
    "caissiere", "maitre", "hotel", "patissier", "fleuriste", "monteur", "regleur",
}
_EN_MARKERS = {
    "engineer", "developer", "manager", "analyst", "scientist", "researcher", "nurse",
    "cook", "worker", "operator", "accountant", "bookkeeper", "officer", "designer",
    "architect", "specialist", "technician", "driver", "reliability", "software",
    "sales", "registered", "kitchen", "clerk", "keeper", "cashier", "waiter",
    "waitress", "cleaner", "builder", "mason", "bricklayer", "carpenter", "electrician",
    "plumber", "teacher", "lawyer", "receptionist", "housekeeper", "guard", "setter",
    "line", "production", "manufacturing", "warehouse", "picker", "caregiver", "aide",
    "representative", "executive", "consultant", "administrative", "care", "owner", "writer",
    "editor", "planner", "buyer", "head", "learning", "intelligence", "media", "nursing",
    "healthcare", "legal",
}


@dataclass(frozen=True)
class TitlePlan:
    """Titles of one search: primary ones first, then equivalents (in order)."""

    primary: list[str] = field(default_factory=list)
    equivalents: list[str] = field(default_factory=list)
    profile_id: Optional[str] = None
    similarity: float = 0.0

    @property
    def all(self) -> list[str]:
        return [*self.primary, *self.equivalents]


def words(text: str) -> frozenset[str]:
    """Folded word set (case, accents, punctuation ignored)."""
    return frozenset(_TOKEN_RE.findall(fold(text)))


def is_english(text: str) -> bool:
    """Heuristic: English when an English job word appears and nothing French.

    Accented letters or French words win ("ingénieur machine learning" is
    French); with no marker at all the title counts as French (default market).
    """
    if any(unicodedata.decomposition(ch) for ch in text if ch.isalpha() and not ch.isascii()):
        return False
    ws = words(text)
    if ws & _FR_MARKERS:
        return False
    return bool(ws & _EN_MARKERS)


def _trim_title_for_query(title: str) -> str:
    """Drop a trailing company name: words up to the last job-title keyword + 2.

    "Conseiller de vente Sandro" → "Conseiller de vente"; falls back to the
    full title when no keyword is found.
    """
    ws = title.split()
    last_kw = max(
        (i for i, w in enumerate(ws) if lexicons.JOB_TITLE_RE.search(w)),
        default=len(ws) - 1,
    )
    return " ".join(ws[: last_kw + 3])


def clean_search_title(title: str) -> str:
    """Search form of a title: seniority qualifiers and trailing company removed."""
    cleaned = re.sub(r"\s+", " ", SENIORITY_RE.sub("", title or "")).strip(" -–,;/")
    return _trim_title_for_query(cleaned) if cleaned else ""


_TITLE_VOCAB: Optional[frozenset[str]] = None


def _title_vocabulary() -> frozenset[str]:
    """Words of 4 letters or more found in the profile titles and aliases."""
    global _TITLE_VOCAB
    if _TITLE_VOCAB is None:
        _TITLE_VOCAB = frozenset(
            w
            for profile in ALL_PROFILES.values()
            for alias in (profile.job_title, *profile.aliases)
            for w in words(alias)
            if len(w) >= 4
        )
    return _TITLE_VOCAB


def _looks_like_title(text: str) -> bool:
    """A job word of the registry or of JOB_TITLE_RE: rules out "ACME", "Paris"."""
    return bool(words(text) & _title_vocabulary()) or bool(lexicons.JOB_TITLE_RE.search(text))


def split_titles(title: str) -> list[str]:
    """« Cuisinier, chef de partie » → ["Cuisinier", "chef de partie"] (2 at most),
    each in its search form, duplicates (case, accents) removed. A part after
    the first is kept only if it looks like a job title ("ML Engineer - ACME"
    stays one title)."""
    out: list[str] = []
    for part in _SPLIT_RE.split(title or ""):
        cleaned = clean_search_title(part or "")
        if not cleaned or any(words(cleaned) == words(t) for t in out):
            continue
        if out and not _looks_like_title(cleaned):
            continue
        out.append(cleaned)
        if len(out) == MAX_PRIMARY_TITLES:
            break
    return out


def matching_form(title: str) -> str:
    """First part of the title, seniority removed but NOT trimmed: the words
    that tell the job apart stay ("Chargé de mission RSE" would be trimmed to
    "Chargé de mission", closest to the HR profile)."""
    for part in _SPLIT_RE.split(title or ""):
        form = re.sub(r"\s+", " ", SENIORITY_RE.sub("", part or "")).strip(" -–,;/")
        if form:
            return form
    return ""


def _usable(alias: str) -> bool:
    """Acronyms of 2 letters or less ("rn") match too much free text."""
    return len(alias.replace(" ", "")) > 2


def english_anchor(profile: SectorProfile) -> Optional[str]:
    """Most common English title of an IT and digital profile: its job title
    when English ("Machine Learning Engineer"), else its first English alias
    ("DevOps engineer"). None for other sectors."""
    if profile.sector not in _ENGLISH_SECTORS:
        return None
    return next((a for a in (profile.job_title, *profile.aliases) if is_english(a)), None)


def equivalent_titles(
    primary: list[str], profile: SectorProfile, slots: Optional[int] = None
) -> list[str]:
    """Aliases of `profile` worth searching besides `primary`, in search order.

    Registry order, French first, then English for IT and digital jobs only.
    Removed: duplicates, acronyms of 2 letters or less, and any alias whose
    words include those of a title already kept ("comptable général" ⊇
    "comptable": the sources combine words with AND, so it would only return
    a subset of the offers already found).

    IT and digital jobs keep one place for their most common English title
    (english_anchor) unless a primary title already is it: "AI Engineer" gets
    "Machine Learning Engineer" (+43 offers in France, lot 5 recette). With
    `slots`, at most that many titles, French first, the anchor last.
    """
    seen = [words(t) for t in primary]

    def usable(alias: str) -> bool:
        w = words(alias)
        return bool(w) and _usable(alias) and not any(w >= s for s in seen)

    anchor = english_anchor(profile)
    if anchor is not None and usable(anchor):
        seen.append(words(anchor))
    else:
        anchor = None
    candidates = [profile.job_title, *profile.aliases]
    french = [a for a in candidates if not is_english(a)]
    english = (
        [a for a in candidates if is_english(a) and a != anchor]
        if profile.sector in _ENGLISH_SECTORS
        else []
    )
    kept_fr: list[str] = []
    kept_en: list[str] = []
    for alias, kept in [*((a, kept_fr) for a in french), *((a, kept_en) for a in english)]:
        if usable(alias):
            kept.append(alias)
            seen.append(words(alias))
    if anchor is None:
        ordered = [*kept_fr, *kept_en]
        return ordered if slots is None else ordered[: max(0, slots)]
    if slots is None:
        return [*kept_fr, anchor, *kept_en]
    if slots <= 0:
        return []
    french_part = kept_fr[: slots - 1]
    return [*french_part, anchor, *kept_en][:slots]


def build_title_plan(
    title: str,
    nearest: Optional[Callable[[str], tuple[Optional[str], float]]] = None,
    cap: int = MAX_SEARCH_TITLES,
    threshold: float = TITLE_MATCH_MIN,
) -> TitlePlan:
    """Primary titles from `title`, plus equivalents of the closest profile.

    Without `nearest`, or below `threshold`, no equivalent is suggested.
    """
    primary = split_titles(title)[:cap]
    if not primary or nearest is None:
        return TitlePlan(primary=primary)
    profile_id, similarity = nearest(matching_form(title))
    profile = ALL_PROFILES.get(profile_id or "")
    if profile is None or profile is GENERIC_PROFILE or similarity < threshold:
        return TitlePlan(primary=primary, similarity=similarity)
    equivalents = equivalent_titles(primary, profile, slots=cap - len(primary))
    return TitlePlan(primary, equivalents, profile_id, similarity)


def can_suggest_titles(selected: list[str], cap: int = MAX_SEARCH_TITLES) -> bool:
    """Suggesting equivalents can add something: one title to start from, and
    a free place (UI: the suggestion button only shows then)."""
    n = len([t for t in selected or [] if str(t).strip()])
    return 0 < n < cap


def plan_from_selection(
    selected: Iterable[str],
    known_equivalents: Iterable[str],
    cap: int = MAX_SEARCH_TITLES,
) -> TitlePlan:
    """Plan of the titles kept by the user (UI tags), in their order.

    A tag that was suggested as an equivalent stays one (searched adaptively);
    any other tag (title of the CV, title typed) is primary. When the user kept
    only equivalents, they become primary: they are what is left to search.
    """
    known = {words(t) for t in known_equivalents}
    titles: list[str] = []
    for raw in selected or []:
        cleaned = clean_search_title(str(raw))
        if cleaned and all(words(cleaned) != words(t) for t in titles):
            titles.append(cleaned)
    titles = titles[:cap]
    primary = [t for t in titles if words(t) not in known]
    equivalents = [t for t in titles if words(t) in known]
    if not primary:
        return TitlePlan(primary=equivalents)
    return TitlePlan(primary=primary, equivalents=equivalents)
