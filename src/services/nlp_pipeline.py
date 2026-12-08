import re
from collections import Counter
from datetime import datetime
from typing import Optional

import spacy

from src.core.lexicons import (
    ALL_SKILLS_RE,
    JOB_TITLE_RE,
    LOCATION_BLOCKLIST,
    POSTAL_CODE_CITY_RE,
    PROPER_NOUN_RUN_RE,
    SECTION_HEADERS,
    SECTOR_KEYWORDS,
    TITLE_SPLIT_RE,
    YEAR_RANGE_RE,
    PERSON_NAME_RE,
)
from src.core.geo import ValidatedLocation, find_in_text, validate
from src.core.pii import clean_job_title
from src.core.schemas import NormalizedCV

STREET_TOKENS: frozenset[str] = frozenset({
    "rue", "avenue", "boulevard", "impasse", "allée", "chemin",
    "route", "place", "square", "passage", "voie", "résidence",
    "villa", "cité", "hameau", "lotissement", "lieu-dit",
    "jaurès", "jauress",
})


class NLPPipeline:
    def __init__(self, model: str = "en_core_web_sm") -> None:
        self.nlp = spacy.load(model)

    def parse_normalized(self, normalized_cv: NormalizedCV) -> NormalizedCV:
        """Enrich a NormalizedCV with derived fields, preferring structured fields.

        Structured fields (job_title, location, skills, experience_years,
        sections) are taken directly from NormalizedCV where available —
        bypassing the brittle regex/NER path that is unreliable on French CVs.
        spaCy is still used for entities and keyword extraction on raw_text.
        """
        cleaned = _clean_text(normalized_cv.raw_text)
        doc = self.nlp(cleaned[:100_000])
        entities = _extract_entities(doc)

        sections = _build_sections_from_normalized(normalized_cv)
        all_skills = normalized_cv.skills.flat()

        exp_months = sum(e.duration_months or 0 for e in normalized_cv.experience)
        exp_years: Optional[float] = None
        if exp_months > 0:
            exp_years = round(exp_months / 12, 1)
        else:
            exp_years = _estimate_experience_years(sections.get("experience", ""))

        raw_job_title = (
            normalized_cv.header.title
            # Most recent experience title is cleaner than header title for CVs
            # where the header line mixes the title and the company name without
            # a separator (e.g. "Conseiller de vente Sandro").
            or (normalized_cv.experience[0].title if normalized_cv.experience else None)
            or _extract_job_title(sections.get("header", ""))
        )
        # Cleaned at creation: the title goes to Claude, the job boards and the
        # UI. The raw one still feeds the location cascade (postal code + city
        # glued to the title on noisy headers).
        job_title = clean_job_title(raw_job_title, name=normalized_cv.header.name)
        # Queries to the job boards start from the title aimed for: the header
        # one, else the position held today — never a past position
        # (experience[0] stays a fallback of job_title for sector detection).
        target_title = clean_job_title(
            normalized_cv.header.title
            or _extract_job_title(sections.get("header", ""))
            or _current_position_title(normalized_cv),
            name=normalized_cv.header.name,
        )
        place = _resolve_location(
            normalized_cv, raw_job_title or "", sections.get("header", ""), entities
        )
        sector = _extract_sector(normalized_cv)

        return normalized_cv.model_copy(update={
            "raw_text": cleaned,
            "sections": sections,
            "entities": entities,
            "skills_flat": all_skills or _extract_skills(cleaned),
            "experience_years": exp_years,
            "keywords": _extract_keywords(doc),
            "job_title": job_title,
            "target_title": target_title,
            "location": place.city if place else None,
            "postal_code": place.postal_code if place else None,
            "department": place.department if place else None,
            "insee_code": place.insee_code if place else None,
            "sector": sector,
        })


# --- helpers (module-level for testability) ---


def _extract_sector(normalized_cv: NormalizedCV) -> Optional[str]:
    """Detect professional sector from experience entries (titles, company, bullets)."""
    if not normalized_cv.experience:
        return None
    experience_text = " ".join(
        " ".join(filter(None, [e.title, e.company] + list(e.bullets)))
        for e in normalized_cv.experience
    ).lower()
    for keywords, sector in SECTOR_KEYWORDS:
        if any(kw in experience_text for kw in keywords):
            return sector
    return None


_CURRENT_PERIOD_RE = re.compile(
    r"aujourd|pr[ée]sent|en\s+cours|actuel|\bnow\b|\bcurrent\b|\btoday\b", re.IGNORECASE
)


def _current_position_title(cv: NormalizedCV) -> Optional[str]:
    """Title of the latest position if it is still held ("2020 - Aujourd'hui")."""
    if not cv.experience:
        return None
    latest = cv.experience[0]
    if latest.title and latest.period and _CURRENT_PERIOD_RE.search(latest.period):
        return latest.title
    return None


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_sections(text: str) -> dict[str, str]:
    lines = text.split("\n")
    buckets: dict[str, list[str]] = {"header": []}
    current = "header"

    for line in lines:
        stripped = line.strip()
        matched = _match_section_header(stripped)
        if matched:
            current = matched
            buckets.setdefault(current, [])
        else:
            buckets.setdefault(current, []).append(stripped)

    return {k: "\n".join(v).strip() for k, v in buckets.items() if any(v)}


def _match_section_header(line: str) -> Optional[str]:
    if not line or len(line) > 60:
        return None
    normalized = line.lower().rstrip(":").strip()
    looks_like_header = (
        line.isupper() or line.endswith(":") or re.match(r"^[A-Z][A-Za-z\s&/]+$", line)
    )
    if not looks_like_header:
        return None
    for section, pattern in SECTION_HEADERS.items():
        if re.match(pattern, normalized, re.IGNORECASE):
            return section
    return None


def _extract_entities(doc) -> dict[str, list[str]]:
    mapping = {
        "PERSON": "persons",
        "ORG": "organizations",
        "GPE": "locations",
        "LOC": "locations",
        "DATE": "dates",
    }
    result: dict[str, list[str]] = {v: [] for v in mapping.values()}
    for ent in doc.ents:
        key = mapping.get(ent.label_)
        if key:
            result[key].append(ent.text)
    return {k: list(dict.fromkeys(v)) for k, v in result.items()}


def _looks_like_person_name(line: str) -> bool:
    words = line.split()
    return (
        1 < len(words) <= 4
        and all(PERSON_NAME_RE.match(w) for w in words)
        and not JOB_TITLE_RE.search(line)
    )


def _extract_job_title(header_text: str) -> Optional[str]:
    for line in header_text.split("\n"):
        stripped = line.strip()
        if (
            not stripped
            or _looks_like_person_name(stripped)
            or not JOB_TITLE_RE.search(stripped)
        ):
            continue
        for segment in TITLE_SPLIT_RE.split(stripped):
            segment = segment.strip()
            if segment and JOB_TITLE_RE.search(segment):
                return segment
    return None


def _has_street_token(candidate: str) -> bool:
    """Return True if candidate contains a French street-type token."""
    tokens = set(re.split(r"[\s\-]+", candidate.lower()))
    return bool(STREET_TOKENS & tokens)


def _resolve_location(
    cv: NormalizedCV,
    raw_job_title: str,
    header_text: str,
    entities: dict[str, list[str]],
) -> Optional[ValidatedLocation]:
    """The CV's location, validated against the official commune list, or None.

    Only a validated value reaches the job boards (audit RGPD 2026-12-08):
    spaCy NER took the candidate's surname or "IA" for
    a city. Sources by decreasing reliability: the header's own location
    field ("Croix (59) — métropole lilloise"), the header lines, the raw
    title (city glued to it on noisy headers), the whole text (postal code +
    city first: "59170 Croix" before a street name), then NER candidates,
    kept only when exactly one commune bears that name. A value matching the
    header name is always rejected.
    """
    name = cv.header.name
    header_lines = "\n".join(ln.text for ln in cv.section_lines if ln.section == "header")
    sources = (
        lambda: find_in_text(cv.header.location or "", person_name=name),
        lambda: validate(cv.header.location, cv.header.postal_code, person_name=name),
        lambda: find_in_text(header_lines, person_name=name),
        lambda: find_in_text(raw_job_title, person_name=name),
        lambda: find_in_text(cv.raw_text, person_name=name),
    )
    for source in sources:
        found = source()
        if found is not None:
            return found
    for candidate in _location_candidates(header_text, entities):
        found = validate(candidate, person_name=name)
        if found is not None:
            return found
    return None


def _clean_location_candidate(raw: str) -> Optional[str]:
    runs = PROPER_NOUN_RUN_RE.findall(raw)
    if not runs:
        return None
    return max(runs, key=len).strip(" ,-")


def _extract_location(
    header_text: str, entities: dict[str, list[str]]
) -> Optional[str]:
    candidates = _location_candidates(header_text, entities)
    return candidates[0] if candidates else None


def _location_candidates(header_text: str, entities: dict[str, list[str]]) -> list[str]:
    """Unvalidated city candidates: postal match in the header, else NER
    locations (blocklist and street names filtered), header mentions first."""
    postal_match = POSTAL_CODE_CITY_RE.search(header_text)
    if postal_match:
        city = postal_match.group(2) or postal_match.group(3)
        return [city.strip().title()] if city else []

    locations = list(
        dict.fromkeys(
            filter(
                None,
                (
                    _clean_location_candidate(loc)
                    for loc in entities.get("locations", [])
                    if loc.lower().strip() not in LOCATION_BLOCKLIST
                    and not _has_street_token(loc)
                ),
            )
        )
    )
    in_header = sorted(
        (header_text.index(loc), loc) for loc in locations if loc in header_text
    )
    first = [loc for _, loc in in_header]
    return first + [loc for loc in locations if loc not in first]


def _extract_skills(text: str) -> list[str]:
    text_lower = text.lower()
    return sorted(set(ALL_SKILLS_RE.findall(text_lower)))


def _estimate_experience_years(experience_text: str) -> Optional[float]:
    if not experience_text:
        return None

    current_year = datetime.now().year
    total = 0.0

    for m in YEAR_RANGE_RE.finditer(experience_text):
        start = int(m.group(1) + m.group(2))
        end_raw = m.group(3).lower()
        if end_raw in ("present", "current", "now", "today"):
            end = current_year
        elif re.search(r"(aujourd|en\s*cours|présent|actuel)", end_raw, re.IGNORECASE):
            end = current_year
        else:
            end = int(m.group(4) + m.group(5)) if m.group(4) else int(end_raw)

        if 1970 <= start <= current_year and start <= end <= current_year + 1:
            total += end - start

    return round(total, 1) if total > 0 else None


def _extract_keywords(doc) -> list[str]:
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and not token.is_space
        and token.pos_ in ("NOUN", "PROPN", "ADJ")
        and len(token.text) > 2
    ]
    return [word for word, _ in Counter(tokens).most_common(50)]


def _build_sections_from_normalized(cv: NormalizedCV) -> dict[str, str]:
    sections: dict[str, str] = {}
    if cv.header.name or cv.header.title:
        parts = [p for p in [cv.header.name, cv.header.title, cv.header.email, cv.header.phone, cv.header.location] if p]
        sections["header"] = "\n".join(parts)
    if cv.summary:
        sections["summary"] = cv.summary
    if cv.experience:
        exp_lines = []
        for e in cv.experience:
            line_parts = [p for p in [e.title, e.company, e.period] if p]
            exp_lines.append(" — ".join(line_parts))
            exp_lines.extend(e.bullets)
        sections["experience"] = "\n".join(exp_lines)
    if cv.education:
        edu_lines = [f"{e.degree} {e.school} {e.year or ''}".strip() for e in cv.education]
        sections["education"] = "\n".join(edu_lines)
    if cv.skills.flat():
        sections["skills"] = ", ".join(cv.skills.flat())
    if cv.projects:
        sections["projects"] = "\n".join(p.name for p in cv.projects)
    if cv.languages:
        sections["languages"] = ", ".join(cv.languages)
    return sections
