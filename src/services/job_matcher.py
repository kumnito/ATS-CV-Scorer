import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from src.core import geo
from src.core.geo import REGION_CODES
from src.core.lexicons import JOB_TITLE_RE, JOB_TITLE_SYNONYMS
from src.core.schemas import NormalizedCV, RankedJobMatch
from src.services.job_providers.base import SearchLocation
from src.services.semantic_scorer import MATCH_SCORE_MIN, SemanticScorer

logger = logging.getLogger(__name__)

# Seniority qualifiers narrow Adzuna's `what` search too aggressively
# (e.g. "ML Engineer Junior" returns 0 results where "ML Engineer" returns many).
# Stripped only from the *search query* — NormalizedCV.job_title keeps the full title.
_SENIORITY_RE = re.compile(
    r"\b(junior|senior|lead|principal|staff|intern|associate)\b", re.IGNORECASE
)

# The 13 metropolitan French regions, offered as a manual choice that takes
# priority over the CV location (validated list: geo.REGION_CODES).
FRANCE_REGIONS: list[str] = list(REGION_CODES)

# Search radius (km) around the commune (or postal code) of the CV — keeps
# results relevant to where the candidate actually lives rather than
# scattered nationwide. A department alone is searched as a whole.
_CV_LOCATION_RADIUS_KM = 30

# Offers requested from each source for each query. Adzuna caps a page at 50,
# France Travail a range at 150; the cost is the encoding time of score_many,
# not the API quotas (one call per source and query whatever the size).
# Measured with benchmarks/measure_pagination.py.
RESULTS_PER_QUERY = 30

# Offers scoring below this threshold are considered low-quality matches
# (calibration: see semantic_scorer.MATCH_SCORE_MIN).
_MIN_SCORE_THRESHOLD = MATCH_SCORE_MIN

# If fewer than this many offers pass the threshold, signal the UI to show
# a "few results" warning inviting the user to broaden their search.
_FEW_RESULTS_THRESHOLD = 3


@dataclass
class JobSearchResult:
    matches: list[RankedJobMatch]
    queries_used: list[str]
    location_used: Optional[str]    # label sent to the providers; None = whole of France
    radius_km: Optional[int] = None
    few_results: bool = False
    source_counts: dict[str, int] = field(default_factory=dict)
    duplicates_removed: int = 0


def _trim_title_for_query(title: str) -> str:
    """Drop trailing company name from a job title string.

    Keeps words up to the last job-title keyword + 2 following words, which
    covers most patterns like "Conseiller de vente Sandro" → "Conseiller de
    vente" or "ML Engineer ACME Corp" → "ML Engineer ACME" (acceptable).
    Falls back to the full title if no keyword is found.
    """
    words = title.split()
    last_kw = max(
        (i for i, w in enumerate(words) if JOB_TITLE_RE.search(w)),
        default=len(words) - 1,
    )
    return " ".join(words[: last_kw + 3])


def _build_query(parsed_cv: NormalizedCV) -> str:
    """Base query: the title aimed for (header or typed by the user), never a
    past position; the first three skills when the CV states no title."""
    if parsed_cv.target_title:
        cleaned = _SENIORITY_RE.sub("", parsed_cv.target_title)
        cleaned = _trim_title_for_query(re.sub(r"\s+", " ", cleaned).strip())
        if cleaned:
            return cleaned
    return " ".join(parsed_cv.skills_flat[:3])


def _find_synonym_queries(title: str) -> list[str]:
    """Return up to 2 alternative queries from JOB_TITLE_SYNONYMS for the given title."""
    title_lower = title.lower()
    for canonical, synonyms in JOB_TITLE_SYNONYMS.items():
        if canonical in title_lower or any(s in title_lower for s in synonyms):
            return [t for t in [canonical] + synonyms if t.lower() not in title_lower][:2]
    return []


def _build_queries(parsed_cv: NormalizedCV) -> list[str]:
    """1–2 queries: the base title and a synonym of it.

    No sector variant: ``NormalizedCV.sector`` is read in the past positions
    ("AI Engineer transport" for a former transport manager).
    """
    base = _build_query(parsed_cv)
    if not base:
        return []

    queries = [base]
    if parsed_cv.target_title:
        alts = _find_synonym_queries(parsed_cv.target_title)
        if alts and alts[0] not in queries:
            queries.append(alts[0])
    return queries


def _search_location(
    parsed_cv: NormalizedCV, region: Optional[str]
) -> tuple[Optional[SearchLocation], Optional[int]]:
    """(location, radius) sent to the providers; (None, None) = whole of France.

    The region chosen by the user always takes priority. The CV location is
    validated again here, where it leaves for the providers: only a real
    postal code, department or commune, never a value matching the name.
    """
    if region:
        return SearchLocation.from_region(region), None
    place = geo.validate(
        parsed_cv.location,
        parsed_cv.postal_code,
        parsed_cv.department,
        person_name=parsed_cv.header.name,
    )
    if place is None:
        return None, None
    radius = _CV_LOCATION_RADIUS_KM if (place.insee_code or place.postal_code) else None
    return SearchLocation.from_validated(place), radius


def find_matching_jobs(
    parsed_cv: NormalizedCV,
    job_search: Any,
    scorer: SemanticScorer,
    max_results: int = RESULTS_PER_QUERY,
    region: str | None = None,
    cv_embedding: Optional[np.ndarray] = None,
    active_providers: Optional[list[str]] = None,
) -> JobSearchResult:
    queries = _build_queries(parsed_cv)
    if not queries:
        return JobSearchResult(matches=[], queries_used=[], location_used=None)

    location, distance = _search_location(parsed_cv, region)

    # Run each query and collect unique listings by URL
    seen_urls: set[str] = set()
    all_listings = []

    total_listings_seen = 0
    for query in queries:
        listings = job_search.search(
            query=query,
            location=location,
            distance=distance,
            max_results=max_results,
            active_providers=active_providers,
        )
        total_listings_seen += len(listings)
        for listing in listings:
            if listing.url not in seen_urls:
                seen_urls.add(listing.url)
                all_listings.append(listing)
    duplicates_removed = total_listings_seen - len(all_listings)

    # Score all unique listings in a single batch encoding pass
    if cv_embedding is None:
        cv_embedding = scorer.encode_cv(parsed_cv.raw_text)
    t0 = time.perf_counter()
    scoring_results = scorer.score_many(
        parsed_cv,
        [listing.description for listing in all_listings],
        cv_embedding=cv_embedding,
        company_names=[listing.company for listing in all_listings],
    )
    # Offers are encoded by 254-token chunks since lot 3: track the real cost
    # on the Space (cpu-basic) from its logs.
    logger.info(
        "job_matcher | score_many: %d offers (%d chars) in %.0f ms",
        len(all_listings),
        sum(len(listing.description) for listing in all_listings),
        (time.perf_counter() - t0) * 1000,
    )
    scored = [
        RankedJobMatch(job=listing, scoring_result=result)
        for listing, result in zip(all_listings, scoring_results)
    ]
    scored.sort(key=lambda m: m.scoring_result.overall_score, reverse=True)

    # Filter by minimum quality threshold — return all as fallback if none pass
    filtered = [m for m in scored if m.scoring_result.overall_score >= _MIN_SCORE_THRESHOLD]
    few_results = bool(scored) and len(filtered) < _FEW_RESULTS_THRESHOLD

    final_matches = filtered if filtered else scored
    source_counts = dict(Counter(m.job.source for m in final_matches))

    return JobSearchResult(
        matches=final_matches,
        queries_used=queries,
        location_used=location.label if location else None,
        radius_km=distance,
        few_results=few_results,
        source_counts=source_counts,
        duplicates_removed=duplicates_removed,
    )
