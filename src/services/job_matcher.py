import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from src.core import geo
from src.core.config import settings
from src.core.geo import REGION_CODES
from src.core.schemas import NormalizedCV, RankedJobMatch
from src.services.job_providers.base import SearchLocation
from src.services.job_providers.orchestrator import (
    STATUS_CACHED,
    STATUS_ERROR,
    STATUS_QUOTA,
    QueryOutcome,
)
from src.services.semantic_scorer import MATCH_SCORE_MIN, SemanticScorer
from src.services.title_expansion import (
    TitlePlan,
    _trim_title_for_query,  # noqa: F401 — re-exported (tests, benchmarks)
    split_titles,
)

logger = logging.getLogger(__name__)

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

# Equivalent titles (lot 5): "adaptive" sends them only to the sources that
# returned fewer than max_results offers for a primary title; "always" sends
# them to every source (kept to compare in the recette).
EXPANSION_ADAPTIVE = "adaptive"
EXPANSION_ALWAYS = "always"

# Jooble (opt-in, ~500 calls per key in all) only receives the first title.
_FIRST_TITLE_ONLY = {"jooble"}


@dataclass
class JobSearchResult:
    matches: list[RankedJobMatch]
    queries_used: list[str]
    location_used: Optional[str]    # label sent to the providers; None = whole of France
    radius_km: Optional[int] = None
    few_results: bool = False
    source_counts: dict[str, int] = field(default_factory=dict)
    duplicates_removed: int = 0
    # Lot 5 — per title, in plan order: new offers it brought after
    # deduplication, None when it was not sent (enough offers already).
    title_counts: list[tuple[str, Optional[int]]] = field(default_factory=list)
    provider_calls: dict[str, int] = field(default_factory=dict)  # requests actually sent
    cached_calls: int = 0
    error_calls: dict[str, int] = field(default_factory=dict)    # calls that failed, per source
    quota_skipped: list[str] = field(default_factory=list)       # sources over their quota
    expanded: bool = False                                        # equivalents were sent
    providers_ms: float = 0.0                                     # network phase duration


def _build_query(parsed_cv: NormalizedCV) -> str:
    """Base query: the title aimed for (header or typed by the user), never a
    past position; the first three skills when the CV states no title."""
    primary = _primary_titles(parsed_cv)
    return primary[0] if primary else ""


def _primary_titles(parsed_cv: NormalizedCV) -> list[str]:
    """Title(s) aimed for, split when it holds two; else the first 3 skills."""
    if parsed_cv.target_title:
        titles = split_titles(parsed_cv.target_title)
        if titles:
            return titles
    skills = " ".join(parsed_cv.skills_flat[:3]).strip()
    return [skills] if skills else []


def _build_queries(parsed_cv: NormalizedCV) -> list[str]:
    """Primary titles of the CV (1 or 2). No sector variant: ``NormalizedCV.sector``
    is read in the past positions ("AI Engineer transport" for a former
    transport manager). Equivalent titles come from a TitlePlan."""
    return _primary_titles(parsed_cv)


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


def _calls(titles: list[str], providers: list[str], first_title: str) -> list[tuple[str, str]]:
    return [
        (title, provider)
        for title in titles
        for provider in providers
        if provider not in _FIRST_TITLE_ONLY or title == first_title
    ]


def _short_sources(outcomes: list[QueryOutcome], max_results: int) -> list[str]:
    """Sources that answered a primary title with fewer offers than requested.

    A source in error or over its quota is not short: sending it more titles
    would only repeat the failure (or spend quota on a 503).
    """
    short: list[str] = []
    for o in outcomes:
        if o.answered and len(o.listings) < max_results and o.provider not in short:
            short.append(o.provider)
    return short


def find_matching_jobs(
    parsed_cv: NormalizedCV,
    job_search: Any,
    scorer: SemanticScorer,
    max_results: int = RESULTS_PER_QUERY,
    region: str | None = None,
    cv_embedding: Optional[np.ndarray] = None,
    active_providers: Optional[list[str]] = None,
    title_plan: Optional[TitlePlan] = None,
    expansion_mode: Optional[str] = None,
) -> JobSearchResult:
    """Search the sources with the titles of `title_plan` and rank the offers.

    Without a plan: the primary titles of the CV, no equivalent. Primary
    titles go to every active source (Jooble: the first one only). Equivalents
    go, in "adaptive" mode, only to the sources that returned fewer than
    `max_results` offers for a primary title; in "always" mode to all.
    """
    plan = title_plan if title_plan is not None else TitlePlan(primary=_primary_titles(parsed_cv))
    if not plan.primary:
        return JobSearchResult(matches=[], queries_used=[], location_used=None)
    mode = expansion_mode or settings.query_expansion_mode

    location, distance = _search_location(parsed_cv, region)
    providers = list(active_providers) if active_providers is not None else list(job_search.provider_names)
    first = plan.primary[0]

    def run(calls: list[tuple[str, str]]) -> list[QueryOutcome]:
        if not calls:
            return []
        return job_search.search_many(calls, location=location, distance=distance, max_results=max_results)

    t_net = time.perf_counter()
    expandable = [p for p in providers if p not in _FIRST_TITLE_ONLY]
    if mode == EXPANSION_ALWAYS:
        outcomes = run(_calls(plan.all, providers, first))
        targets = expandable if plan.equivalents else []
    else:
        outcomes = run(_calls(plan.primary, providers, first))
        targets = [p for p in _short_sources(outcomes, max_results) if p in expandable]
        if plan.equivalents and targets:
            outcomes += run(_calls(plan.equivalents, targets, first))
    providers_ms = (time.perf_counter() - t_net) * 1000
    expanded = bool(plan.equivalents and targets)

    # Merge in plan order (title, then source), whatever order the calls ended in.
    by_call = {(o.query, o.provider): o for o in outcomes}
    seen_urls: set[str] = set()
    all_listings = []
    title_counts: list[tuple[str, Optional[int]]] = []
    total_listings_seen = 0
    for title in plan.all:
        sent = [by_call[(title, p)] for p in providers if (title, p) in by_call]
        if not sent:
            title_counts.append((title, None))
            continue
        new = 0
        for outcome in sent:
            total_listings_seen += len(outcome.listings)
            for listing in outcome.listings:
                if listing.url not in seen_urls:
                    seen_urls.add(listing.url)
                    all_listings.append(listing)
                    new += 1
        title_counts.append((title, new))
    duplicates_removed = total_listings_seen - len(all_listings)
    queries_used = [t for t, n in title_counts if n is not None]
    provider_calls = dict(Counter(o.provider for o in outcomes if o.status not in (STATUS_CACHED, STATUS_QUOTA)))
    cached_calls = sum(o.status == STATUS_CACHED for o in outcomes)
    error_calls = dict(Counter(o.provider for o in outcomes if o.status == STATUS_ERROR))
    quota_skipped = sorted({o.provider for o in outcomes if o.status == STATUS_QUOTA})

    # Numbers only: never a title, a location or an offer (RGPD recette 2026-12-08).
    logger.info(
        "job_matcher | providers: mode=%s titles=%d+%d sent=%d expanded=%s calls=%s "
        "errors=%s cached=%d quota_skipped=%s in %.0f ms",
        mode, len(plan.primary), len(plan.equivalents), len(queries_used), expanded,
        provider_calls, error_calls, cached_calls, quota_skipped, providers_ms,
    )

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
        queries_used=queries_used,
        location_used=location.label if location else None,
        radius_km=distance,
        few_results=few_results,
        source_counts=source_counts,
        duplicates_removed=duplicates_removed,
        title_counts=title_counts,
        provider_calls=provider_calls,
        cached_calls=cached_calls,
        error_calls=error_calls,
        quota_skipped=quota_skipped,
        expanded=expanded,
        providers_ms=providers_ms,
    )
