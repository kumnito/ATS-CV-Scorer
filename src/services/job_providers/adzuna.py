import logging
from typing import Optional

import httpx

from src.core.call_quota import CallQuota
from src.core.schemas import JobListing
from src.services.job_providers.base import (
    JobProvider,
    LocationArg,
    ProviderError,
    QuotaExhausted,
    SearchLocation,
    describe_http_error,
)

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
# Adzuna returns at most 50 results per page, whatever results_per_page asks
# (measured 2026-12-08: 100 requested, 50 returned).
MAX_RESULTS_PER_PAGE = 50


class AdzunaProvider(JobProvider):
    name = "adzuna"
    color = "#6366f1"

    def __init__(
        self,
        app_id: str = "",
        app_key: str = "",
        country: str = "fr",
        client: httpx.Client | None = None,
        quota: CallQuota | None = None,
    ) -> None:
        self.app_id = app_id
        self.app_key = app_key
        self.country = country
        self._client = client or httpx.Client(timeout=15.0)
        # Trial Access: 1 500 calls a month (src/core/call_quota.py). None = no
        # local limit (tests, benchmarks that count their own calls).
        self.quota = quota

    def check_availability(self) -> tuple[bool, float]:
        """Configured and within quota. No request: each one counts against the
        monthly quota, and this check ran on every page load (lot 5). A real
        failure shows up in the search itself (logged status code)."""
        if not self.app_id or not self.app_key:
            return False, 0.0
        if self.quota is not None and self.quota.is_exhausted():
            return False, 0.0
        return True, 0.0

    def fetch(
        self,
        query: str,
        location: LocationArg = None,
        max_results: int = 20,
        distance: Optional[int] = None,
    ) -> list[JobListing]:
        if not self.app_id or not self.app_key:
            logger.warning("Adzuna credentials missing — skipping job search.")
            raise ProviderError("adzuna: credentials missing")
        if not query.strip():
            return []
        # Counted before the request, never given back: a failed call may
        # still count on Adzuna's side.
        if self.quota is not None and not self.quota.check_and_increment():
            logger.warning("Adzuna call quota reached — source skipped.")
            raise QuotaExhausted("adzuna")

        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": query,
            "results_per_page": max(1, min(max_results, MAX_RESULTS_PER_PAGE)),
            "content-type": "application/json",
        }
        place = SearchLocation.coerce(location)
        if place:
            params["where"] = place.label
            if distance is not None:
                params["distance"] = distance

        url = f"{_BASE_URL}/{self.country}/search/1"

        try:
            response = self._client.get(url, params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning(
                "Adzuna search failed (query of %d chars): %s", len(query), describe_http_error(exc)
            )
            raise ProviderError("adzuna") from exc

        results = response.json().get("results", [])
        return [_to_job_listing(item) for item in results]


def _to_job_listing(item: dict) -> JobListing:
    company = item.get("company") or {}
    location = item.get("location") or {}
    return JobListing(
        title=item.get("title", "").strip(),
        company=company.get("display_name", "").strip(),
        location=location.get("display_name", "").strip(),
        description=item.get("description", "").strip(),
        url=item.get("redirect_url", ""),
        salary_min=item.get("salary_min"),
        salary_max=item.get("salary_max"),
        contract_type=item.get("contract_type"),
        contract_time=item.get("contract_time"),
        source=AdzunaProvider.name,
        source_color=AdzunaProvider.color,
    )
