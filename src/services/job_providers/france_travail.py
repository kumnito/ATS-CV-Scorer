import logging
import re
import time
from typing import Optional

import httpx

from src.core.schemas import JobListing
from src.services.job_providers.base import (
    JobProvider,
    LocationArg,
    ProviderError,
    SearchLocation,
    describe_http_error,
)
from src.services.job_providers.oauth2_token_manager import OAuth2TokenManager

logger = logging.getLogger(__name__)

_TOKEN_URL = "https://entreprise.francetravail.fr/connexion/oauth2/access_token?realm=/partenaire"
_SEARCH_URL = "https://api.francetravail.io/partenaire/offresdemploi/v2/offres/search"
_SCOPE = "api_offresdemploiv2 o2dsoffre"

_SEARCH_RADIUS_KM = 30
# The API refuses a range wider than 150 results ("0-149"; "0-150" → HTTP 400,
# measured 2026-12-08). 206 = partial content (more results exist), 204 = none.
MAX_RANGE = 150

_SALARY_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


class FranceTravailProvider(JobProvider):
    name = "france_travail"
    color = "#2563eb"

    def __init__(
        self,
        client_id: str = "",
        client_secret: str = "",
        client: httpx.Client | None = None,
        token_manager: OAuth2TokenManager | None = None,
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self._client = client or httpx.Client(timeout=15.0)
        self._token_manager = token_manager or OAuth2TokenManager(
            client_id=client_id,
            client_secret=client_secret,
            token_url=_TOKEN_URL,
            scope=_SCOPE,
            client=self._client,
        )

    def check_availability(self) -> tuple[bool, float]:
        if not self.client_id or not self.client_secret:
            return False, 0.0

        start = time.monotonic()
        token = self._token_manager.refresh()
        latency_ms = (time.monotonic() - start) * 1000

        if token is None:
            return False, 0.0
        return True, latency_ms

    def fetch(
        self,
        query: str,
        location: LocationArg = None,
        max_results: int = 20,
        distance: Optional[int] = None,
    ) -> list[JobListing]:
        if not self.client_id or not self.client_secret:
            logger.warning("France Travail credentials missing — skipping job search.")
            raise ProviderError("france_travail: credentials missing")
        if not query.strip():
            return []

        token = self._token_manager.get_token()
        if token is None:
            logger.warning("France Travail: unable to obtain an OAuth2 token — skipping job search.")
            raise ProviderError("france_travail: no token")

        size = max(1, min(max_results, MAX_RANGE))
        params: dict = {"motsCles": query, "range": f"0-{size - 1}"}
        params.update(_location_params(SearchLocation.coerce(location), distance))

        try:
            response = self._client.get(
                _SEARCH_URL,
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                logger.warning(
                    "France Travail quota exceeded (query of %d chars): %s",
                    len(query),
                    describe_http_error(exc),
                )
            else:
                logger.warning(
                    "France Travail search failed (query of %d chars): %s",
                    len(query),
                    describe_http_error(exc),
                )
            raise ProviderError("france_travail") from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "France Travail search failed (query of %d chars): %s",
                len(query),
                describe_http_error(exc),
            )
            raise ProviderError("france_travail") from exc

        if response.status_code == 204:  # no offer matches: not an error
            return []
        results = response.json().get("resultats", [])
        return [_to_job_listing(item) for item in results[:max_results]]


def _location_params(place: Optional[SearchLocation], distance: Optional[int]) -> dict:
    """France Travail location filter: the INSEE commune with a radius (km),
    else the department, else the region; nothing (whole of France) without a
    validated location."""
    if place is None:
        return {}
    if place.insee_code:
        return {
            "commune": place.insee_code,
            "distance": distance if distance is not None else _SEARCH_RADIUS_KM,
        }
    if place.department:
        return {"departement": place.department}
    if place.region_code:
        return {"region": place.region_code}
    return {}


def _parse_salary_min(salary: str) -> Optional[float]:
    if not salary:
        return None
    match = _SALARY_NUMBER_RE.search(salary)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", "."))
    except ValueError:
        return None


def _to_job_listing(item: dict) -> JobListing:
    entreprise = item.get("entreprise") or {}
    lieu = item.get("lieuTravail") or {}
    origine = item.get("origineOffre") or {}
    salaire = item.get("salaire") or {}

    company = (entreprise.get("nom") or "").strip() or "Non précisé"

    return JobListing(
        title=(item.get("intitule") or "").strip(),
        company=company,
        location=(lieu.get("libelle") or "").strip(),
        description=(item.get("description") or "").strip(),
        url=origine.get("urlOrigine", ""),
        salary_min=_parse_salary_min(salaire.get("libelle", "")),
        source=FranceTravailProvider.name,
        source_color=FranceTravailProvider.color,
    )
