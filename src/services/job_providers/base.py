from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

import httpx

from src.core import geo
from src.core.schemas import JobListing


@dataclass(frozen=True)
class SearchLocation:
    """Where to search: built only from a validated location or a listed region.

    ``label`` is the free text Adzuna and Jooble geocode ("59170 Croix",
    "Nord", "Hauts-de-France"); France Travail takes codes instead: the INSEE
    commune (with a radius), else the department, else the region.
    """

    label: str
    department: Optional[str] = None
    insee_code: Optional[str] = None
    region_code: Optional[str] = None

    @classmethod
    def from_validated(cls, place: geo.ValidatedLocation) -> "SearchLocation":
        return cls(label=place.label, department=place.department, insee_code=place.insee_code)

    @classmethod
    def from_region(cls, region: Optional[str]) -> Optional["SearchLocation"]:
        code = geo.REGION_CODES.get(region or "")
        return cls(label=region, region_code=code) if code else None

    @classmethod
    def coerce(cls, value: Union["SearchLocation", str, None]) -> Optional["SearchLocation"]:
        """A SearchLocation as is; a string only if it is a listed region or a
        validated French location ("59170 Croix", "Croix (59)", "Paris"),
        else None: the providers then search the whole of France."""
        if value is None or isinstance(value, SearchLocation):
            return value
        text = value.strip()
        place = (
            geo.find_in_text(text)
            or geo.validate(city=text)
            or (geo.validate(postal_code=text) if text.isdigit() else None)
        )
        return cls.from_region(text) or (cls.from_validated(place) if place else None)


LocationArg = Union[SearchLocation, str, None]


def describe_http_error(exc: Exception) -> str:
    """Loggable summary of a provider error: status code or exception type only.

    ``str(exc)`` of an httpx error carries the full request URL, hence the
    query (built from the CV's job title), the location, and the API keys
    passed in the URL (Adzuna ``app_key``, Jooble key in the path): never log it.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


class ProviderError(Exception):
    """A source could not answer (HTTP error, missing credentials, no token).

    Already logged by the provider (status code only); distinct from an empty
    answer, which is a valid result.
    """


class QuotaExhausted(ProviderError):
    """The local call quota of the source is reached: no request was sent."""


class JobProvider(ABC):
    """Common interface for job-listing sources (Adzuna, Jooble, France Travail, ...)."""

    name: str
    color: str

    @abstractmethod
    def check_availability(self) -> tuple[bool, float]:
        """Return (available, latency_ms)."""
        ...

    @abstractmethod
    def fetch(
        self,
        query: str,
        location: LocationArg = None,
        max_results: int = 20,
        distance: Optional[int] = None,
    ) -> list[JobListing]:
        """Offers for `query`; raises ProviderError when the source cannot answer."""
        ...

    def search(
        self,
        query: str,
        location: LocationArg = None,
        max_results: int = 20,
        distance: Optional[int] = None,
    ) -> list[JobListing]:
        """Like fetch, but an unavailable source gives an empty list."""
        try:
            return self.fetch(query, location=location, max_results=max_results, distance=distance)
        except ProviderError:
            return []
