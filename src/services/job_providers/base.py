from abc import ABC, abstractmethod
from typing import Optional

import httpx

from src.core.schemas import JobListing


def describe_http_error(exc: Exception) -> str:
    """Loggable summary of a provider error: status code or exception type only.

    ``str(exc)`` of an httpx error carries the full request URL, hence the
    query (built from the CV's job title), the location, and the API keys
    passed in the URL (Adzuna ``app_key``, Jooble key in the path): never log it.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


class JobProvider(ABC):
    """Common interface for job-listing sources (Adzuna, Jooble, France Travail, ...)."""

    name: str
    color: str

    @abstractmethod
    def check_availability(self) -> tuple[bool, float]:
        """Return (available, latency_ms)."""
        ...

    @abstractmethod
    def search(
        self,
        query: str,
        location: Optional[str] = None,
        max_results: int = 20,
        distance: Optional[int] = None,
    ) -> list[JobListing]:
        ...
