import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from src.core.schemas import JobListing
from src.core.text_norm import fold
from src.services.job_providers.base import (
    JobProvider,
    LocationArg,
    ProviderError,
    QuotaExhausted,
    describe_http_error,
)

logger = logging.getLogger(__name__)

# Same titles, same location within the hour: answered from memory, no call
# (Adzuna Trial Access: 1 500 calls a month).
CACHE_TTL_SECONDS = 3600
CACHE_MAX_ENTRIES = 512
# Parallel calls for one search: 4 titles × 2 sources at most (+ Jooble).
MAX_PARALLEL_CALLS = 4

# QueryOutcome.status values
STATUS_OK = "ok"            # the source answered (possibly with no offer)
STATUS_CACHED = "cached"    # same call within the hour: no request sent
STATUS_ERROR = "error"      # HTTP error, missing credentials, unknown source
STATUS_QUOTA = "quota"      # local call quota reached: no request sent


@dataclass
class QueryOutcome:
    query: str
    provider: str
    listings: list[JobListing] = field(default_factory=list)
    status: str = STATUS_OK

    @property
    def answered(self) -> bool:
        return self.status in (STATUS_OK, STATUS_CACHED)


class ResultCache:
    """In-memory TTL cache of provider answers, keyed by a SHA-256 digest.

    The key (source, title, location, radius, size) is hashed: the cache keeps
    no title or location in clear, only public offers. Process memory only,
    lost on restart.
    """

    def __init__(self, ttl: float = CACHE_TTL_SECONDS, max_entries: int = CACHE_MAX_ENTRIES,
                 clock=time.monotonic) -> None:
        self._ttl = ttl
        self._max = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._data: dict[str, tuple[float, list[JobListing]]] = {}

    @staticmethod
    def key(provider: str, query: str, location: LocationArg, distance: Optional[int],
            max_results: int) -> str:
        loc = repr(location) if location is not None else ""
        raw = "\x1f".join((provider, " ".join(fold(query).split()), loc, str(distance), str(max_results)))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[list[JobListing]]:
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            if hit[0] <= self._clock():
                del self._data[key]
                return None
            return list(hit[1])

    def put(self, key: str, listings: list[JobListing]) -> None:
        with self._lock:
            now = self._clock()
            if len(self._data) >= self._max:
                for k in [k for k, (exp, _) in self._data.items() if exp <= now]:
                    del self._data[k]
                while len(self._data) >= self._max:  # oldest insertion first
                    del self._data[next(iter(self._data))]
            self._data[key] = (now + self._ttl, list(listings))

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class JobSearchOrchestrator:
    """Fans a search out across multiple JobProvider sources and merges results."""

    def __init__(self, providers: list[JobProvider], cache: Optional[ResultCache] = None) -> None:
        self.providers = providers
        self.cache = cache if cache is not None else ResultCache()

    @property
    def provider_names(self) -> list[str]:
        return [provider.name for provider in self.providers]

    def check_all_availability(self) -> dict[str, tuple[bool, float]]:
        if not self.providers:
            return {}

        results: dict[str, tuple[bool, float]] = {}
        with ThreadPoolExecutor(max_workers=len(self.providers)) as executor:
            futures = {
                executor.submit(provider.check_availability): provider
                for provider in self.providers
            }
            for future, provider in futures.items():
                try:
                    results[provider.name] = future.result()
                except Exception as exc:  # noqa: BLE001 — provider failures must not crash the check
                    logger.warning(
                        "Availability check failed for %s: %s", provider.name, describe_http_error(exc)
                    )
                    results[provider.name] = (False, 0.0)
        return results

    def search(
        self,
        query: str,
        location: LocationArg = None,
        active_providers: list[str] | None = None,
        max_results: int = 20,
        distance: int | None = None,
    ) -> list[JobListing]:
        if active_providers is None:
            active_providers = [provider.name for provider in self.providers]

        seen_urls: set[str] = set()
        all_listings: list[JobListing] = []

        for provider in self.providers:
            if provider.name not in active_providers:
                continue
            try:
                listings = provider.search(
                    query=query, location=location, max_results=max_results, distance=distance
                )
            except Exception as exc:  # noqa: BLE001 — one provider's failure must not break the rest
                logger.warning(
                    "Provider %s search failed: %s", provider.name, describe_http_error(exc)
                )
                continue

            for listing in listings:
                if listing.url not in seen_urls:
                    seen_urls.add(listing.url)
                    all_listings.append(listing)

        return all_listings

    # ── several (title, source) calls at once ──────────────────────────────

    def search_many(
        self,
        calls: list[tuple[str, str]],
        location: LocationArg = None,
        distance: int | None = None,
        max_results: int = 20,
    ) -> list[QueryOutcome]:
        """One outcome per (query, provider name) call, in the order given.

        Calls run in parallel (MAX_PARALLEL_CALLS); an answer already given
        within the hour comes from the cache, without a request. A failing
        source never breaks the others: its outcome says why (status).
        """
        by_name = {provider.name: provider for provider in self.providers}
        outcomes: list[Optional[QueryOutcome]] = [None] * len(calls)
        pending: list[tuple[int, JobProvider, str, str]] = []
        for i, (query, name) in enumerate(calls):
            provider = by_name.get(name)
            if provider is None:
                outcomes[i] = QueryOutcome(query, name, status=STATUS_ERROR)
                continue
            key = ResultCache.key(name, query, location, distance, max_results)
            cached = self.cache.get(key)
            if cached is not None:
                outcomes[i] = QueryOutcome(query, name, cached, STATUS_CACHED)
            else:
                pending.append((i, provider, query, key))

        if pending:
            with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_CALLS, len(pending))) as executor:
                futures = [
                    (i, executor.submit(self._fetch, provider, query, key, location, distance, max_results))
                    for i, provider, query, key in pending
                ]
                for i, future in futures:
                    outcomes[i] = future.result()
        return [o for o in outcomes if o is not None]

    def _fetch(self, provider, query, key, location, distance, max_results) -> QueryOutcome:
        # A source without fetch() (legacy stand-in) cannot tell an error from
        # an empty answer: its search() result is taken as is.
        fetch = getattr(provider, "fetch", None) or provider.search
        try:
            listings = fetch(
                query=query, location=location, max_results=max_results, distance=distance
            )
        except QuotaExhausted:
            return QueryOutcome(query, provider.name, status=STATUS_QUOTA)
        except ProviderError:  # already logged by the provider (status code only)
            return QueryOutcome(query, provider.name, status=STATUS_ERROR)
        except Exception as exc:  # noqa: BLE001 — one provider's failure must not break the rest
            logger.warning("Provider %s search failed: %s", provider.name, describe_http_error(exc))
            return QueryOutcome(query, provider.name, status=STATUS_ERROR)
        self.cache.put(key, listings)
        return QueryOutcome(query, provider.name, listings, STATUS_OK)
