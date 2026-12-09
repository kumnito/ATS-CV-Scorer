import httpx

from src.core.config import Settings
from src.core.schemas import JobListing
from src.services.job_providers.adzuna import AdzunaProvider
from src.services.job_providers.base import SearchLocation
from src.services.job_providers.defaults import default_active_providers
from src.services.job_providers.france_travail import (
    FranceTravailProvider,
    _location_params,
    _parse_salary_min as _ft_parse_salary_min,
)
from src.services.job_providers.jooble import JoobleProvider, _parse_salary_min
from src.services.job_providers.oauth2_token_manager import OAuth2TokenManager
from src.services.job_providers.orchestrator import JobSearchOrchestrator

_SAMPLE_PAYLOAD = {
    "results": [
        {
            "title": "ML Engineer",
            "company": {"display_name": "Acme Corp"},
            "location": {"display_name": "Paris, Ile-de-France"},
            "description": "Build and ship ML models in production.",
            "redirect_url": "https://www.adzuna.fr/details/123",
            "salary_min": 40000.0,
            "salary_max": 60000.0,
            "contract_type": "permanent",
        }
    ]
}


def _client_with_payload(payload: dict, status_code: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_adzuna_provider_search_tags_source():
    provider = AdzunaProvider(
        app_id="id", app_key="key", client=_client_with_payload(_SAMPLE_PAYLOAD)
    )

    listings = provider.search(query="ML Engineer", location="Paris")

    assert len(listings) == 1
    assert listings[0].source == "adzuna"
    assert listings[0].source_color == "#6366f1"


def test_adzuna_provider_check_availability_without_credentials():
    provider = AdzunaProvider(client=_client_with_payload(_SAMPLE_PAYLOAD))

    available, latency_ms = provider.check_availability()

    assert available is False
    assert latency_ms == 0.0


def test_adzuna_provider_check_availability_success():
    provider = AdzunaProvider(
        app_id="id", app_key="key", client=_client_with_payload(_SAMPLE_PAYLOAD)
    )

    available, latency_ms = provider.check_availability()

    assert available is True
    assert latency_ms >= 0.0


def _counting_client(payload: dict, status_code: int = 200):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status_code, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def _quota(tmp_path, daily=2, monthly=100):
    from src.core.call_quota import CallQuota

    return CallQuota(daily, monthly, tmp_path / "adzuna_quota.json")


def test_adzuna_check_availability_sends_no_request(tmp_path):
    # Each Adzuna call counts against the monthly quota, and the check ran on
    # every page load (lot 5): configured + within quota, no request.
    client, calls = _counting_client(_SAMPLE_PAYLOAD)
    provider = AdzunaProvider(app_id="id", app_key="key", client=client, quota=_quota(tmp_path))

    assert provider.check_availability() == (True, 0.0)
    assert calls == []


def test_adzuna_check_availability_false_when_quota_exhausted(tmp_path):
    quota = _quota(tmp_path, daily=1)
    quota.check_and_increment()
    provider = AdzunaProvider(app_id="id", app_key="key", quota=quota)

    assert provider.check_availability() == (False, 0.0)


def test_adzuna_quota_reached_skips_the_request(tmp_path, caplog):
    from src.services.job_providers.base import QuotaExhausted

    client, calls = _counting_client(_SAMPLE_PAYLOAD)
    provider = AdzunaProvider(app_id="id", app_key="key", client=client, quota=_quota(tmp_path, daily=1))

    assert len(provider.fetch(query="ML Engineer")) == 1
    with caplog.at_level("WARNING"):
        try:
            provider.fetch(query="ML Engineer")
            raise AssertionError("QuotaExhausted expected")
        except QuotaExhausted:
            pass
    assert len(calls) == 1
    assert "quota" in caplog.text.lower()
    # search() keeps its contract: no error, no offer.
    assert provider.search(query="ML Engineer") == []


def test_adzuna_failed_call_still_counts_against_the_quota(tmp_path):
    # A 503 may count on Adzuna's side: never given back.
    client, _ = _counting_client({}, status_code=503)
    quota = _quota(tmp_path, daily=5)
    provider = AdzunaProvider(app_id="id", app_key="key", client=client, quota=quota)

    assert provider.search(query="ML Engineer") == []
    assert quota.remaining()[0] == 4


def test_provider_fetch_raises_on_http_error_search_returns_empty():
    from src.services.job_providers.base import ProviderError

    provider = AdzunaProvider(app_id="id", app_key="key", client=_client_with_payload({}, status_code=503))
    try:
        provider.fetch(query="ML Engineer")
        raise AssertionError("ProviderError expected")
    except ProviderError:
        pass
    assert provider.search(query="ML Engineer") == []


_JOOBLE_PAYLOAD = {
    "totalCount": 1,
    "jobs": [
        {
            "title": "ML Engineer",
            "location": "Paris, France",
            "snippet": "Build and ship ML models in production.",
            "salary": "45000 - 60000 EUR",
            "company": "Acme Corp",
            "link": "https://jooble.org/jdp/123",
            "type": "Full-time",
        }
    ],
}


def _client_with_post_payload(payload: dict, status_code: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_jooble_provider_search_maps_jobs_to_job_listings():
    provider = JoobleProvider(api_key="key", client=_client_with_post_payload(_JOOBLE_PAYLOAD))

    listings = provider.search(query="ML Engineer", location="Paris")

    assert len(listings) == 1
    listing = listings[0]
    assert listing.title == "ML Engineer"
    assert listing.company == "Acme Corp"
    assert listing.location == "Paris, France"
    assert listing.description == "Build and ship ML models in production."
    assert listing.url == "https://jooble.org/jdp/123"
    assert listing.salary_min == 45000.0
    assert listing.source == "jooble"
    assert listing.source_color == "#10b981"


def test_jooble_provider_search_returns_empty_list_without_api_key():
    provider = JoobleProvider(client=_client_with_post_payload(_JOOBLE_PAYLOAD))

    assert provider.search(query="ML Engineer") == []


def test_jooble_provider_search_returns_empty_list_without_query():
    provider = JoobleProvider(api_key="key", client=_client_with_post_payload(_JOOBLE_PAYLOAD))

    assert provider.search(query="   ") == []


def test_jooble_provider_search_returns_empty_list_on_http_error():
    provider = JoobleProvider(api_key="key", client=_client_with_post_payload({}, status_code=500))

    assert provider.search(query="ML Engineer") == []


def test_jooble_provider_check_availability_reflects_api_key_presence():
    assert JoobleProvider(api_key="key").check_availability() == (True, 0.0)
    assert JoobleProvider(api_key="").check_availability() == (False, 0.0)


def test_parse_salary_min_extracts_first_number():
    assert _parse_salary_min("45000 - 60000 EUR") == 45000.0
    assert _parse_salary_min("") is None
    assert _parse_salary_min("Negotiable") is None


class _FakeProvider:
    """Minimal JobProvider stand-in for orchestrator tests."""

    def __init__(self, name: str, listings: list[JobListing], available: tuple[bool, float] = (True, 1.0)):
        self.name = name
        self.color = "#000000"
        self._listings = listings
        self._available = available

    def check_availability(self) -> tuple[bool, float]:
        return self._available

    def search(
        self, query: str, location: str | None = None, max_results: int = 20, distance: int | None = None
    ) -> list[JobListing]:
        return self._listings


def _listing(url: str, source: str) -> JobListing:
    return JobListing(
        title="ML Engineer",
        company="Acme",
        location="Paris",
        description="desc",
        url=url,
        source=source,
    )


def test_orchestrator_check_all_availability():
    providers = [
        _FakeProvider("alpha", [], available=(True, 5.0)),
        _FakeProvider("beta", [], available=(False, 0.0)),
    ]
    orchestrator = JobSearchOrchestrator(providers)

    results = orchestrator.check_all_availability()

    assert results["alpha"] == (True, 5.0)
    assert results["beta"] == (False, 0.0)


def test_orchestrator_search_merges_and_dedupes_by_url():
    shared_url = "https://example.com/job/1"
    providers = [
        _FakeProvider("alpha", [_listing(shared_url, "alpha"), _listing("https://example.com/job/2", "alpha")]),
        _FakeProvider("beta", [_listing(shared_url, "beta")]),
    ]
    orchestrator = JobSearchOrchestrator(providers)

    results = orchestrator.search(query="ML Engineer", location="Paris", active_providers=["alpha", "beta"])

    urls = [r.url for r in results]
    assert urls == ["https://example.com/job/1", "https://example.com/job/2"]


def test_orchestrator_search_skips_inactive_providers():
    providers = [_FakeProvider("alpha", [_listing("https://example.com/job/1", "alpha")])]
    orchestrator = JobSearchOrchestrator(providers)

    results = orchestrator.search(query="ML Engineer", location="Paris", active_providers=["beta"])

    assert results == []


def test_orchestrator_search_handles_provider_failure_gracefully():
    class _BrokenProvider(_FakeProvider):
        def search(self, query, location=None, max_results=20, distance=None):
            raise RuntimeError("boom")

    providers = [
        _BrokenProvider("broken", []),
        _FakeProvider("alpha", [_listing("https://example.com/job/1", "alpha")]),
    ]
    orchestrator = JobSearchOrchestrator(providers)

    results = orchestrator.search(query="ML Engineer", location="Paris", active_providers=["broken", "alpha"])

    assert len(results) == 1
    assert results[0].url == "https://example.com/job/1"


# ---------------------------------------------------------------------------
# OAuth2TokenManager
# ---------------------------------------------------------------------------

_TOKEN_PAYLOAD = {"access_token": "tok-123", "expires_in": 3600, "token_type": "Bearer"}


def _token_client(payload: dict = _TOKEN_PAYLOAD, status_code: int = 200):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status_code, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_oauth2_token_manager_caches_token():
    client, calls = _token_client()
    manager = OAuth2TokenManager(
        client_id="id", client_secret="secret", token_url="https://auth.example/token", scope="scope"
    )
    manager._client = client

    token1 = manager.get_token()
    token2 = manager.get_token()

    assert token1 == "tok-123"
    assert token2 == "tok-123"
    assert len(calls) == 1


def test_oauth2_token_manager_refresh_always_calls_token_endpoint():
    client, calls = _token_client()
    manager = OAuth2TokenManager(
        client_id="id", client_secret="secret", token_url="https://auth.example/token", scope="scope"
    )
    manager._client = client

    manager.refresh()
    manager.refresh()

    assert len(calls) == 2


def test_oauth2_token_manager_returns_none_on_http_error():
    client, _ = _token_client(payload={}, status_code=401)
    manager = OAuth2TokenManager(
        client_id="id", client_secret="secret", token_url="https://auth.example/token", scope="scope"
    )
    manager._client = client

    assert manager.get_token() is None


# ---------------------------------------------------------------------------
# FranceTravailProvider
# ---------------------------------------------------------------------------

_FT_SEARCH_PAYLOAD = {
    "resultats": [
        {
            "intitule": "Data Scientist",
            "entreprise": {"nom": "Acme"},
            "lieuTravail": {"libelle": "Lille - 59"},
            "description": "Analyse de données et modèles ML.",
            "origineOffre": {"urlOrigine": "https://www.francetravail.fr/offres/123"},
            "salaire": {"libelle": "Mensuel de 2200.0 Euros à 2500.0 Euros"},
        }
    ]
}


def _ft_client(search_payload: dict = _FT_SEARCH_PAYLOAD, search_status: int = 200):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "access_token" in str(request.url):
            return httpx.Response(200, json=_TOKEN_PAYLOAD)
        return httpx.Response(search_status, json=search_payload)

    return httpx.Client(transport=httpx.MockTransport(handler)), requests


def test_france_travail_provider_search_maps_results_to_job_listings():
    client, requests = _ft_client()
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    listings = provider.search(query="Data Scientist", location="59170 Croix")

    assert len(listings) == 1
    listing = listings[0]
    assert listing.title == "Data Scientist"
    assert listing.company == "Acme"
    assert listing.location == "Lille - 59"
    assert listing.url == "https://www.francetravail.fr/offres/123"
    assert listing.salary_min == 2200.0
    assert listing.source == "france_travail"
    assert listing.source_color == "#2563eb"

    search_request = requests[-1]
    # Validated commune → INSEE code + radius (the old "rayon" is not an API parameter).
    assert search_request.url.params["commune"] == "59163"
    assert search_request.url.params["distance"] == "30"
    assert "rayon" not in search_request.url.params
    assert "departement" not in search_request.url.params
    assert search_request.url.params["range"] == "0-19"
    assert search_request.headers["authorization"] == "Bearer tok-123"


def test_france_travail_204_means_no_result_not_an_error(caplog):
    # Recette 2026-12-08: a 204 No Content raised JSONDecodeError, logged by
    # the orchestrator as a provider failure.
    def handler(request: httpx.Request) -> httpx.Response:
        if "access_token" in str(request.url):
            return httpx.Response(200, json=_TOKEN_PAYLOAD)
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)
    orchestrator = JobSearchOrchestrator([provider])

    with caplog.at_level("WARNING"):
        assert orchestrator.search(query="Data Scientist") == []
    assert not caplog.records


def test_france_travail_range_is_capped_at_150_results():
    client, requests = _ft_client()
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    provider.search(query="Data Scientist", max_results=500)

    assert requests[-1].url.params["range"] == "0-149"


def test_france_travail_provider_company_defaults_when_missing():
    payload = {
        "resultats": [
            {
                "intitule": "Data Scientist",
                "entreprise": {},
                "lieuTravail": {"libelle": "Lille"},
                "description": "desc",
                "origineOffre": {"urlOrigine": "https://www.francetravail.fr/offres/124"},
                "salaire": {},
            }
        ]
    }
    client, _ = _ft_client(search_payload=payload)
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    listings = provider.search(query="Data Scientist")

    assert listings[0].company == "Non précisé"
    assert listings[0].salary_min is None


def test_france_travail_provider_search_returns_empty_without_credentials():
    client, _ = _ft_client()
    provider = FranceTravailProvider(client=client)

    assert provider.search(query="Data Scientist") == []


def test_france_travail_provider_search_returns_empty_without_query():
    client, _ = _ft_client()
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    assert provider.search(query="   ") == []


def test_france_travail_provider_search_returns_empty_when_token_refresh_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    assert provider.search(query="Data Scientist") == []


def test_france_travail_provider_search_returns_empty_on_quota_error():
    client, _ = _ft_client(search_status=429)
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    assert provider.search(query="Data Scientist") == []


def test_france_travail_provider_check_availability_success():
    client, _ = _ft_client()
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    available, latency_ms = provider.check_availability()

    assert available is True
    assert latency_ms >= 0.0


def test_france_travail_provider_check_availability_without_credentials():
    client, _ = _ft_client()
    provider = FranceTravailProvider(client=client)

    assert provider.check_availability() == (False, 0.0)


def test_france_travail_provider_check_availability_token_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    assert provider.check_availability() == (False, 0.0)


def test_ft_location_params_use_the_insee_commune_with_a_radius():
    place = SearchLocation.coerce("59170 Croix")
    assert _location_params(place, 30) == {"commune": "59163", "distance": 30}


def test_ft_location_params_fall_back_to_department_then_region():
    assert _location_params(SearchLocation(label="Nord", department="59"), None) == {
        "departement": "59"
    }
    assert _location_params(SearchLocation.from_region("Hauts-de-France"), None) == {
        "region": "32"
    }


def test_ft_location_params_are_empty_without_location():
    assert _location_params(None, 30) == {}


# ── SearchLocation : seule une localisation validée part vers les fournisseurs ──


def test_search_location_coerce_accepts_only_validated_places():
    assert SearchLocation.coerce("59170 Croix").label == "59170 Croix"
    assert SearchLocation.coerce("Croix (59) — métropole lilloise").label == "59170 Croix"
    assert SearchLocation.coerce("Hauts-de-France").region_code == "32"
    assert SearchLocation.coerce("Paris").label == "75001 Paris"


def test_search_location_coerce_rejects_unknown_or_ambiguous_text():
    # A surname, an acronym read by NER, a city shared by two departments.
    for text in ("Marvaldi", "IA", "Croix", "Docker", ""):
        assert SearchLocation.coerce(text) is None


def test_france_travail_parse_salary_min_extracts_first_number():
    assert _ft_parse_salary_min("Mensuel de 2200.0 Euros à 2500.0 Euros") == 2200.0
    assert _ft_parse_salary_min("") is None


def test_orchestrator_search_defaults_to_all_providers_when_active_providers_not_given():
    providers = [
        _FakeProvider("alpha", [_listing("https://example.com/job/1", "alpha")]),
        _FakeProvider("beta", [_listing("https://example.com/job/2", "beta")]),
    ]
    orchestrator = JobSearchOrchestrator(providers)

    results = orchestrator.search(query="ML Engineer", location="Paris")

    urls = {r.url for r in results}
    assert urls == {"https://example.com/job/1", "https://example.com/job/2"}


# ---------------------------------------------------------------------------
# Logs : ni requête, ni localisation, ni clé API (audit RGPD 2026-12-08)
# ---------------------------------------------------------------------------

_SECRET_QUERY = "Alex Martin devops engineer 06 00"
_SECRET_LOCATION = "59170 Croix"


def _logged(caplog) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


def test_describe_http_error_keeps_status_code_only():
    from src.services.job_providers.base import describe_http_error

    request = httpx.Request("GET", "https://api.example/search?what=Alex+Martin&app_key=SECRETKEY")
    exc = httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(503, request=request)
    )

    assert describe_http_error(exc) == "HTTP 503"
    assert describe_http_error(httpx.ConnectTimeout("t", request=request)) == "ConnectTimeout"


def test_adzuna_errors_never_log_query_location_or_key(caplog):
    provider = AdzunaProvider(
        app_id="id", app_key="SECRETKEY", client=_client_with_payload({}, status_code=500)
    )

    with caplog.at_level("WARNING"):
        assert provider.search(query=_SECRET_QUERY, location=_SECRET_LOCATION) == []
        provider.check_availability()

    logged = _logged(caplog)
    assert "HTTP 500" in logged
    for secret in ("SECRETKEY", "Alex", "Martin", "Croix", "59170"):
        assert secret not in logged


def test_jooble_errors_never_log_query_or_key(caplog):
    provider = JoobleProvider(
        api_key="SECRETKEY", client=_client_with_post_payload({}, status_code=500)
    )

    with caplog.at_level("WARNING"):
        assert provider.search(query=_SECRET_QUERY, location=_SECRET_LOCATION) == []

    logged = _logged(caplog)
    assert "HTTP 500" in logged
    for secret in ("SECRETKEY", "Alex", "Martin", "Croix"):
        assert secret not in logged


def test_france_travail_errors_never_log_query(caplog):
    client, _ = _ft_client(search_status=429)
    provider = FranceTravailProvider(client_id="id", client_secret="secret", client=client)

    with caplog.at_level("WARNING"):
        assert provider.search(query=_SECRET_QUERY, location=_SECRET_LOCATION) == []

    logged = _logged(caplog)
    assert "HTTP 429" in logged
    assert "Alex" not in logged and "Martin" not in logged


# ── Sources actives par défaut (Jooble désactivée, encart RGPD) ──────────────


def _settings(**overrides):
    values = {
        "jooble_api_key": "",
        "jooble_enabled_by_default": False,
        "france_travail_client_id": "",
        "france_travail_client_secret": "",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_jooble_disabled_by_default_even_with_a_key():
    assert _settings().jooble_enabled_by_default is False
    cfg = _settings(jooble_api_key="fake-key")
    assert default_active_providers(cfg) == ["adzuna"]


def test_jooble_opt_in_through_settings():
    cfg = _settings(jooble_api_key="fake-key", jooble_enabled_by_default=True)
    assert default_active_providers(cfg) == ["adzuna", "jooble"]
    # Sans clé, l'opt-in ne coche rien.
    assert default_active_providers(_settings(jooble_enabled_by_default=True)) == ["adzuna"]


def test_france_travail_active_when_configured():
    cfg = _settings(france_travail_client_id="id", france_travail_client_secret="secret")
    assert default_active_providers(cfg) == ["adzuna", "france_travail"]


# ---------------------------------------------------------------------------
# search_many : appels parallèles, statuts, cache d'une heure (lot 5)
# ---------------------------------------------------------------------------


class _FetchProvider:
    def __init__(self, name, n=1, error=None):
        self.name, self.color, self.n, self.error = name, "#000", n, error
        self.calls: list[str] = []

    def check_availability(self):
        return True, 0.0

    def fetch(self, query, location=None, max_results=20, distance=None):
        self.calls.append(query)
        if self.error:
            raise self.error
        return [_listing(f"https://example.com/{self.name}/{query}/{i}", self.name) for i in range(self.n)]


def test_search_many_keeps_call_order_and_statuses():
    from src.services.job_providers.base import ProviderError, QuotaExhausted

    providers = [
        _FetchProvider("adzuna", error=QuotaExhausted("adzuna")),
        _FetchProvider("france_travail", n=2),
        _FetchProvider("jooble", error=ProviderError("jooble")),
    ]
    orchestrator = JobSearchOrchestrator(providers)
    calls = [("A", "adzuna"), ("A", "france_travail"), ("A", "jooble"), ("B", "france_travail"), ("A", "nope")]

    outcomes = orchestrator.search_many(calls, location=None)

    assert [(o.query, o.provider, o.status) for o in outcomes] == [
        ("A", "adzuna", "quota"), ("A", "france_travail", "ok"), ("A", "jooble", "error"),
        ("B", "france_travail", "ok"), ("A", "nope", "error"),
    ]
    assert len(outcomes[1].listings) == 2


def test_search_many_answers_the_same_search_from_the_cache_within_the_hour():
    from src.services.job_providers.base import SearchLocation
    from src.services.job_providers.orchestrator import ResultCache

    now = [0.0]
    provider = _FetchProvider("adzuna")
    orchestrator = JobSearchOrchestrator([provider], cache=ResultCache(ttl=3600, clock=lambda: now[0]))
    place = SearchLocation(label="59170 Croix", insee_code="59163")

    first = orchestrator.search_many([("Data Analyst", "adzuna")], location=place, distance=30)
    again = orchestrator.search_many([("data  analyst", "adzuna")], location=place, distance=30)
    elsewhere = orchestrator.search_many([("Data Analyst", "adzuna")], location=None)
    now[0] = 3601
    expired = orchestrator.search_many([("Data Analyst", "adzuna")], location=place, distance=30)

    assert [first[0].status, again[0].status, elsewhere[0].status, expired[0].status] == [
        "ok", "cached", "ok", "ok"]
    assert len(provider.calls) == 3
    assert again[0].listings == first[0].listings


def test_search_many_does_not_cache_errors():
    from src.services.job_providers.base import ProviderError

    provider = _FetchProvider("adzuna", error=ProviderError("adzuna"))
    orchestrator = JobSearchOrchestrator([provider])
    orchestrator.search_many([("X", "adzuna")])
    orchestrator.search_many([("X", "adzuna")])
    assert len(provider.calls) == 2


def test_result_cache_keys_hold_no_title_or_location_in_clear():
    from src.services.job_providers.base import SearchLocation
    from src.services.job_providers.orchestrator import ResultCache

    key = ResultCache.key("adzuna", "Lucien Marvaldi", SearchLocation(label="59170 Croix"), 30, 30)
    assert len(key) == 64 and "Lucien" not in key and "Croix" not in key


def test_result_cache_evicts_oldest_beyond_its_size():
    from src.services.job_providers.orchestrator import ResultCache

    cache = ResultCache(max_entries=2)
    for k in ("a", "b", "c"):
        cache.put(k, [])
    assert cache.get("a") is None and cache.get("b") == [] and cache.get("c") == []


def test_search_many_runs_calls_in_parallel():
    import threading
    import time as _time

    active, peak, lock = [0], [0], threading.Lock()

    class _Slow(_FetchProvider):
        def fetch(self, query, **kwargs):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            _time.sleep(0.05)
            with lock:
                active[0] -= 1
            return []

    orchestrator = JobSearchOrchestrator([_Slow("adzuna"), _Slow("france_travail")])
    orchestrator.search_many([(q, p) for q in "ABCD" for p in ("adzuna", "france_travail")])
    assert peak[0] > 1
