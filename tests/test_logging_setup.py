"""Logs never hold a provider URL, query, location or API key (recette RGPD 2026-12-08).

On the Space, httpx logged at INFO:
``HTTP Request: GET https://api.adzuna.com/...?app_key=…&what=<title>&where=<name>``.
"""

import logging
from pathlib import Path

import httpx
import pytest

from src.core.logging_setup import QUIET_LOGGERS, quiet_http_loggers
from src.services.job_providers.adzuna import AdzunaProvider
from src.services.job_providers.france_travail import FranceTravailProvider
from src.services.job_providers.jooble import JoobleProvider
from src.services.job_providers.orchestrator import JobSearchOrchestrator

ROOT = Path(__file__).resolve().parent.parent

_QUERY = "Alex Martin devops engineer"
_LOCATION = "59170 Croix"
# Fragments of a request line: host, path, query, city, postal / INSEE code, key.
_LEAKS = (
    "http", "adzuna.com", "francetravail", "jooble.org", "/search",
    "devops", "Martin", "Croix", "59170", "59163", "SECRETKEY", "SECRETID",
)


@pytest.fixture
def http_logger_levels():
    saved = {name: logging.getLogger(name).level for name in QUIET_LOGGERS}
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


def _mock_client() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "access_token" in url:
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        if "jooble" in url:
            return httpx.Response(200, json={"jobs": []})
        if "francetravail" in url:
            return httpx.Response(204)
        return httpx.Response(200, json={"results": []})

    return httpx.Client(transport=httpx.MockTransport(handler))


def _search_all_providers() -> None:
    client = _mock_client()
    orchestrator = JobSearchOrchestrator([
        AdzunaProvider(app_id="SECRETID", app_key="SECRETKEY", client=client),
        FranceTravailProvider(client_id="SECRETID", client_secret="SECRETKEY", client=client),
        JoobleProvider(api_key="SECRETKEY", client=client),
    ])
    orchestrator.search(query=_QUERY, location=_LOCATION, distance=30)


def _logged(caplog) -> str:
    return "\n".join(f"{r.name} {r.getMessage()}" for r in caplog.records)


def test_provider_requests_write_no_url_query_location_or_key(caplog, http_logger_levels):
    quiet_http_loggers()
    # Root at DEBUG: only the HTTP loggers' own level may filter their lines.
    with caplog.at_level(logging.DEBUG):
        _search_all_providers()

    logged = _logged(caplog)
    for leak in _LEAKS:
        assert leak not in logged, f"log line leaks {leak!r}:\n{logged}"


def test_control_without_quiet_loggers_httpx_logs_the_url(caplog, http_logger_levels):
    # Proves the test above can fail: httpx left at its default level logs
    # each request with its full URL.
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET)
    with caplog.at_level(logging.INFO):
        _search_all_providers()

    logged = _logged(caplog)
    assert "api.adzuna.com" in logged and "SECRETKEY" in logged


def test_app_and_api_quiet_the_http_loggers():
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    server_src = (ROOT / "src" / "api" / "server.py").read_text(encoding="utf-8")
    # app.py: configure_logging() before the first third-party import.
    assert app_src.index("configure_logging()") < app_src.index("import gradio")
    assert "quiet_http_loggers()" in server_src


def test_api_module_leaves_httpx_at_warning():
    import src.api.server  # noqa: F401 — import configures the loggers

    for name in QUIET_LOGGERS:
        assert logging.getLogger(name).level == logging.WARNING, name
