"""Logging of the Gradio app and the API: no URL, no query, no API key.

httpx logs every request at INFO with its full URL ("HTTP Request: GET
https://api.adzuna.com/...?app_key=…&what=<job title>&where=<city>"): the
job title, the location and the keys would land in the Space logs (RGPD
recette 2026-12-08). The HTTP client libraries are raised to WARNING.
"""

import logging

LOG_FORMAT = "%(name)s | %(levelname)s | %(message)s"

# httpx2 / httpcore2: names used by the next major versions of these clients.
QUIET_LOGGERS: tuple[str, ...] = ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3")


def quiet_http_loggers() -> None:
    """Raise the HTTP client loggers to WARNING (their INFO/DEBUG lines hold URLs)."""
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def configure_logging(level: int = logging.INFO) -> None:
    """Root logging for app.py: format, level, HTTP client loggers quiet."""
    logging.basicConfig(level=level, format=LOG_FORMAT)
    quiet_http_loggers()
