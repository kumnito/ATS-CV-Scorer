"""Self-hosted assets: no request to a third-party server when the page loads (RGPD).

Gradio 4.44 adds three third-party contacts of its own to every page:

- ``<link rel="preconnect">`` to fonts.googleapis.com and fonts.gstatic.com
  (opens a connection, hence sends the visitor's IP address, to Google);
- ``<script src="https://cdnjs.cloudflare.com/.../iframeResizer.contentWindow.min.js">``
  (sizes the iframe when the app is embedded, as on the Hugging Face Space page);
- on a Space opened directly (``*.hf.space``), a small Hugging Face header that
  loads Google Fonts and calls huggingface.co: turned off in app.py by
  ``demo.space_id = None``.

One contact remains, accepted and announced in the privacy notice
(``privacy_notice.HOST_STATUS_SENTENCE``): on a page served from ``*.hf.space``,
Gradio's JS client asks huggingface.co for the Space status
(``HF_SPACE_STATUS_URL``). The recipient is the host, already named, which
already sees the visitor's IP address when serving the page. Checks allow this
exact URL only (`is_allowed_third_party`): any other third-party request fails.

`SelfHostedAssets` (pure ASGI middleware, passed to ``demo.launch(app_kwargs=...)``)
rewrites the HTML pages served by Gradio: the preconnect links are removed and
the iframe-resizer script is served from this application. It also serves the
files of ``assets/`` under ``/neon-assets/`` (``fonts/fonts.css``: the fonts of
the "Grille néon" theme in base64, OFL licence; iframe-resizer, MIT licence),
from a fixed list: nothing else in the folder (not the source ``.woff2``), no
path built from the request.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

from starlette.middleware import Middleware

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
ASSETS_URL = "/neon-assets"

_MEDIA_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}
# Served files, read once: relative path → (bytes, media type).
_SERVED: dict[str, tuple[bytes, str]] = {
    path.relative_to(ASSETS_DIR).as_posix(): (path.read_bytes(), _MEDIA_TYPES[path.suffix])
    for path in sorted(ASSETS_DIR.rglob("*"))
    if path.is_file() and path.suffix in _MEDIA_TYPES
}
_CACHE_CONTROL = b"public, max-age=31536000, immutable"

IFRAME_RESIZER_URL = f"{ASSETS_URL}/vendor/iframeResizer.contentWindow.min.js"

_PRECONNECT_RE = re.compile(
    r"<link\b[^>]*\brel=\"preconnect\"[^>]*\bhref=\"https://fonts\.(?:googleapis|gstatic)\.com\"[^>]*/?>\s*",
    re.S,
)
_PRECONNECT_HREF_FIRST_RE = re.compile(
    r"<link\b[^>]*\bhref=\"https://fonts\.(?:googleapis|gstatic)\.com\"[^>]*\brel=\"preconnect\"[^>]*/?>\s*",
    re.S,
)
_IFRAME_RESIZER_RE = re.compile(
    r"src=\"https://cdnjs\.cloudflare\.com/ajax/libs/iframe-resizer/[^\"]*/iframeResizer\.contentWindow\.min\.js\""
)
# Any resource loaded from another origin: <script src>, <link href>, <img src>,
# <iframe src>. The og:url <meta content="https://gradio.app/"> loads nothing.
_THIRD_PARTY_RE = re.compile(r"<(?:script|link|img|iframe)\b[^>]*\b(?:src|href)=\"(https?:)?//[^\"]+\"", re.S)


# Gradio 4.44, templates/frontend/assets/index-*.js (`Kt` / `ge`): space status.
HF_SPACE_STATUS_URL = "https://huggingface.co/api/spaces/by-subdomain/voroman-ats-cv-scorer"
_SPACE_HOST = "voroman-ats-cv-scorer.hf.space"


def is_allowed_third_party(url: str, page_url: str) -> bool:
    """Third-party browser request accepted by the checks: the Space status
    request, exact URL, and only when the page itself comes from the Space."""
    return url == HF_SPACE_STATUS_URL and urlsplit(page_url).hostname == _SPACE_HOST


def strip_third_party(html: str) -> str:
    """Page without Gradio's third-party contacts (see the module docstring)."""
    html = _PRECONNECT_RE.sub("", html)
    html = _PRECONNECT_HREF_FIRST_RE.sub("", html)
    return _IFRAME_RESIZER_RE.sub(f'src="{IFRAME_RESIZER_URL}"', html)


def third_party_resources(html: str) -> list[str]:
    """Tags of `html` that would load a resource from another origin."""
    return [m.group(0) for m in _THIRD_PARTY_RE.finditer(html)]


async def _send_asset(send, rel_path: str, head_only: bool) -> None:
    asset = _SERVED.get(rel_path)
    if asset is None:
        await send({"type": "http.response.start", "status": 404, "headers": [(b"content-length", b"0")]})
        await send({"type": "http.response.body", "body": b""})
        return
    body, media_type = asset
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [
            (b"content-type", media_type.encode()),
            (b"content-length", str(len(body)).encode()),
            (b"cache-control", _CACHE_CONTROL),
            (b"x-content-type-options", b"nosniff"),
        ],
    })
    await send({"type": "http.response.body", "body": b"" if head_only else body})


class SelfHostedAssets:
    """ASGI middleware: serves ``/neon-assets/*`` and cleans Gradio's HTML pages."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        if path.startswith(ASSETS_URL + "/"):
            await _send_asset(send, path[len(ASSETS_URL) + 1:], scope["method"] == "HEAD")
            return

        start: dict | None = None
        chunks: list[bytes] = []
        rewrite = False

        async def send_wrapper(message):
            nonlocal start, rewrite
            if message["type"] == "http.response.start":
                headers = {k.lower(): v for k, v in message.get("headers", [])}
                rewrite = (
                    headers.get(b"content-type", b"").startswith(b"text/html")
                    and b"content-encoding" not in headers
                )
                if not rewrite:
                    await send(message)
                    return
                start = message
                return
            if not rewrite or message["type"] != "http.response.body":
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body", False):
                return
            body = strip_third_party(b"".join(chunks).decode("utf-8")).encode("utf-8")
            headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, send_wrapper)


def app_kwargs() -> dict:
    """Keyword arguments of the FastAPI app created by ``demo.launch``."""
    return {"middleware": [Middleware(SelfHostedAssets)]}
