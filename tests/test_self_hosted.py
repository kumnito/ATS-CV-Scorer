"""Aucun contact avec un serveur tiers au chargement de la page (src/ui/self_hosted.py)."""

from pathlib import Path

import gradio
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from src.ui.self_hosted import (
    IFRAME_RESIZER_URL,
    SelfHostedAssets,
    app_kwargs,
    strip_third_party,
    third_party_resources,
)

GRADIO_PAGE = Path(gradio.__file__).parent / "templates" / "frontend" / "index.html"


def test_gradio_page_template_still_has_the_tags_we_remove():
    # If a Gradio upgrade changes them, this test says so before the page leaks.
    html = GRADIO_PAGE.read_text(encoding="utf-8")
    assert third_party_resources(html)


def test_cleaned_gradio_page_loads_nothing_from_another_origin():
    html = strip_third_party(GRADIO_PAGE.read_text(encoding="utf-8"))
    assert third_party_resources(html) == []
    for host in ("fonts.googleapis.com", "fonts.gstatic.com", "cdnjs.cloudflare.com"):
        assert host not in html
    assert f'src="{IFRAME_RESIZER_URL}"' in html


def _client() -> TestClient:
    async def page(request):
        return HTMLResponse(
            '<html><head><link rel="preconnect" href="https://fonts.googleapis.com" />'
            '<script src="https://cdnjs.cloudflare.com/ajax/libs/iframe-resizer/4.3.1/'
            'iframeResizer.contentWindow.min.js" async></script></head><body>é</body></html>'
        )

    async def config(request):
        return JSONResponse({"url": "https://fonts.googleapis.com"})

    app = Starlette(
        routes=[Route("/", page), Route("/config", config)],
        middleware=[Middleware(SelfHostedAssets)],
    )
    return TestClient(app)


def test_middleware_rewrites_html_and_fixes_its_length():
    response = _client().get("/")
    assert "googleapis" not in response.text and "cdnjs" not in response.text
    assert IFRAME_RESIZER_URL in response.text
    assert int(response.headers["content-length"]) == len(response.content)


def test_middleware_leaves_other_responses_alone():
    assert _client().get("/config").json() == {"url": "https://fonts.googleapis.com"}


def test_fonts_and_script_are_served_with_their_type_and_long_cache():
    client = _client()
    fonts = client.get("/neon-assets/fonts/fonts.css")
    assert fonts.status_code == 200
    assert fonts.headers["content-type"] == "text/css; charset=utf-8"
    assert "immutable" in fonts.headers["cache-control"]
    assert fonts.text.count("@font-face") == 6
    script = client.get(IFRAME_RESIZER_URL)
    assert script.status_code == 200 and "License: MIT" in script.text


def test_only_listed_files_are_served():
    client = _client()
    for path in (
        "/neon-assets/fonts/OFL-Inter.txt",
        "/neon-assets/../app.py",
        "/neon-assets/fonts/../../.env",
        "/neon-assets/fonts/missing.woff2",
        # Source fonts (git-ignored, present locally): embedded, never served.
        "/neon-assets/fonts/src/orbitron-latin-700-normal.woff2",
        "/neon-assets/fonts/orbitron-latin-700-normal.woff2",
    ):
        assert client.get(path).status_code == 404, path


def test_app_kwargs_install_the_middleware():
    (middleware,) = app_kwargs()["middleware"]
    assert middleware.cls is SelfHostedAssets
