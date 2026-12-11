"""Aucun contact avec un serveur tiers au chargement de la page (src/ui/self_hosted.py)."""

from pathlib import Path

import gradio
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from src.ui.privacy_notice import HOST_STATUS_SENTENCE, PRIVACY_DETAILS_MD
from src.ui.self_hosted import (
    HF_SPACE_STATUS_URL,
    IFRAME_RESIZER_URL,
    SelfHostedAssets,
    app_kwargs,
    is_allowed_third_party,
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


def test_only_the_exact_space_status_request_is_allowed_and_only_on_the_space():
    space = "https://voroman-ats-cv-scorer.hf.space/"
    assert is_allowed_third_party(HF_SPACE_STATUS_URL, space)
    assert is_allowed_third_party(HF_SPACE_STATUS_URL, space + "?__theme=dark")
    for url in (
        HF_SPACE_STATUS_URL + "?x=1",
        HF_SPACE_STATUS_URL + "/",
        HF_SPACE_STATUS_URL.replace("https:", "http:"),
        "https://huggingface.co/api/spaces/by-subdomain/other-space",
        "https://huggingface.co/api/spaces/voroman/ats-cv-scorer",
        "https://fonts.googleapis.com/css2?family=Inter",
    ):
        assert not is_allowed_third_party(url, space), url
    for page in ("http://127.0.0.1:7860/", "https://other-space.hf.space/", "https://evil.example.com/"):
        assert not is_allowed_third_party(HF_SPACE_STATUS_URL, page), page


def test_space_status_request_is_the_one_gradio_makes_and_is_announced():
    # Gradio 4.44's client builds this URL from the *.hf.space subdomain. On a
    # Gradio upgrade, this fails if the call changes: review the allowlist and
    # the privacy notice.
    bundles = (GRADIO_PAGE.parent / "assets").glob("index-*.js")
    assert any("https://huggingface.co/api/spaces/by-subdomain/${" in b.read_text(encoding="utf-8") for b in bundles)
    assert HF_SPACE_STATUS_URL.rsplit("/", 1)[1] == "voroman-ats-cv-scorer"
    assert HOST_STATUS_SENTENCE in PRIVACY_DETAILS_MD
    assert "requête technique qui vérifie l'état du service" in HOST_STATUS_SENTENCE
