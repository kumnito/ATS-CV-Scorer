"""Vérification de l'accueil du Space déployé (Playwright), sans aucune action.

Aucun clic : ni dépôt, ni analyse, ni recherche (ni quota Adzuna, ni crédit
Claude). Sur 390, 1280 et 1920 px :
- aucune requête du navigateur hors du domaine du Space, sauf l'URL exacte
  self_hosted.HF_SPACE_STATUS_URL (statut du Space demandé par Gradio, annoncé
  dans l'encart : privacy_notice.HOST_STATUS_SENTENCE) ;
- fonts.css servi (200), Orbitron et Inter appliquées (document.fonts) ;
- aucun emoji ; libellé de consentement actuel présent, ancien absent ;
- phrase sur la requête technique présente dans le détail « Vos données » ;
- mention exigée par ESCO, phrase anglaise exacte, visible en pied de page ;
- aucun défilement horizontal.
Captures : benchmarks/private/ui/space_{mobile,1280,1920}_accueil.png.

    .venv/bin/python benchmarks/space_check.py [URL]
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from playwright.sync_api import sync_playwright  # noqa: E402

from src.core.emoji import find_emoji  # noqa: E402
from src.ui.privacy_notice import (  # noqa: E402
    CONSENT_LABEL,
    ESCO_ATTRIBUTION_EN,
    HOST_STATUS_SENTENCE,
)
from src.ui.self_hosted import is_allowed_third_party  # noqa: E402

DEFAULT_URL = "https://voroman-ats-cv-scorer.hf.space/"
OUT = ROOT / "benchmarks" / "private" / "ui"
OLD_CONSENT = "J'accepte ce traitement"
VIEWPORTS = (("mobile", 390, 844), ("1280", 1280, 800), ("1920", 1920, 1080))
_FACES_JS = """async () => { await document.fonts.ready;
  return [...document.fonts].filter(f => f.status === 'loaded')
    .map(f => `${f.family.replace(/["']/g, '')} ${f.weight}`); }"""


def _norm(text: str) -> str:
    return " ".join(text.replace("⁠", "").split())


def check(url: str) -> list[str]:
    failures: list[str] = []
    host = urlparse(url).hostname
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for label, width, height in VIEWPORTS:
            ctx = browser.new_context(viewport={"width": width, "height": height}, locale="fr-FR")
            page = ctx.new_page()
            third, allowed, fonts_css = [], [], []

            def on_request(request, page=page, third=third, allowed=allowed):
                if not request.url.startswith(("http://", "https://", "ws://", "wss://")):
                    return
                if urlparse(request.url).hostname == host:
                    return
                (allowed if is_allowed_third_party(request.url, page.url) else third).append(request.url)

            page.on("request", on_request)
            page.on("response", lambda r, f=fonts_css: f.append(r.status) if "/neon-assets/fonts/fonts.css" in r.url else None)
            page.goto(url, wait_until="load", timeout=120_000)  # Gradio keeps a connection open
            page.locator(".neon-hero h1").wait_for(timeout=90_000)
            page.get_by_text("Vos données").first.wait_for(timeout=60_000)
            page.wait_for_timeout(4000)

            faces = sorted(set(page.evaluate(_FACES_JS)))
            visible = _norm(page.evaluate("document.body.innerText"))
            content = _norm(page.evaluate("document.body.textContent"))  # closed accordion included
            overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            emoji = find_emoji(page.evaluate("document.body.innerHTML"))
            page.screenshot(path=str(OUT / f"space_{label}_accueil.png"), full_page=True)
            ctx.close()

            results = {
                "requêtes tierces": (not third, f"{third or 'aucune'} (autorisée : {sorted(set(allowed)) or 'aucune'})"),
                "fonts.css 200": (200 in fonts_css, str(fonts_css)),
                "Orbitron et Inter appliquées": (
                    any(f.startswith("Orbitron ") for f in faces) and any(f.startswith("Inter ") for f in faces),
                    ", ".join(faces),
                ),
                "aucun emoji": (not emoji, str(emoji)),
                "consentement": (
                    _norm(CONSENT_LABEL) in visible and OLD_CONSENT not in content,
                    "nouveau présent, ancien absent",
                ),
                "phrase de la requête technique": (_norm(HOST_STATUS_SENTENCE) in content, "détail « Vos données »"),
                "mention ESCO": (_norm(ESCO_ATTRIBUTION_EN) in visible, "phrase anglaise exacte, pied de page"),
                "défilement horizontal": (overflow <= 0, f"{overflow} px"),
            }
            for name, (ok, detail) in results.items():
                print(f"[{label}] {'OK ' if ok else 'KO '} {name} : {detail}")
                if not ok:
                    failures.append(f"{label}: {name}")
        browser.close()
    return failures


if __name__ == "__main__":
    failures = check(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL)
    print("ÉCHECS :", failures or "aucun")
    sys.exit(1 if failures else 0)
