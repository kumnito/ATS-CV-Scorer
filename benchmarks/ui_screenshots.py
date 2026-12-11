"""Captures d'écran de l'interface (vérification visuelle des règles d'interface).

Lance l'application Gradio dans ce processus, la pilote avec Playwright
(Chromium headless) et écrit les captures dans benchmarks/private/ui/ (non
suivi par git), sur ordinateur (1280 px) et sur mobile (390 px), à chaque
étape : accueil, case cochée, analyse en cours, CV analysé, recherche,
résultats, feedback en cours, feedback ; sur grand écran (1920 × 1080 et
2560 × 1440), accueil, CV analysé, résultats et feedback.

Thème unique (« Grille néon ») : la page doit être identique en mode clair et
en mode sombre ; l'accueil est capturé dans les deux modes, animations
arrêtées, et comparé pixel à pixel (écart affiché).

Contrôles affichés à la fin (code de sortie 1 si l'un échoue) :
- aucune requête du navigateur vers un autre domaine que l'application
  (polices auto-hébergées, RGPD), et aucune balise tierce dans la page servie ;
  seule exception, sur une page servie depuis le Space (*.hf.space, voir
  benchmarks/space_check.py) : l'URL exacte self_hosted.HF_SPACE_STATUS_URL ;
- avec `prefers-reduced-motion: reduce`, aucune animation en cours ;
- aucun emoji dans la page à chaque capture (texte et attributs) ;
- parcours guidé : onglet des offres éteint avant l'analyse, allumé après ;
  « Trouver mes offres » ouvre l'onglet en haut, sans lancer de recherche ;
  mention de l'envoi à Claude une fois, avant le premier « Analyser cette offre » ;
- aucune barre de défilement horizontale, à chaque capture et sur l'accueil
  de 390 à 2560 px (sol et horizon en pleine largeur) ;
- aucun appel réel aux sources d'offres pendant un rejeu.

CV déposé : la fixture synthétique tests/fixtures/synth_ai_engineer_genai.pdf
(données fictives). Aucun appel à Claude : critères IA désactivés, feedback
rejoué (SAMPLE_FEEDBACK_MD, rendu réel du flux 4c sur cette fixture).

Offres : rejouées depuis benchmarks/private/ui/offers_replay.json, sans aucun
appel aux sources (une requête absente du fichier renvoie une liste vide et
est signalée). `--record` complète le fichier par des appels réels (comptés par
call_quota pour Adzuna) ; `--live` n'utilise pas le fichier.

Usage :
    .venv/bin/python benchmarks/ui_screenshots.py            # rejeu seul
    .venv/bin/python benchmarks/ui_screenshots.py --record   # complète le rejeu
    .venv/bin/python benchmarks/ui_screenshots.py --live     # appels réels
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "private" / "ui"
REPLAY = OUT / "offers_replay.json"
CV_PDF = ROOT / "tests" / "fixtures" / "synth_ai_engineer_genai.pdf"
# CV sans intitulé (corpus synthétique, `make fixtures`) : états « aucun
# intitulé », saisie d'une étiquette, bouton de suggestion, intitulés non interrogés.
CV_NO_TITLE = ROOT / "tests" / "fixtures" / "sample_cvs" / "synth_fr_infirmier.pdf"
PORT = 7861
LOCAL_HOSTS = {"127.0.0.1", "localhost"}

sys.path.insert(0, str(ROOT))

# Rendu réel du feedback vérifié (lot 4c, recette sur la fixture synthétique).
SAMPLE_FEEDBACK_MD = """\
### 1. Points forts

- Ton projet ATS CV Scorer combine recherche sémantique, LLM et API FastAPI, ce qui correspond \
directement au cœur technique du poste. _(projet)_

### 2. Points à améliorer

- La section Profil mentionne la recherche sémantique et les LLM, mais les projets sont présentés \
après sans lien explicite avec les missions de l'offre. Placer les projets avant la formation \
renforcerait immédiatement la lisibilité pour ce recruteur.
  - _Mots-clés de l'offre : le mot « LLM » apparaît en projet ; le mot « FastAPI » n'apparaît qu'en \
liste de compétences_

#### À acquérir (hors CV)

- « évaluation » : absent du CV ; « ragas » : absent du CV ; « production » : absent du CV → \
Réalise un projet qui mesure la qualité d'un pipeline RAG avec RAGAS (pertinence, fidélité, \
latence) et déploie-le dans un environnement conteneurisé.

### 3. Conseil prioritaire

Le projet documentaire est l'élément le plus proche d'un pipeline RAG du poste, mais sa \
description efface ce lien. Reformuler pour le mettre en avant est le gain le plus rapide.

_Mots-clés de l'offre : « rag » : absent du CV ; « pipelines » : absent du CV_

- **Avant :** « Assistant documentaire — recherche sémantique / Recherche sémantique avec \
embeddings bge-m3 sur une base documentaire »
- **Après :** « Assistant documentaire — recherche sémantique sur base documentaire / Embeddings \
bge-m3 sur base documentaire »
- ✓ _Vérifié automatiquement : n'ajoute aucun terme, chiffre ou outil absent de la ligne d'origine._
"""


class ReplayProvider:
    """Wraps a provider: answers from the replay file. Calls the real one only
    with --record (missing entries) or --live (always)."""

    def __init__(self, provider, store: dict, mode: str, report: dict):
        self._provider = provider
        self._store = store
        self._mode = mode
        self._report = report
        self.name = provider.name

    def __getattr__(self, item):
        return getattr(self._provider, item)

    def check_availability(self):
        if self._mode == "replay":
            return True, 0.0
        return self._provider.check_availability()

    def fetch(self, query, location=None, distance=None, max_results=30):
        from src.core.schemas import JobListing

        self._report["fetches"] += 1
        key = f"{self.name}|{query}|{location!r}|{distance}|{max_results}"
        if self._mode != "live" and key in self._store:
            return [JobListing(**item) for item in self._store[key]]
        if self._mode == "replay":
            self._report["missing"].append(key)
            return []
        self._report["real_calls"] += 1
        listings = self._provider.fetch(query, location=location, distance=distance, max_results=max_results)
        self._store[key] = [listing.model_dump() for listing in listings]
        return listings


class ReplayFeedback:
    """Stands in for ClaudeFeedback: the same stages, a recorded result."""

    def __init__(self, *args, **kwargs):
        pass

    def iter_feedback(self, *args, **kwargs):
        from src.services.claude_feedback import FeedbackProgress

        yield FeedbackProgress("drafting")
        time.sleep(1.0)
        yield FeedbackProgress("verifying")
        time.sleep(3.0)
        yield FeedbackProgress("done", result=SimpleNamespace(markdown=SAMPLE_FEEDBACK_MD))


def _wait_idle(page, timeout_s: float = 60.0) -> None:
    """Until Gradio shows no pending event (no progress bar)."""
    deadline = time.time() + timeout_s
    time.sleep(0.5)
    while time.time() < deadline:
        if page.locator(".progress-text, .eta-bar, .generating").count() == 0:
            return
        time.sleep(0.3)


EMOJI_FOUND: dict[str, list[str]] = {}
# Journey analysis → offers: checks of the flow (tab lit, no search on
# « Trouver mes offres », view back at the top of the tabs).
JOURNEY_FAILURES: list[str] = []
REPORT: dict = {"missing": [], "real_calls": 0, "fetches": 0}
OVERFLOW_X: dict[str, int] = {}
# Large screens: these steps only (the layout is the same at every step).
WIDE_STEPS = ("01_accueil", "04_cv_analyse", "04b_etape_suivante", "05_recherche", "06_resultats", "08_feedback")
# Horizontal scroll checked at each of these widths (home page).
SWEEP_WIDTHS = (390, 640, 768, 1023, 1024, 1280, 1440, 1600, 1920, 2560)


def _check_overflow_x(page, name: str) -> None:
    """No horizontal scroll bar (full-bleed header: 100vw)."""
    extra = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    if extra > 0:
        OVERFLOW_X[name] = extra


def _check_emoji(page, name: str) -> None:
    """No emoji in the page (text and attributes, e.g. tooltips)."""
    from src.core.emoji import find_emoji

    found = find_emoji(page.evaluate("document.body.innerHTML"))
    if found:
        EMOJI_FOUND[name] = sorted(set(found))


# Font faces the browser actually loaded (it loads a face only to render text
# with it): capture name → {"Inter 400 U+0-FF…", …}.
FONTS_LOADED: dict[str, set[str]] = {}
_LOADED_FACES_JS = """async () => { await document.fonts.ready;
  return [...document.fonts].filter(f => f.status === 'loaded')
    .map(f => `${f.family.replace(/["']/g, '')} ${f.weight} ${f.unicodeRange.split(',')[0]}`); }"""


def _check_fonts(page, name: str) -> None:
    FONTS_LOADED[name] = set(page.evaluate(_LOADED_FACES_JS))


def _shot(page, name: str, full_page: bool = True, only: tuple[str, ...] | None = None) -> Path | None:
    _check_emoji(page, name)
    _check_overflow_x(page, name)
    _check_fonts(page, name)
    if only is not None and not name.endswith(only):
        return None
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path), full_page=full_page, animations="allow")
    print(path)
    return path


def _offers_tab_pill(page) -> str:
    """Content of the « Suivant » pill of the offers tab ('none' when off)."""
    return page.evaluate(
        "getComputedStyle(document.getElementById('tab-offers-button'), '::after').content"
    )


def _full_flow(page, prefix: str, only: tuple[str, ...] | None = None) -> None:
    shot = partial(_shot, only=only)
    shot(page, f"{prefix}01_accueil")
    if "Suivant" in _offers_tab_pill(page):
        JOURNEY_FAILURES.append(f"{prefix}: onglet Offres allumé avant toute analyse")
    # Offers tab before any CV: the existing message, search disabled.
    page.get_by_role("tab", name="Offres d'emploi").click()
    page.get_by_text("Déposez d'abord votre CV").first.wait_for(timeout=10_000)
    shot(page, f"{prefix}01b_offres_sans_cv", full_page=False)
    page.get_by_role("tab", name="Analyse du CV").click()
    time.sleep(0.5)
    page.get_by_label("J'accepte que mon CV soit analysé").check()
    time.sleep(0.8)
    shot(page, f"{prefix}02_case_cochee", full_page=False)
    page.locator(".cv-upload input[type=file]").set_input_files(str(CV_PDF))
    page.locator("#pipeline-accordion").wait_for(timeout=30_000)
    time.sleep(3)
    page.locator("#pipeline-accordion").evaluate("e => e.scrollIntoView({block: 'start'})")
    shot(page, f"{prefix}03_analyse_en_cours", full_page=False)
    page.get_by_text("Corriger le secteur / métier").wait_for(timeout=90_000)
    _wait_idle(page)
    shot(page, f"{prefix}04_cv_analyse")
    if "Suivant" not in _offers_tab_pill(page):
        JOURNEY_FAILURES.append(f"{prefix}: onglet Offres non allumé après l'analyse")
    page.locator("#next-step").evaluate("e => e.scrollIntoView({block: 'center'})")
    time.sleep(0.5)
    shot(page, f"{prefix}04b_etape_suivante", full_page=False)
    fetches = REPORT["fetches"]
    page.get_by_role("button", name="Trouver mes offres").click()
    page.locator("#tab-offers-button.selected").wait_for(timeout=10_000)
    _wait_idle(page)
    time.sleep(1.0)  # smooth scroll
    if REPORT["fetches"] != fetches or page.locator(".search-summary").count():
        JOURNEY_FAILURES.append(f"{prefix}: « Trouver mes offres » a lancé une recherche")
    # Tabs at the top of the view, or the page scrolled as far as it goes
    # (offers tab shorter than the window) with the tabs in view.
    top, at_bottom = page.evaluate(
        "() => [document.getElementById('main-tabs').getBoundingClientRect().top,"
        " window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2]"
    )
    if not (-2 <= top <= 80 or (at_bottom and 0 <= top < page.viewport_size["height"] / 2)):
        JOURNEY_FAILURES.append(f"{prefix}: vue pas ramenée en haut de l'onglet ({top:.0f} px)")
    shot(page, f"{prefix}05_recherche", full_page=False)
    page.get_by_role("button", name="Rechercher des offres").click()
    page.locator(".search-summary").wait_for(timeout=120_000)
    _wait_idle(page)
    page.locator(".search-summary").evaluate("e => e.scrollIntoView({block: 'start'})")
    # What « Analyser cette offre » sends to Claude: said once, before the first button.
    notice_top, button_top, count = page.evaluate(
        "() => { const n = document.querySelectorAll('#advice-notice');"
        " const b = [...document.querySelectorAll('.job-slot-action')].find(e => e.offsetParent);"
        " return [n[0] ? n[0].getBoundingClientRect().top : null,"
        " b ? b.getBoundingClientRect().top : null, n.length]; }"
    )
    if count != 1 or notice_top is None or button_top is None or notice_top >= button_top:
        JOURNEY_FAILURES.append(f"{prefix}: mention de l'envoi à Claude absente ou après le premier bouton")
    shot(page, f"{prefix}06_resultats", full_page=False)
    shot(page, f"{prefix}06_resultats_page")
    page.get_by_role("button", name="Analyser cette offre").first.click()
    page.get_by_text("Vérification des suggestions").first.wait_for(timeout=30_000)
    page.locator(".job-slot").first.evaluate("e => e.scrollIntoView({block: 'start'})")
    shot(page, f"{prefix}07_feedback_en_cours", full_page=False)
    page.get_by_text("Conseil prioritaire").first.wait_for(timeout=30_000)
    _wait_idle(page)
    page.locator(".job-slot").first.evaluate("e => e.scrollIntoView({block: 'start'})")
    shot(page, f"{prefix}08_feedback", full_page=False)
    if only is None:
        page.locator(".job-slot").first.screenshot(path=str(OUT / f"{prefix}08_feedback_carte.png"))
        print(OUT / f"{prefix}08_feedback_carte.png")


def _no_title_flow(page, prefix: str) -> None:
    page.get_by_label("J'accepte que mon CV soit analysé").check()
    page.locator(".cv-upload input[type=file]").set_input_files(str(CV_NO_TITLE))
    page.get_by_text("Corriger le secteur / métier").wait_for(timeout=90_000)
    _wait_idle(page)
    page.get_by_role("tab", name="Offres d'emploi").click()
    page.get_by_text("Ajoutez au moins un intitulé").wait_for(timeout=30_000)
    _shot(page, f"{prefix}01_sans_intitule", full_page=False)
    box = page.locator(".title-chips input")
    box.fill("Infirmier")
    box.press("Enter")
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Proposer des intitulés équivalents").wait_for(timeout=10_000)
    _wait_idle(page)
    _shot(page, f"{prefix}02_intitule_saisi", full_page=False)
    page.get_by_role("button", name="Proposer des intitulés équivalents").click()
    _wait_idle(page)
    page.get_by_role("button", name="Rechercher des offres").click()
    page.locator(".search-summary").wait_for(timeout=120_000)
    _wait_idle(page)
    _shot(page, f"{prefix}03_resultats", full_page=False)


def _open(browser, viewport: dict, query: str = "", third_party: list | None = None, **context):
    page = browser.new_page(viewport=viewport, device_scale_factor=1, locale="fr-FR", **context)
    if third_party is not None:
        from src.ui.self_hosted import is_allowed_third_party

        def _check(request):
            host = urlparse(request.url).hostname
            if (
                request.url.startswith(("http://", "https://", "ws://", "wss://"))
                and host not in LOCAL_HOSTS
                and not is_allowed_third_party(request.url, page.url)
            ):
                third_party.append(request.url)
        page.on("request", _check)
    page.goto(f"http://127.0.0.1:{PORT}/{query}")
    page.get_by_text("ATS CV Scorer").first.wait_for(timeout=60_000)
    _wait_idle(page)
    page.evaluate("document.fonts.ready")
    return page


def _pixel_diff(a: Path, b: Path) -> float:
    """Share of differing pixels between two captures (animations stopped)."""
    from PIL import Image, ImageChops

    img_a, img_b = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if img_a.size != img_b.size:
        return 1.0
    diff = ImageChops.difference(img_a, img_b).convert("L").point(lambda v: 255 if v > 24 else 0)
    if diff.getbbox() is None:
        return 0.0
    w, h = diff.size
    return sum(1 for v in diff.getdata() if v) / (w * h)


def _reduced_motion_running(browser) -> list[str]:
    """Animations still running with prefers-reduced-motion: reduce."""
    page = _open(browser, {"width": 1280, "height": 900}, reduced_motion="reduce")
    page.get_by_label("J'accepte que mon CV soit analysé").check()
    time.sleep(0.5)
    running = page.evaluate(
        "() => document.getAnimations().filter(a => a.playState === 'running')"
        ".map(a => (a.animationName || a.constructor.name) + ' @ ' + "
        "(a.effect && a.effect.target ? (a.effect.target.className || a.effect.target.tagName) : '?'))"
    )
    page.close()
    return running


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true", help="complète le rejeu par des appels réels")
    group.add_argument("--live", action="store_true", help="appels réels, sans rejeu")
    args = ap.parse_args()
    mode = "live" if args.live else "record" if args.record else "replay"
    OUT.mkdir(parents=True, exist_ok=True)

    import app as ui
    from src.services.job_providers.orchestrator import JobSearchOrchestrator
    from src.ui.self_hosted import app_kwargs, third_party_resources

    store = json.loads(REPLAY.read_text()) if REPLAY.exists() else {}
    report = REPORT
    real = ui._orchestrator
    ui._orchestrator = JobSearchOrchestrator(
        providers=[ReplayProvider(p, store, mode, report) for p in real.providers]
    )
    # No call to Claude: no AI criteria, recorded feedback.
    ui._generate_ai_criteria = lambda *_args, **_kwargs: None
    ui.ClaudeFeedback = ReplayFeedback
    ui.demo.queue().launch(
        server_port=PORT, prevent_thread_lock=True, quiet=True, show_api=False, app_kwargs=app_kwargs()
    )

    from playwright.sync_api import sync_playwright

    third_party: list[str] = []
    failures: list[str] = []
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/").read().decode("utf-8")
        tags = third_party_resources(html) + [
            m for m in ("fonts.googleapis.com", "fonts.gstatic.com", "cdnjs.cloudflare.com") if m in html
        ]
        if tags:
            failures.append(f"balises tierces dans la page : {tags}")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            for prefix, viewport, only in (
                ("desktop_", {"width": 1280, "height": 900}, None),
                ("mobile_", {"width": 390, "height": 844}, None),
                ("ecran_1920_", {"width": 1920, "height": 1080}, WIDE_STEPS),
                ("ecran_2560_", {"width": 2560, "height": 1440}, WIDE_STEPS),
            ):
                page = _open(browser, viewport, third_party=third_party)
                _full_flow(page, prefix, only)
                page.close()
            for width in SWEEP_WIDTHS:
                page = _open(browser, {"width": width, "height": 900}, third_party=third_party)
                _check_overflow_x(page, f"accueil_{width}px")
                page.close()
            # Same look whatever the browser or Gradio colour mode.
            for name, query, scheme in (("clair", "?__theme=light", "light"), ("sombre", "?__theme=dark", "dark")):
                page = _open(browser, {"width": 1280, "height": 900}, query, third_party, color_scheme=scheme)
                path = OUT / f"theme_{name}_accueil.png"
                # Animations stopped: both captures comparable pixel by pixel.
                page.screenshot(path=str(path), full_page=True, animations="disabled")
                print(path)
                page.close()
            share = _pixel_diff(OUT / "theme_clair_accueil.png", OUT / "theme_sombre_accueil.png")
            print(f"écart clair / sombre : {share:.3%}")
            if share > 0.002:
                failures.append(f"apparence différente en mode sombre ({share:.2%} des pixels)")
            running = _reduced_motion_running(browser)
            if running:
                failures.append(f"animations actives malgré prefers-reduced-motion : {running}")
            if CV_NO_TITLE.exists():
                page = _open(browser, {"width": 1280, "height": 900}, third_party=third_party)
                _no_title_flow(page, "sans_intitule_")
                page.close()
            browser.close()
    finally:
        if mode != "replay":
            REPLAY.write_text(json.dumps(store, ensure_ascii=False))
        ui.demo.close()

    hosts = sorted({urlparse(u).hostname for u in third_party})
    print(f"requêtes tierces du navigateur : {len(third_party)} {hosts if hosts else ''}")
    if third_party:
        failures.append(f"requêtes vers des domaines tiers : {hosts}")
    print(f"appels réels aux sources d'offres : {report['real_calls']} (mode {mode})")
    if report["missing"]:
        print(f"requêtes absentes du rejeu (liste vide renvoyée) : {len(report['missing'])}")
        for key in report["missing"]:
            print(f"  - {key.split('|')[0]}")
    print(f"défilement horizontal : {len(OVERFLOW_X)} page(s) ({len(SWEEP_WIDTHS)} largeurs + chaque capture)")
    for name, extra in OVERFLOW_X.items():
        failures.append(f"défilement horizontal dans {name} (+{extra} px)")
    print(f"parcours analyse → offres : {len(JOURNEY_FAILURES)} échec(s)")
    # Orbitron (headings) and Inter (body text) applied on every capture.
    no_font = [n for n, faces in FONTS_LOADED.items()
               if not any(f.startswith("Orbitron ") for f in faces)
               or not any(f.startswith("Inter ") for f in faces)]
    used = sorted(set().union(*FONTS_LOADED.values())) if FONTS_LOADED else []
    print(f"polices chargées (union des captures) : {', '.join(used)}")
    print(f"captures sans Orbitron ou Inter : {len(no_font)}")
    failures += [f"{n}: Orbitron ou Inter non appliquée" for n in no_font]
    failures += JOURNEY_FAILURES
    print(f"captures avec un emoji : {len(EMOJI_FOUND)}")
    for name, chars in EMOJI_FOUND.items():
        failures.append(f"emoji dans {name} : {' '.join(chars)}")
    for failure in failures:
        print(f"ÉCHEC : {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
