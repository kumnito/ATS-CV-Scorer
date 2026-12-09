"""Captures d'écran de l'interface (vérification visuelle des règles d'interface).

Lance l'application Gradio dans ce processus, la pilote avec Playwright
(Chromium headless) et écrit les captures dans benchmarks/private/ui/ (non
suivi par git) : accueil, case cochée, CV analysé, onglet de recherche,
résultats, en clair et en sombre, sur ordinateur et sur mobile.

CV déposé : la fixture synthétique tests/fixtures/synth_ai_engineer_genai.pdf
(données fictives). Aucun appel à Claude (métier reconnu).

Offres : les réponses des sources sont enregistrées au premier passage dans
benchmarks/private/ui/offers_replay.json, puis rejouées : les passages suivants
ne font aucun appel à Adzuna ni à France Travail. Le premier passage compte ses
appels Adzuna dans le compteur du service (call_quota), comme une recherche de
l'interface.

Usage :
    .venv/bin/python benchmarks/ui_screenshots.py            # rejoue si possible
    .venv/bin/python benchmarks/ui_screenshots.py --live     # sans rejeu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "private" / "ui"
REPLAY = OUT / "offers_replay.json"
CV_PDF = ROOT / "tests" / "fixtures" / "synth_ai_engineer_genai.pdf"
# CV sans intitulé (corpus synthétique, `make fixtures`) : états « aucun
# intitulé », saisie d'une étiquette, bouton de suggestion, intitulés non interrogés.
CV_NO_TITLE = ROOT / "tests" / "fixtures" / "sample_cvs" / "synth_fr_infirmier.pdf"
PORT = 7861

sys.path.insert(0, str(ROOT))


class ReplayProvider:
    """Wraps a provider: answers from the replay file, else asks the real one
    and records its answer (unless --live)."""

    def __init__(self, provider, store: dict, live: bool):
        self._provider = provider
        self._store = store
        self._live = live
        self.name = provider.name

    def __getattr__(self, item):
        return getattr(self._provider, item)

    def fetch(self, query, location=None, distance=None, max_results=30):
        from src.core.schemas import JobListing

        key = f"{self.name}|{query}|{location!r}|{distance}|{max_results}"
        if not self._live and key in self._store:
            return [JobListing(**item) for item in self._store[key]]
        listings = self._provider.fetch(query, location=location, distance=distance, max_results=max_results)
        self._store[key] = [listing.model_dump() for listing in listings]
        return listings


def _wait_idle(page, timeout_s: float = 60.0) -> None:
    """Until Gradio shows no pending event (no progress bar)."""
    deadline = time.time() + timeout_s
    time.sleep(0.5)
    while time.time() < deadline:
        if page.locator(".progress-text, .eta-bar, .generating").count() == 0:
            return
        time.sleep(0.3)


def _shot(page, name: str, full_page: bool = True) -> Path:
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path), full_page=full_page)
    print(path)
    return path


def _analyse_and_search(page, prefix: str) -> None:
    _shot(page, f"{prefix}01_accueil")
    page.get_by_label("J'accepte ce traitement").check()
    time.sleep(0.6)
    _shot(page, f"{prefix}02_case_cochee", full_page=False)
    page.locator(".cv-upload input[type=file]").set_input_files(str(CV_PDF))
    page.locator("#pipeline-accordion").wait_for(timeout=30_000)
    time.sleep(3)
    _shot(page, f"{prefix}03a_analyse_en_cours", full_page=False)
    page.get_by_text("Corriger le secteur / métier").wait_for(timeout=90_000)
    _wait_idle(page)
    _shot(page, f"{prefix}03_cv_analyse")
    page.get_by_role("tab", name="🔍 Recherche d'offres").click()
    time.sleep(0.8)
    _shot(page, f"{prefix}04_recherche", full_page=False)
    page.get_by_role("button", name="🔍 Rechercher des offres").click()
    page.locator(".search-summary").wait_for(timeout=120_000)
    _wait_idle(page)
    _shot(page, f"{prefix}05_resultats", full_page=False)
    _shot(page, f"{prefix}05_resultats_page")


def _no_title_flow(page, prefix: str) -> None:
    page.get_by_label("J'accepte ce traitement").check()
    page.locator(".cv-upload input[type=file]").set_input_files(str(CV_NO_TITLE))
    page.get_by_text("Corriger le secteur / métier").wait_for(timeout=90_000)
    _wait_idle(page)
    page.get_by_role("tab", name="🔍 Recherche d'offres").click()
    page.get_by_text("Ajoutez au moins un intitulé").wait_for(timeout=30_000)
    _shot(page, f"{prefix}01_sans_intitule", full_page=False)
    box = page.locator(".title-chips input")
    box.fill("Infirmier")
    box.press("Enter")
    page.keyboard.press("Escape")
    page.get_by_role("button", name="✨ Proposer des intitulés équivalents").wait_for(timeout=10_000)
    _shot(page, f"{prefix}02_intitule_saisi", full_page=False)
    page.get_by_role("button", name="✨ Proposer des intitulés équivalents").click()
    _wait_idle(page)
    page.get_by_role("button", name="🔍 Rechercher des offres").click()
    page.locator(".search-summary").wait_for(timeout=120_000)
    _wait_idle(page)
    _shot(page, f"{prefix}03_resultats", full_page=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true", help="appels réels, sans rejeu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    import app as ui
    from src.services.job_providers.orchestrator import JobSearchOrchestrator

    store = json.loads(REPLAY.read_text()) if REPLAY.exists() else {}
    real = ui._orchestrator
    ui._orchestrator = JobSearchOrchestrator(
        providers=[ReplayProvider(p, store, args.live) for p in real.providers]
    )
    ui.demo.queue().launch(server_port=PORT, prevent_thread_lock=True, quiet=True, show_api=False)

    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            for prefix, viewport, query in (
                ("desktop_", {"width": 1280, "height": 900}, ""),
                ("desktop_sombre_", {"width": 1280, "height": 900}, "?__theme=dark"),
                ("mobile_", {"width": 390, "height": 844}, ""),
            ):
                page = browser.new_page(viewport=viewport, device_scale_factor=1, locale="fr-FR")
                page.goto(f"http://127.0.0.1:{PORT}/{query}")
                page.get_by_text("ATS CV Scorer").first.wait_for(timeout=60_000)
                _wait_idle(page)
                _analyse_and_search(page, prefix)
                page.close()
            if CV_NO_TITLE.exists():
                page = browser.new_page(viewport={"width": 1280, "height": 900}, locale="fr-FR")
                page.goto(f"http://127.0.0.1:{PORT}/")
                page.get_by_text("ATS CV Scorer").first.wait_for(timeout=60_000)
                _no_title_flow(page, "sans_intitule_")
                page.close()
            browser.close()
    finally:
        REPLAY.write_text(json.dumps(store, ensure_ascii=False))
        ui.demo.close()


if __name__ == "__main__":
    main()
