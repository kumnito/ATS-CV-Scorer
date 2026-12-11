"""Journey analysis → offers is guided (Règles d'interface, CLAUDE.md):
step 03 in a "next step" block at the end of the analysis, a button that
opens the offers tab without searching (each search counts against the
Adzuna quota), the same step label at the top of the offers tab."""

from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def ui():
    import app

    return app


def _cv(job_title="AI Engineer"):
    return SimpleNamespace(job_title=job_title)


def _sector(profile_id="ml_engineer", job_title="Machine Learning Engineer"):
    return SimpleNamespace(profile_id=profile_id, job_title=job_title)


def test_next_step_names_the_job_and_the_city(ui, monkeypatch):
    monkeypatch.setattr(ui, "cv_location_label", lambda cv: "59000 Lille")
    html = ui._next_step_html(_cv(), _sector())
    assert "03 · " in html and ui.STEP_FIND_OFFERS in html
    assert "Machine Learning Engineer · Lille : voyons quelles offres correspondent à votre CV." in html


def test_next_step_falls_back_to_the_cv_title_then_to_a_plain_sentence(ui, monkeypatch):
    monkeypatch.setattr(ui, "cv_location_label", lambda cv: None)
    assert "AI Engineer : voyons" in ui._next_step_html(_cv(), _sector("non_detecte"))
    html = ui._next_step_html(_cv(job_title=None), None)
    assert "Voyons quelles offres correspondent à votre CV." in html
    assert ui._next_step_html(None, None) == ""


def test_next_step_button_opens_the_offers_tab_and_never_searches(ui, monkeypatch):
    def _no_search(*args, **kwargs):
        raise AssertionError("the next-step button must not search")

    monkeypatch.setattr(ui, "find_matching_jobs", _no_search)
    update = ui.on_next_step()
    assert update.selected == ui.OFFERS_TAB_ID == "offers"
    # Wired to the tabs only, then a client-side scroll.
    deps = [d for d in ui.demo.config["dependencies"] if d.get("js") == ui.SCROLL_TO_TABS_JS]
    assert len(deps) == 1 and deps[0]["backend_fn"] is False


def test_analysis_end_shows_the_next_step_block(ui, monkeypatch):
    monkeypatch.setattr(ui, "cv_location_label", lambda cv: "59000 Lille")
    out = ui.on_analysis_finished(_cv(), "quality", _sector())
    assert out[3]["visible"] is True and "Lille" in out[4]
    cleared = ui.on_analysis_finished(None, "", None)
    assert cleared[3]["visible"] is False and cleared[4] == ""
    started = ui.on_analysis_started(SimpleNamespace(name="cv.pdf"))
    assert started[2]["visible"] is False  # waits for the end of the analysis


def test_steps_are_numbered_across_the_tabs(ui):
    config = str(ui.demo.config)
    for label in ("01 · Déposer", f"03 · {ui.STEP_FIND_OFFERS}"):
        assert label in config
    assert "Rechercher</div>" not in config
    assert "Offres d&#x27;emploi" in config or "Offres d'emploi" in config


def test_advice_notice_shows_once_with_the_results_only(ui):
    # Hidden with no result (and when consent is withdrawn: same outputs).
    reset = ui._search_reset_outputs("")
    assert len(reset) == 6 + 4 * ui.MAX_JOB_RESULTS
    assert reset[5]["visible"] is False
    # A single component, above the cards (not one per card).
    notices = [c for c in ui.demo.config["components"] if c.get("props", {}).get("elem_id") == "advice-notice"]
    assert len(notices) == 1
    assert notices[0]["props"]["value"] == ui.ADVICE_NOTICE_MD
