"""Encart d'information affiché avant le dépôt du CV (audit RGPD 2026-12-08)."""

from src.ui.privacy_notice import (
    ADVICE_NOTICE_MD,
    CONSENT_LABEL,
    CONSENT_REQUIRED_MD,
    PRIVACY_DETAILS_MD,
    PRIVACY_SUMMARY_MD,
)

_RECIPIENTS = ("Anthropic", "Hugging Face", "Adzuna", "Jooble", "France Travail")


def test_notice_names_every_recipient():
    for recipient in _RECIPIENTS:
        assert recipient in PRIVACY_DETAILS_MD


def test_consent_box_refers_to_the_conditions_without_overstating_claude():
    # Sending to Claude is not systematic (title if the job is not recognised,
    # CV text only on request): the box does not claim it, the conditions
    # next to it and the notice at the time of the action do (2026-12-11).
    assert CONSENT_LABEL.replace("\u2060", "") == (
        "J'accepte que mon CV soit analysé et utilisé pour chercher des offres "
        "d'emploi, selon les conditions ci-contre."
    )
    assert "Anthropic" not in CONSENT_LABEL
    assert "J'accepte ce traitement" not in CONSENT_REQUIRED_MD
    assert "« J'accepte que mon CV soit analysé… »" in CONSENT_REQUIRED_MD
    assert "« J'accepte que mon CV soit analysé… »" in PRIVACY_DETAILS_MD
    assert "case ci-dessous" not in PRIVACY_DETAILS_MD  # beside it on a computer


def test_advice_notice_at_the_time_of_the_action():
    assert ADVICE_NOTICE_MD == (
        "Le conseil est rédigé par Claude, l'IA d'Anthropic : le texte de votre CV lui "
        "est transmis sans vos coordonnées et traité aux États-Unis."
    )


def test_first_level_is_three_short_points_matching_the_code():
    bullets = [line for line in PRIVACY_SUMMARY_MD.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3
    # PDF deleted after extraction; session analysis erased within the hour.
    assert "supprimé dès sa lecture" in PRIVACY_SUMMARY_MD
    assert "une heure après la fermeture de la page" in PRIVACY_SUMMARY_MD
    assert "une heure au plus après la fermeture de la page" in PRIVACY_DETAILS_MD
    # Claude: title when the job is not recognised, CV without contact details on request.
    assert "si votre métier n'est pas" in PRIVACY_SUMMARY_MD
    assert "sans vos coordonnées seulement si vous demandez" in " ".join(PRIVACY_SUMMARY_MD.split())
    # Job sites: titles and location only (no skills: app.on_search needs a title).
    assert "seuls des intitulés de poste et votre ville" in " ".join(PRIVACY_SUMMARY_MD.split())


def test_notice_states_transfer_retention_and_rights():
    # First level: both transfers to the United States (host, Claude).
    summary = " ".join(PRIVACY_SUMMARY_MD.split())
    assert "hébergeur Hugging Face (États-Unis)" in summary
    assert "Claude, l'IA d'Anthropic (traitement aux États-Unis)" in summary
    assert "États-Unis" in PRIVACY_DETAILS_MD
    assert "clauses contractuelles types" in PRIVACY_DETAILS_MD
    assert "30 jours" in PRIVACY_DETAILS_MD
    assert "supprimé juste après l'extraction" in PRIVACY_DETAILS_MD
    assert "CNIL" in PRIVACY_DETAILS_MD
    assert "retrait" in PRIVACY_DETAILS_MD


def test_notice_has_no_pending_marker():
    for text in (PRIVACY_SUMMARY_MD, PRIVACY_DETAILS_MD, CONSENT_LABEL, ADVICE_NOTICE_MD):
        assert "VALIDER" not in text


def test_notice_names_controller_contact_and_legal_basis():
    # Contact donné deux fois : responsable du traitement et exercice des droits.
    assert PRIVACY_DETAILS_MD.count("mailto:kumnito@gmail.com") == 2
    assert "Kumnito PEN" in PRIVACY_DETAILS_MD
    assert "consentement (article 6.1.a du RGPD)" in PRIVACY_DETAILS_MD


def test_notice_states_jooble_is_opt_in():
    # Jooble désactivée par défaut (job_providers.defaults) : l'encart le dit.
    assert "Jooble** (siège en Ukraine)" in PRIVACY_DETAILS_MD
    assert "désactivée par défaut" in PRIVACY_DETAILS_MD


def _transfers_section() -> str:
    transfers = PRIVACY_DETAILS_MD.split("**Transferts hors de l'Union européenne :**")[1]
    return transfers.split("**Durées de conservation :**")[0]


def test_notice_lists_every_transfer_outside_the_eu():
    # Article 13.1.f : tous les transferts, avec ou sans garantie.
    assert (
        "hébergeur de l'application, établi aux États-Unis ; le fichier PDF y est traité "
        "le temps de l'extraction puis supprimé"
    ) in PRIVACY_DETAILS_MD
    transfers = " ".join(_transfers_section().split())
    for recipient in ("**Anthropic :**", "**Adzuna** (Royaume-Uni)",
                      "**Hugging Face** (États-Unis)", "**Jooble** (Ukraine)"):
        assert recipient in transfers
    assert "aucune garantie contractuelle spécifique n'est conclue à ce jour" in transfers
    assert "pas de décision d'adéquation" in transfers
    assert "aucun transfert tant que vous n'activez pas cette source" in transfers


def test_notice_matches_the_pseudonymised_flow():
    # Lot B : coordonnées retirées avant l'envoi à Claude (cv_evidence.pseudonymize_lines).
    for text in (PRIVACY_SUMMARY_MD, PRIVACY_DETAILS_MD):
        assert "coordonnées comprises" not in text
    assert "coordonnées retirées avant l'envoi" in PRIVACY_DETAILS_MD
    for placeholder in ("[E-MAIL]", "[TÉL]", "[URL]", "[ADRESSE]", "[NOM]"):
        assert placeholder in PRIVACY_DETAILS_MD
    assert "Anthropic Ireland Limited" in PRIVACY_DETAILS_MD
    assert "https://www.cnil.fr" in PRIVACY_DETAILS_MD


def test_notice_states_equivalent_titles_and_jooble_first_title_only():
    # Lot 5: several titles may leave, from an internal list, never from the CV.

    assert "intitulés équivalents" in PRIVACY_DETAILS_MD
    assert "liste interne de métiers" in PRIVACY_DETAILS_MD
    assert "**le premier intitulé seulement**" in PRIVACY_DETAILS_MD
    assert "une heure en mémoire du serveur" in PRIVACY_DETAILS_MD


# Mention exigée par ESCO (FAQ d'ESCO, décision 2011/833/UE) : phrase anglaise exacte.
ESCO_REQUIRED = "This service uses the ESCO classification of the European Commission."


def test_esco_attribution_is_the_exact_required_sentence():
    from src.ui.privacy_notice import ESCO_ATTRIBUTION_EN, ESCO_ATTRIBUTION_FR, esco_notice_html

    assert ESCO_ATTRIBUTION_EN == ESCO_REQUIRED
    assert ESCO_ATTRIBUTION_FR == (
        "Ce service utilise la classification ESCO de la Commission européenne (version adaptée)."
    )
    html = esco_notice_html()
    assert f'<span lang="en">{ESCO_REQUIRED}</span>' in html
    assert html.index(ESCO_REQUIRED) < html.index(ESCO_ATTRIBUTION_FR)


def test_esco_attribution_is_in_the_page():
    import json

    import app

    config = json.dumps(app.demo.config, ensure_ascii=False, default=str)
    assert ESCO_REQUIRED in config
    notice = [c for c in app.demo.config["components"] if c.get("props", {}).get("elem_id") == "esco-notice"]
    assert len(notice) == 1 and notice[0]["props"].get("visible", True) is not False
