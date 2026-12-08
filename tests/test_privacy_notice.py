"""Encart d'information affiché avant le dépôt du CV (audit RGPD 2026-12-08)."""

from src.ui.privacy_notice import CONSENT_LABEL, PRIVACY_DETAILS_MD, PRIVACY_SUMMARY_MD

_RECIPIENTS = ("Anthropic", "Hugging Face", "Adzuna", "Jooble", "France Travail")


def test_notice_names_every_recipient():
    for recipient in _RECIPIENTS:
        assert recipient in PRIVACY_DETAILS_MD
        assert recipient in CONSENT_LABEL


def test_notice_states_transfer_retention_and_rights():
    assert "États-Unis" in PRIVACY_SUMMARY_MD
    assert "États-Unis" in PRIVACY_DETAILS_MD
    assert "30 jours" in PRIVACY_DETAILS_MD
    assert "supprimé juste après l'extraction" in PRIVACY_DETAILS_MD
    assert "CNIL" in PRIVACY_DETAILS_MD
    assert "retrait" in PRIVACY_DETAILS_MD


def test_notice_keeps_markers_for_the_controller():
    # Base légale et contact : à remplir par le responsable du traitement.
    assert PRIVACY_DETAILS_MD.count("[À VALIDER") >= 3


def test_notice_matches_the_pseudonymised_flow():
    # Lot B : coordonnées retirées avant l'envoi à Claude (cv_evidence.pseudonymize_lines).
    for text in (PRIVACY_SUMMARY_MD, PRIVACY_DETAILS_MD):
        assert "coordonnées comprises" not in text
        assert "coordonnées retirées avant l'envoi" in text
    for placeholder in ("[E-MAIL]", "[TÉL]", "[URL]", "[ADRESSE]", "[NOM]"):
        assert placeholder in PRIVACY_DETAILS_MD
    assert "Anthropic Ireland Limited" in CONSENT_LABEL
    assert "https://www.cnil.fr" in PRIVACY_DETAILS_MD
