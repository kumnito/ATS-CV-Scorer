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


def test_notice_has_no_pending_marker():
    for text in (PRIVACY_SUMMARY_MD, PRIVACY_DETAILS_MD, CONSENT_LABEL):
        assert "VALIDER" not in text


def test_notice_names_controller_contact_and_legal_basis():
    # Contact donné deux fois : responsable du traitement et exercice des droits.
    assert PRIVACY_DETAILS_MD.count("mailto:kumnito@gmail.com") == 2
    assert "Kumnito PEN" in PRIVACY_DETAILS_MD
    assert "consentement (article 6.1.a du RGPD)" in PRIVACY_DETAILS_MD


def test_notice_states_jooble_is_opt_in():
    # Jooble désactivée par défaut (job_providers.defaults) : l'encart le dit.
    for text in (PRIVACY_SUMMARY_MD, PRIVACY_DETAILS_MD):
        assert "Jooble** (siège en Ukraine)" in text
        assert "désactivée par défaut" in text
    assert "Jooble si j'active cette source" in CONSENT_LABEL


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
        assert "coordonnées retirées avant l'envoi" in text
    for placeholder in ("[E-MAIL]", "[TÉL]", "[URL]", "[ADRESSE]", "[NOM]"):
        assert placeholder in PRIVACY_DETAILS_MD
    assert "Anthropic Ireland Limited" in CONSENT_LABEL
    assert "https://www.cnil.fr" in PRIVACY_DETAILS_MD


def test_notice_states_equivalent_titles_and_jooble_first_title_only():
    # Lot 5: several titles may leave, from an internal list, never from the CV.

    for text in (PRIVACY_SUMMARY_MD, PRIVACY_DETAILS_MD):
        assert "intitulés équivalents" in text
        assert "liste interne de métiers" in text
    assert "premier intitulé" in PRIVACY_SUMMARY_MD
    assert "**le premier intitulé seulement**" in PRIVACY_DETAILS_MD
    assert "une heure en mémoire du serveur" in PRIVACY_DETAILS_MD
