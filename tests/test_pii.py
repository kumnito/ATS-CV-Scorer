"""Données personnelles : masquage et nettoyage de l'intitulé (audit RGPD 2026-12-08).

Données fictives uniquement.
"""

import pytest

from src.core.lexicons import init_lexicons
from src.core.pii import (
    ADDRESS,
    EMAIL,
    NAME,
    PHONE,
    URL,
    clean_job_title,
    has_content,
    identity_free_segments,
    name_pattern,
    scrub,
)

init_lexicons()


# ── scrub : e-mail, URL, téléphone, adresse ──────────────────────────────────


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("alex.martin@example.com", EMAIL),
        ("lina.voss@ example.com", EMAIL),  # space after @ (PDF extraction)
        ("linkedin.com/in/alex-martin-demo", URL),
        ("https://alexmartin.dev/portfolio", URL),
        ("www.alexmartin.fr", URL),
        ("06 00 00 00 00", PHONE),
        ("06.00.00.00.00", PHONE),
        ("+33 (0)6 00 00 00 00", PHONE),
        ("Tél : 0600000000", f"Tél : {PHONE}"),
        ("1 333 555 0000", PHONE),
        ("10 rue Jean Jaurès", ADDRESS),
        ("59170 Croix", ADDRESS),
        ("Croix, 59170", ADDRESS),
        ("55 elm street", ADDRESS),
        ("staten island NY 10310", f"staten island {ADDRESS}"),
    ],
)
def test_scrub_replaces_contact_details(text, expected):
    assert scrub(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Université Lyon 1 2020 - 2022",  # a date range is not a phone
        "2019 - 2023",
        "012016052018 san francisco",  # glued month-year dates (hf corpus)
        "healthcare 022013 122015 conducted",
        "120 couverts par service, 2 000 000 visiteurs",
        "CA de 1 200 000 €",
        "commande 123456789012",
        "API Node.js, Vue.js et ASP.NET, socket.io",
        "Data Analyst - Booking.com",  # capitalised employer, not a link
        "3 cours de yoga par semaine",
        "12 stored procedures PL/SQL",
        "de 10000 clients",
        "github actions, linkedin ads",
    ],
)
def test_scrub_keeps_ordinary_cv_text(text):
    assert scrub(text) == text


def test_scrub_glued_contact_fragments_of_punctuation_free_text():
    text = "deliverables alexmartinresumecom palo alto linkedincominalexmartin"
    assert scrub(text) == f"deliverables {URL} palo alto {URL}"


# ── Nom ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["Data Science", "DevOps", "Health and Fitness", "Business Analyst", None, "Alex"])
def test_name_pattern_rejects_what_is_not_a_person_name(name):
    assert name_pattern(name) is None


def test_name_pattern_masks_the_name_in_any_written_form():
    name_re = name_pattern("Thomas LEFÈVRE")
    for text in ("Thomas LEFÈVRE", "thomas lefevre", "M. Lefèvre", "LEFEVRE"):
        assert NAME in scrub(text, name_re)


def test_name_pattern_leaves_lower_case_common_words():
    # "Sarah PETIT": "petit" as a common word is not the name.
    name_re = name_pattern("Sarah PETIT")
    assert scrub("Service du petit-déjeuner", name_re) == "Service du petit-déjeuner"
    assert scrub("Référente : Mme PETIT", name_re) == f"Référente : Mme {NAME}"


def test_has_content_ignores_placeholders():
    assert not has_content(f"{EMAIL} · {PHONE} · {ADDRESS}")
    assert has_content(f"Data Analyst · {EMAIL}")


# ── Ligne d'intitulé ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Senior Backend Engineer - Lyon, France", "Senior Backend Engineer"),
        ("AI Engineer — IA générative", "AI Engineer — IA générative"),
        ("Data Analyst | alex.martin@example.com | 06 00 00 00 00", "Data Analyst"),
        ("Alex Martin - Data Analyst - Croix", "Data Analyst"),
    ],
)
def test_identity_free_segments(line, expected):
    assert identity_free_segments(line, name_pattern("Alex Martin"), location="Croix") == expected


# ── Nettoyage de job_title ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "name", "expected"),
    [
        # hf corpus: lower-cased, no punctuation, name unknown to header.name
        ("tony almeida devops engineer 1 333 555 7777 tonyhirationcom sf us", "DevOps", "devops engineer sf us"),
        (
            "diana dawa data scientist data scientist 4 years broadbased experience",
            "Data Science",
            "data scientist data scientist years broadbased experience",
        ),
        ("resumepowersamplegmailcom entrylevel oracle database administrator", "Database", "database administrator"),
        # real headers
        ("Jean Dupont - Data Scientist - 06 00 00 00 00", "Jean Dupont", "Data Scientist"),
        ("Jean Dupont Data Scientist", None, "Data Scientist"),
        ("Data Analyst | jean.dupont@example.com | linkedin.com/in/jd", "Jean Dupont", "Data Analyst"),
        ("Maçon N3P2, chef d'équipe", None, "Maçon, chef d'équipe"),
        # unchanged
        ("Conseillère de vente", "Sarah PETIT", "Conseillère de vente"),
        ("Senior Backend Engineer", "Sophie Lambert", "Senior Backend Engineer"),
        ("Ingénieur telecom", None, "Ingénieur telecom"),
        # nothing left
        ("06 00 00 00 00", None, None),
        (None, None, None),
    ],
)
def test_clean_job_title(raw, name, expected):
    assert clean_job_title(raw, name=name) == expected
