"""Bullets and symbols of standard PDF fonts (lot 4c-bis).

Real case (cv_v6, generated with ReportLab in Helvetica): "•" was read
"(cid:127)" and "→", drawn from the Symbol font, was read "fi". Both showed in
the "Avant" text of the AI feedback, and polluted the CV text of the score.
"""

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from src.core.pdf_glyphs import repair_char
from src.services.claude_feedback import _clean_text
from src.services.cv_transformer import CVTransformer


@pytest.mark.parametrize(
    "text, font, expected",
    [
        ("(cid:127)", "Helvetica", "•"),       # unused WinAnsi code → bullet
        ("ﬁ", "Symbol", "→"),                   # Symbol 0xAE read through StandardEncoding
        ("‹", "Symbol", "←"),
        ("(cid:222)", "Symbol", "⇒"),
        ("£", "Symbol", "≤"),
        ("a", "Symbol", "α"),
        ("3", "ZapfDingbats", "✓"),
        ("H", "ZapfDingbats", "★"),
        ("(cid:228)", "ZapfDingbats", "➤"),
        ("a", "Helvetica", "a"),                # ordinary text untouched
        ("é", "Helvetica-Bold", "é"),
        ("(cid:127)", "ABCDEF+Arial", "(cid:127)"),  # embedded font: its own encoding
        ("ﬁ", "ABCDEF+Symbol", "ﬁ"),
    ],
)
def test_repair_char(text, font, expected):
    assert repair_char(text, font) == expected


def _cv_pdf(path) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 800, "Camille Martin")
    c.setFont("Helvetica", 11)
    c.drawString(50, 782, "Data Engineer — Lille")
    y = 750
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "EXPÉRIENCE")
    y -= 20
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "Data Engineer — Société Fictive    2021 – 2024")
    c.setFont("Helvetica", 11)
    bullets = [
        "• Extraction PDF : pdfplumber → OCR Tesseract → Vision LLM pour les documents clients",
        "• Pipeline d'ingestion quotidien des données de ventes vers l'entrepôt PostgreSQL",
        "• Migration des traitements batch vers Airflow → délai de livraison divisé par deux",
        "• Tableaux de bord Power BI pour les équipes commerciales et la direction financière",
        "• Contrôles de qualité des données automatisés sur les flux critiques de facturation",
    ]
    for b in bullets:
        y -= 18
        c.drawString(60, y, b)
    y -= 30
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "FORMATION")
    c.setFont("Helvetica", 11)
    y -= 20
    c.drawString(50, y, "Master Informatique — Université de Lille    2019 – 2021")
    for _ in range(3):
        y -= 18
        c.drawString(60, y, "• Bases de données, systèmes distribués, statistiques et apprentissage automatique")
    y -= 30
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "COMPÉTENCES")
    c.setFont("Helvetica", 11)
    y -= 20
    c.drawString(50, y, "Python, SQL, Airflow, PostgreSQL, Power BI, Docker, Git, Spark, dbt, pandas, Linux")
    c.save()


@pytest.fixture(scope="module")
def reportlab_cv(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "reportlab_symbols.pdf"
    _cv_pdf(path)
    return CVTransformer().transform(str(path), allow_vision=False)


def test_reportlab_bullets_and_arrows_are_read_correctly(reportlab_cv):
    texts = [ln.text for ln in reportlab_cv.section_lines]
    assert "• Extraction PDF : pdfplumber → OCR Tesseract → Vision LLM pour les documents clients" in texts
    assert "• Migration des traitements batch vers Airflow → délai de livraison divisé par deux" in texts
    for text in (reportlab_cv.raw_text, *texts):
        assert "(cid:" not in text
        assert "ﬁ" not in text and " fi " not in f" {text} "


def test_reportlab_bullets_start_experience_bullets(reportlab_cv):
    """The repaired "•" is a bullet again: the score and the sections see it."""
    bullets = [b for e in reportlab_cv.experience for b in e.bullets]
    assert any(b.startswith("Extraction PDF : pdfplumber → OCR") for b in bullets)


def test_display_drops_what_extraction_could_not_repair():
    assert _clean_text("(cid:12) Extraction PDF : OCR") == "Extraction PDF : OCR"
