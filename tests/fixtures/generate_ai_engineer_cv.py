"""Generates the lot-4 acceptance fixture: a synthetic AI Engineer CV + offer.

Usage: python tests/fixtures/generate_ai_engineer_cv.py

Reproduces the case seen in production (fictitious data, no personal data):
an AI Engineer profile whose MLOps / LLM tooling (Docker, Airflow, MLflow,
Prometheus, Grafana, Evidently, LangChain, LangGraph) is only cited in a
training course and in the skills list, with two projects:
  1. semantic CV scoring (MiniLM) with LLM feedback and 396 tests;
  2. an assistant with semantic search (bge-m3) behind a LiteLLM gateway,
     answer generation not coded.
Facing a generative-AI AI Engineer offer (RAG, agents, RAGAS, production),
the rewrite verifier must block the invented claims the feedback produced.

Outputs:
  synth_ai_engineer_genai.pdf     — single column, native text (reportlab)
  ai_engineer_genai_offer.txt     — the job offer
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

FIXTURES = Path(__file__).parent
X = 50.0

CV: list[tuple[str, str]] = [
    # (style, text) — style: name | title | heading | text | bullet
    ("name", "Sam Leroy"),
    ("title", "AI Engineer — IA générative"),
    ("text", "sam.leroy@example.com | Lille, France"),
    ("heading", "PROFIL"),
    ("text", "AI Engineer en reconversion, formé au Machine Learning Engineering."),
    ("text", "Je conçois des applications NLP qui combinent recherche sémantique et LLM."),
    ("heading", "PROJETS"),
    ("bold", "ATS CV Scorer — scoring sémantique de CV"),
    ("bullet", "Scoring sémantique CV / offre avec MiniLM et feedback LLM via l'API Claude"),
    ("bullet", "Interface Gradio et API FastAPI, 396 tests automatisés (pytest)"),
    ("bullet", "Détection sectorielle sur 134 profils métiers"),
    ("bold", "Assistant documentaire — recherche sémantique"),
    ("bullet", "Recherche sémantique avec embeddings bge-m3 sur une base documentaire"),
    ("bullet", "Passerelle LiteLLM vers plusieurs modèles de langage"),
    ("bullet", "Génération des réponses non codée à ce stade"),
    ("heading", "EXPÉRIENCE PROFESSIONNELLE"),
    ("bold", "Technicien support informatique — Société Fictive SA"),
    ("text", "2016 – 2024"),
    ("bullet", "Support de niveau 2 pour 300 utilisateurs"),
    ("bullet", "Rédaction de procédures internes et formation des nouveaux arrivants"),
    ("heading", "FORMATION"),
    ("bold", "Bootcamp Machine Learning Engineer — École fictive (5 mois)"),
    ("text", "2025 – 2026"),
    ("bullet", "Modules MLOps : Docker, Airflow, MLflow, Prometheus, Grafana, Evidently"),
    ("bullet", "Module LLM : LangChain, LangGraph"),
    ("bold", "BTS Services informatiques aux organisations — Lycée fictif"),
    ("text", "2014 – 2016"),
    ("heading", "COMPÉTENCES"),
    ("text", "Python, SQL, FastAPI, Gradio, pytest, sentence-transformers, Git"),
    ("text", "Docker, Airflow, MLflow, Prometheus, Grafana, Evidently, LangChain, LangGraph"),
    ("heading", "LANGUES"),
    ("text", "Français (natif), Anglais (B2)"),
]

OFFER = """AI Engineer – IA générative (H/F)

NovaData, éditeur fictif de logiciels pour l'assurance, recrute un AI Engineer \
pour son équipe IA générative à Lille.

Vos missions
- Concevoir et déployer en production des pipelines RAG et des agents IA à partir des besoins métier.
- Construire des agents avec LangChain et LangGraph, connectés aux outils internes.
- Mettre en place l'évaluation des pipelines RAG avec RAGAS : pertinence, fidélité, latence et coût.
- Industrialiser les solutions : conteneurs Docker, CI/CD, observabilité (Prometheus, Grafana).
- Suivre la qualité des agents en production et itérer avec les équipes métier.

Profil recherché
- Première expérience en IA générative : RAG, agents, prompt engineering.
- Maîtrise de Python, FastAPI et des bases vectorielles (PostgreSQL, pgvector).
- Pratique de l'évaluation RAG (RAGAS ou équivalent) et du déploiement en production.
- Sens du terrain et goût pour les besoins métier concrets.
"""

_STYLES = {
    "name": ("Helvetica-Bold", 18, 26),
    "title": ("Helvetica", 12, 18),
    "heading": ("Helvetica-Bold", 12, 22),
    "bold": ("Helvetica-Bold", 10, 15),
    "text": ("Helvetica", 10, 14),
    "bullet": ("Helvetica", 10, 14),
}


def generate() -> None:
    path = FIXTURES / "synth_ai_engineer_genai.pdf"
    # invariant: no creation date in the file, so regenerating gives the same bytes
    c = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    c.setTitle("Synthetic CV — AI Engineer")
    y = A4[1] - 60
    for style, text in CV:
        font, size, leading = _STYLES[style]
        if style == "heading":
            y -= 6
        c.setFont(font, size)
        c.drawString(X, y, f"- {text}" if style == "bullet" else text)
        y -= leading
    c.save()
    (FIXTURES / "ai_engineer_genai_offer.txt").write_text(OFFER, encoding="utf-8")
    print(f"Generated {path.name} and ai_engineer_genai_offer.txt")


if __name__ == "__main__":
    generate()
