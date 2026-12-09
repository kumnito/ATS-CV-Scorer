import pytest

from src.core.lexicons import init_lexicons

init_lexicons()

from src.core.sector_registry import ALL_PROFILES  # noqa: E402
from src.services.title_expansion import (  # noqa: E402
    MAX_SEARCH_TITLES,
    TITLE_MATCH_MIN,
    TitlePlan,
    build_title_plan,
    clean_search_title,
    equivalent_titles,
    is_english,
    plan_from_selection,
    split_titles,
)


def _nearest(profile_id, sim=1.0):
    return lambda title: (profile_id, sim)


# ── split_titles / clean_search_title ───────────────────────────────────────

@pytest.mark.parametrize(
    "title, expected",
    [
        ("Cuisinier, chef de partie", ["Cuisinier", "chef de partie"]),
        ("Comptable / Assistant administratif", ["Comptable", "Assistant administratif"]),
        ("Vendeur ou conseiller de vente", ["Vendeur", "conseiller de vente"]),
        ("ML Engineer - ACME", ["ML Engineer"]),          # company, not a title
        ("Data Analyst, Groupe Casino", ["Data Analyst"]),
        ("Senior Data Scientist", ["Data Scientist"]),
        ("AI Engineer", ["AI Engineer"]),
        ("Data Analyst, data analyst", ["Data Analyst"]),  # duplicate (case)
        ("", []),
    ],
)
def test_split_titles(title, expected):
    assert split_titles(title) == expected


def test_split_titles_keeps_two_at_most():
    assert len(split_titles("Cuisinier, chef de partie, commis de cuisine")) == 2


def test_clean_search_title_strips_seniority_and_company():
    assert clean_search_title("ML Engineer Junior") == "ML Engineer"
    assert clean_search_title("Conseiller de vente Sandro") == "Conseiller de vente"


# ── language ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("title", ["ingénieur IA", "ingénieur machine learning", "aide-soignant",
                                   "assistant social", "manager rayon", "Comptable", "SRE"])
def test_french_titles(title):
    assert not is_english(title)


@pytest.mark.parametrize("title", ["Machine Learning Engineer", "registered nurse", "cook",
                                   "accountant", "nursing assistant", "social worker"])
def test_english_titles(title):
    assert is_english(title)


# ── equivalent_titles ───────────────────────────────────────────────────────

def test_ml_engineer_equivalents_french_first_ingenieur_ia_leading():
    eq = equivalent_titles(["AI Engineer"], ALL_PROFILES["ml_engineer"])
    assert eq[0] == "ingénieur IA"
    french = [t for t in eq if not is_english(t)]
    assert eq[: len(french)] == french  # French first, then English


def test_no_english_alias_outside_it_and_digital():
    for pid in ("comptable", "infirmier", "cuisinier", "aide_soignant", "macon"):
        assert not any(is_english(t) for t in equivalent_titles(["x"], ALL_PROFILES[pid])), pid


def test_aliases_including_a_kept_title_are_dropped():
    # "comptable général" ⊇ "comptable": a subset of the offers already found.
    assert equivalent_titles(["Comptable"], ALL_PROFILES["comptable"]) == []


def test_two_letter_acronyms_are_dropped():
    assert "rn" not in [t.lower() for t in equivalent_titles(["x"], ALL_PROFILES["infirmier"])]


# ── build_title_plan ────────────────────────────────────────────────────────

def test_plan_caps_titles_and_puts_the_cv_title_first():
    plan = build_title_plan("AI Engineer", _nearest("ml_engineer"))
    assert plan.primary == ["AI Engineer"]
    assert len(plan.all) == MAX_SEARCH_TITLES
    assert plan.equivalents[0] == "ingénieur IA"
    assert plan.profile_id == "ml_engineer"


def test_plan_split_title_keeps_room_for_fewer_equivalents():
    plan = build_title_plan("Cuisinier, chef de partie", _nearest("cuisinier"))
    assert plan.primary == ["Cuisinier", "chef de partie"]
    assert len(plan.all) <= MAX_SEARCH_TITLES
    assert "commis de cuisine" in plan.equivalents


def test_plan_without_equivalent_below_the_threshold():
    plan = build_title_plan("Pilote de ligne", _nearest("ml_engineer", TITLE_MATCH_MIN - 0.01))
    assert plan == TitlePlan(primary=["Pilote de ligne"], similarity=TITLE_MATCH_MIN - 0.01)


def test_plan_without_nearest_or_title():
    assert build_title_plan("Data Analyst").equivalents == []
    assert build_title_plan("", _nearest("ml_engineer")).all == []


def test_plan_ignores_the_generic_profile():
    assert build_title_plan("Data Analyst", _nearest("non_detecte")).equivalents == []


# ── plan_from_selection (UI tags) ───────────────────────────────────────────

def test_selection_keeps_suggested_equivalents_adaptive_and_user_tags_primary():
    plan = plan_from_selection(
        ["AI Engineer", "ingénieur IA", "Data Scientist"], known_equivalents=["ingénieur IA", "ML engineer"]
    )
    assert plan.primary == ["AI Engineer", "Data Scientist"]
    assert plan.equivalents == ["ingénieur IA"]


def test_selection_of_equivalents_only_makes_them_primary():
    plan = plan_from_selection(["ingénieur IA"], known_equivalents=["Ingénieur IA"])
    assert plan.primary == ["ingénieur IA"] and plan.equivalents == []


def test_selection_is_cleaned_deduplicated_and_capped():
    plan = plan_from_selection(
        ["Senior Data Analyst", "data analyst", " ", "A Engineer", "B Engineer", "C Engineer", "D Engineer"],
        known_equivalents=[],
    )
    assert plan.all[0] == "Data Analyst"
    assert len(plan.all) == MAX_SEARCH_TITLES


# ── nearest profile by title (real MiniLM) ──────────────────────────────────

@pytest.fixture(scope="module")
def detector():
    from src.services.sector_detector import SectorDetector

    return SectorDetector()


@pytest.mark.parametrize(
    "title, profile_id",
    [("AI Engineer", "ml_engineer"), ("Comptable", "comptable"), ("Infirmier", "infirmier"),
     ("Cuisinier", "cuisinier")],
)
def test_nearest_profile_by_title(detector, title, profile_id):
    pid, sim = detector.nearest_profile_by_title(title)
    assert pid == profile_id and sim >= TITLE_MATCH_MIN


def test_nearest_profile_by_title_empty(detector):
    assert detector.nearest_profile_by_title("  ") == (None, 0.0)


# ── un intitulé anglais garanti pour l'informatique et le numérique ─────────

def test_it_jobs_keep_one_place_for_their_most_common_english_title():
    plan = build_title_plan("AI Engineer", _nearest("ml_engineer"))
    assert plan.all == ["AI Engineer", "ingénieur IA", "ingénieur machine learning",
                        "Machine Learning Engineer"]


def test_french_title_gets_the_english_anchor_last():
    plan = build_title_plan("Analyste de données", _nearest("data_analyst"))
    assert plan.equivalents[-1] == "Data Analyst"
    assert all(not is_english(t) for t in plan.equivalents[:-1])


def test_no_extra_english_title_when_the_cv_title_is_the_anchor():
    plan = build_title_plan("Data Analyst", _nearest("data_analyst"))
    assert plan.equivalents == ["analyste de données", "analyste BI", "chargé d'études statistiques"]


def test_anchor_kept_with_a_single_free_place():
    eq = equivalent_titles(["AI Engineer", "Data Scientist"], ALL_PROFILES["ml_engineer"], slots=1)
    assert eq == ["Machine Learning Engineer"]


def test_no_english_anchor_outside_it_and_digital():
    from src.services.title_expansion import english_anchor

    assert english_anchor(ALL_PROFILES["infirmier"]) is None
    assert english_anchor(ALL_PROFILES["devops"]) == "DevOps engineer"
    assert english_anchor(ALL_PROFILES["ml_engineer"]) == "Machine Learning Engineer"


def test_suggestion_offered_only_with_a_title_and_a_free_place():
    from src.services.title_expansion import can_suggest_titles

    assert not can_suggest_titles([])
    assert not can_suggest_titles(["  "])
    assert can_suggest_titles(["Infirmier"])
    assert not can_suggest_titles(["a", "b", "c", "d"])
