import numpy as np
import pytest

from src.core.schemas import NormalizedCV
from src.services.semantic_scorer import (
    SemanticScorer,
    _build_result,
    _chunk_texts,
    _encode_chunked,
    _extract_jd_keywords,
)


@pytest.fixture(scope="module")
def scorer() -> SemanticScorer:
    return SemanticScorer()


def _parsed_cv(raw_text: str) -> NormalizedCV:
    return NormalizedCV(
        raw_text=raw_text,
        sections={"experience": "...", "education": "...", "skills": "python docker"},
        skills_flat=["python", "docker"],
    )


def test_score_returns_overall_score_in_range(scorer):
    cv = _parsed_cv("Python developer with machine learning experience.")
    result = scorer.score(cv, "We are looking for a Python developer with ML skills.")
    assert 0 <= result.overall_score <= 100


def test_score_with_precomputed_embedding_matches_default(scorer):
    cv = _parsed_cv("Python developer with machine learning experience.")
    jd = "We are looking for a Python developer with ML skills."

    cv_embedding = scorer.encode_cv(cv.raw_text)
    result_with_cache = scorer.score(cv, jd, cv_embedding=cv_embedding)
    result_default = scorer.score(cv, jd)

    assert result_with_cache.breakdown.semantic_similarity == pytest.approx(
        result_default.breakdown.semantic_similarity
    )


def test_score_many_matches_individual_scores(scorer):
    cv = _parsed_cv("Python developer with machine learning experience.")
    descriptions = [
        "We are looking for a Python developer with ML skills.",
        "Looking for a chef de cuisine with 5 years experience.",
    ]

    cv_embedding = scorer.encode_cv(cv.raw_text)
    batch_results = scorer.score_many(cv, descriptions, cv_embedding=cv_embedding)
    individual_results = [scorer.score(cv, jd, cv_embedding=cv_embedding) for jd in descriptions]

    assert len(batch_results) == 2
    for batch, individual in zip(batch_results, individual_results):
        assert batch.breakdown.semantic_similarity == pytest.approx(
            individual.breakdown.semantic_similarity
        )
        assert batch.overall_score == pytest.approx(individual.overall_score)


def test_score_many_empty_descriptions_returns_empty_list(scorer):
    cv = _parsed_cv("Python developer.")
    assert scorer.score_many(cv, []) == []


def test_truncation_handles_text_longer_than_max_seq_length(scorer):
    long_text = " ".join(["python"] * 1000)
    cv = _parsed_cv(long_text)
    result = scorer.score(cv, "Python developer wanted.")
    assert 0 <= result.overall_score <= 100


# ---------------------------------------------------------------------------
# Keyword extraction (lot 3, H3)
# ---------------------------------------------------------------------------

_FR_OFFER = (
    "Nous recherchons un aide-soignant pour notre service de soins palliatifs. "
    "Vous assurez les soins d'hygiène et de confort des patients, en lien avec "
    "l'équipe soignante. Poste en CDI, temps plein. Expérience souhaitée."
)


def test_extract_jd_keywords_drops_french_stop_words_and_boilerplate():
    keywords = _extract_jd_keywords(_FR_OFFER)
    assert {"soins", "aide-soignant", "palliatifs", "patients"} <= set(keywords)
    assert not {"nous", "pour", "notre", "les", "des", "vous", "avec"} & set(keywords)
    assert not {"poste", "cdi", "temps", "plein", "expérience"} & set(keywords)


def test_extract_jd_keywords_drops_generic_job_ad_words():
    """Lot 4c: words of any offer, a source of false violations in the AI feedback."""
    offer = (
        "Vos compétences : maîtrise des outils de suivi, mise à jour quotidienne des plannings, "
        "capacité à travailler sur plusieurs projets. Compétences en comptabilité fournisseurs, "
        "outils comptables, projets de clôture, rapprochements bancaires quotidiens."
    )
    keywords = set(_extract_jd_keywords(offer))
    assert {"comptabilité", "fournisseurs", "plannings", "rapprochements"} <= keywords
    generic = {"compétences", "outils", "jour", "quotidienne", "quotidiens", "capacité", "travailler", "projets"}
    assert not generic & keywords
    # Names part of the job in some offers ("environnement technique"): kept.
    assert "environnement" in _extract_jd_keywords("Environnement technique : Linux. Environnement cloud.")


def test_extract_jd_keywords_keeps_accents_and_merges_spellings():
    keywords = _extract_jd_keywords("Développeur Python. Développeur web. Developpeur junior.")
    assert keywords[0] == "développeur"
    assert "developpeur" not in keywords
    assert "hygiène" in _extract_jd_keywords(_FR_OFFER)


def test_extract_jd_keywords_excludes_company_name():
    jd = "Staffmatch recrute un infirmier. Staffmatch accompagne les infirmiers en mission."
    assert "staffmatch" in _extract_jd_keywords(jd)
    assert "staffmatch" not in _extract_jd_keywords(jd, company="STAFFMATCH FRANCE 5")


def test_extract_jd_keywords_keeps_tech_tokens():
    keywords = _extract_jd_keywords("Stack : C++, Node.js, Power BI. Maîtrise de C++ et Node.js.")
    assert {"c++", "node.js", "power"} <= set(keywords)


def test_keyword_match_uses_whole_words_and_ignores_accents():
    cv = _parsed_cv("Developpeur JavaScript, soins palliatifs")
    result = _build_result(cv, "Développeur Java. Développeur soins.", semantic=0.5)
    assert "développeur" in result.matched_keywords  # accents ignored
    assert "soins" in result.matched_keywords
    assert "java" in result.missing_keywords  # "javascript" is not "java"


def test_keyword_score_is_neutral_without_keywords():
    result = _build_result(_parsed_cv("Python"), "Le la les.", semantic=0.0)
    assert result.breakdown.keyword_match == 50.0


# ---------------------------------------------------------------------------
# Chunked encoding (lot 3, H1)
# ---------------------------------------------------------------------------


def _n_tokens(scorer, text: str) -> int:
    return len(scorer.model.tokenizer.encode(text, add_special_tokens=False, verbose=False))


def test_short_text_is_a_single_chunk(scorer):
    text = "Python developer with machine learning experience."
    assert _chunk_texts(scorer.model, text) == [text.lower()]


def test_long_text_is_split_into_overlapping_windows_covering_the_end(scorer):
    text = " ".join(f"mot{i}" for i in range(400))
    chunks = _chunk_texts(scorer.model, text)
    window = scorer.model.max_seq_length - 2
    assert len(chunks) > 1
    assert all(_n_tokens(scorer, c) <= window for c in chunks)
    assert chunks[-1].endswith("mot399")


def test_short_text_embedding_matches_plain_encoding(scorer):
    text = "Python developer with machine learning experience."
    plain = scorer.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
    np.testing.assert_allclose(_encode_chunked(scorer.model, [text])[0], plain, atol=1e-5)


_COMPANY_INTRO = "Entreprise familiale fondée en 1990, implantée en Normandie. " * 30


def test_offer_content_beyond_truncation_point_changes_the_score(scorer):
    """H1 regression: an offer's text after its first 254 tokens used to be ignored."""
    assert _n_tokens(scorer, _COMPANY_INTRO) > scorer.model.max_seq_length
    cv = _parsed_cv("Infirmier diplômé d'État : soins, pansements, perfusions, patients.")
    nurse_offer = _COMPANY_INTRO + "Nous recrutons un infirmier : soins, pansements, perfusions."
    dev_offer = _COMPANY_INTRO + "Nous recrutons un développeur Python : API, Docker, PostgreSQL."
    nurse, dev = scorer.score_many(cv, [nurse_offer, dev_offer])
    assert nurse.breakdown.semantic_similarity > dev.breakdown.semantic_similarity


def test_cv_is_encoded_on_its_first_window(scorer):
    """The CV head (title, summary, latest job) carries the job; its tail is
    left to the keyword score (_CV_MAX_CHUNKS = 1)."""
    head = "Infirmier diplômé d'État, soins, pansements. " * 40
    assert _n_tokens(scorer, head) > scorer.model.max_seq_length
    with_tail = scorer.encode_cv(head + "Développeur Python, Docker, PostgreSQL.")
    np.testing.assert_allclose(with_tail, scorer.encode_cv(head), atol=1e-5)


def test_score_passes_company_name_like_score_many(scorer):
    cv = _parsed_cv("Infirmier en soins palliatifs")
    jd = "Staffmatch recrute un infirmier. Staffmatch, soins palliatifs."
    single = scorer.score(cv, jd, company_name="Staffmatch")
    batch = scorer.score_many(cv, [jd], company_names=["Staffmatch"])[0]
    assert "staffmatch" not in single.missing_keywords
    assert single.overall_score == pytest.approx(batch.overall_score)


# ---------------------------------------------------------------------------
# overall_score = semantic + keywords (lot 3), structure informative only
# ---------------------------------------------------------------------------


def test_overall_score_ignores_cv_structure():
    jd = "Infirmier en soins palliatifs, pansements et perfusions."
    full = _parsed_cv("Infirmier soins palliatifs pansements")
    bare = full.model_copy(update={"sections": {}, "skills_flat": []})
    r_full = _build_result(full, jd, semantic=0.6)
    r_bare = _build_result(bare, jd, semantic=0.6)
    assert r_full.breakdown.structure_completeness > r_bare.breakdown.structure_completeness
    assert r_full.overall_score == r_bare.overall_score


def test_overall_score_keeps_the_35_40_ratio_on_a_0_100_scale():
    result = _build_result(_parsed_cv("Infirmier"), "Infirmier infirmier comptable.", semantic=0.6)
    sem, kw = 0.6, result.breakdown.keyword_match / 100
    assert result.overall_score == pytest.approx((sem * 35 + kw * 40) / 75 * 100, abs=0.06)
