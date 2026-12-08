import re
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from spacy.lang.en.stop_words import STOP_WORDS as EN_STOP_WORDS
from spacy.lang.fr.stop_words import STOP_WORDS as FR_STOP_WORDS

from src.core.schemas import NormalizedCV, ScoreBreakdown, ScoringResult
from src.core.text_norm import WORD_RE, fold

# Keyword extraction (lot 3, H3). Words are compared accent- and case-folded
# ("Développeur" == "developpeur"), so the stop lists are folded too.
_TOP_KEYWORDS = 40
_MIN_KEYWORD_LEN = 3
_WORD_RE = WORD_RE
# Job-ad boilerplate: present in almost every offer, says nothing about the job.
# Measured on the lot-3 French set: removing it raises the keyword-score AUC
# from 0.864 to 0.895 on the out-of-sample pool.
_JOB_AD_STOP_WORDS = {
    "poste", "postes", "profil", "mission", "missions", "entreprise", "societe", "candidat",
    "candidate", "candidats", "candidature", "recrute", "recrutons", "recrutement",
    "recherchons", "recherche", "rejoindre", "rejoignez", "offre", "contrat", "cdi", "cdd",
    "interim", "temps", "plein", "partiel", "salaire", "remuneration", "horaires", "heures",
    "semaine", "mois", "ans", "annee", "annees", "experience", "experiences", "souhaitee",
    "souhaite", "exigee", "exige", "debutant", "accepte", "acceptee", "avantages", "prime",
    "primes", "mutuelle", "sein", "agence", "groupe", "job", "role", "position", "company",
    "team", "salary", "benefits", "years",
    # Lot 4c: generic words of offers ("vos compétences", "nos projets", "outils
    # de suivi", "mise à jour", "capacité à travailler en équipe"). The AI
    # feedback checks its text against these keywords: in the recette they
    # caused most JD_KEYWORD_ABSENT / STRENGTH_UNSUPPORTED and regenerations.
    # Overall-score AUC (calibration / out-of-sample pool): 0.956 / 0.916 →
    # 0.961 / 0.920. "environnement" is left out: it names part of the job in
    # some offers ("environnement technique", "hygiène et environnement"), and
    # adding it lowered the calibration AUC to 0.948.
    "competence", "competences", "projet", "projets", "outil", "outils", "jour", "jours",
    "travailler", "capacite", "capacites", "quotidien", "quotidienne", "quotidiens",
    "quotidiennes",
}  # fmt: skip

# Chunked encoding (lot 3, H1). MiniLM reads at most max_seq_length (256)
# tokens: [CLS] + 254 content tokens + [SEP]. Longer offers are split into
# windows of 254 tokens overlapping by half, each window is encoded, and the
# L2-normalised mean of the window embeddings represents the whole offer:
# offers often open on a company presentation, and the job itself used to be
# cut off.
# The CV keeps its first window only (_CV_MAX_CHUNKS = 1). Measured on the
# lot-3 French set (semantic AUC, calibration / out-of-sample pool):
#   truncation both sides       0.772 / 0.865
#   chunk mean both sides       0.870 / 0.827   ← CV tail (education,
#   CV first window, offer mean 0.873 / 0.869     languages…) dilutes its head
# The full CV text still counts through the keyword score.
_CHUNK_OVERLAP = 0.5
_CV_MAX_CHUNKS: int | None = 1  # None = every window of the CV
_ENCODE_BATCH_SIZE = 32


_fold = fold


_STOP_WORDS = {_fold(w) for w in FR_STOP_WORDS | EN_STOP_WORDS} | _JOB_AD_STOP_WORDS

# overall_score (lot 3) = semantic + keywords only, with the former 35/40
# ratio (≈ 46.7 % / 53.3 %). The CV structure used to weigh 25 %: it is the
# same for every offer of a CV, so it only shifted a CV's scores up or down and
# blurred any global threshold (lot-3 French set, AUC on the out-of-sample
# pool: 0.878 with structure, 0.916 without). It is still computed for
# `breakdown.structure_completeness` and shown in the CV quality report.
_W_SEMANTIC = 35
_W_KEYWORD = 40

# Reading marks of overall_score, calibrated on the lot-3 French set (12
# adapted calibration pairs, validated on 124 France Travail offers with ROME
# ground truth; re-measure with benchmarks/measure_scoring.py --fr-set).
# An adapted offer typically scores 28-44 (p10-p90), another one 13-31.
# MATCH_SCORE_MIN: highest score keeping ≥ 90 % of the adapted calibration
#   offers → out-of-sample: keeps 87 % of the adapted offers, rejects 83 % of
#   the others. Used as the job-search filter.
# MATCH_SCORE_GOOD: lowest score above which at least half of the calibration
#   offers are adapted (precision 0.53; 0.49 out-of-sample).
MATCH_SCORE_MIN = 28.5
MATCH_SCORE_GOOD = 33.5

_IMPORTANT_SECTIONS = {"experience", "education", "skills"}
_NICE_SECTIONS = {"summary", "projects", "certifications"}


class SemanticScorer:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from src.core.model_registry import get_minilm

        self.model = (
            get_minilm()
            if model_name == "all-MiniLM-L6-v2"
            else SentenceTransformer(model_name)
        )

    def encode_cv(self, cv_text: str) -> np.ndarray:
        """Encoder le texte du CV une seule fois, réutilisable pour plusieurs offres."""
        return _encode_chunked(self.model, [cv_text], max_chunks=_CV_MAX_CHUNKS)[0]

    def score(
        self,
        parsed_cv: NormalizedCV,
        job_description: str,
        cv_embedding: np.ndarray | None = None,
        company_name: str = "",
    ) -> ScoringResult:
        return self.score_many(
            parsed_cv,
            [job_description],
            cv_embedding=cv_embedding,
            company_names=[company_name],
        )[0]

    def score_many(
        self,
        parsed_cv: NormalizedCV,
        job_descriptions: list[str],
        cv_embedding: np.ndarray | None = None,
        company_names: list[str] | None = None,
    ) -> list[ScoringResult]:
        """Score plusieurs offres en une seule passe d'encodage (batch).

        company_names (optionnel, aligné sur job_descriptions) : le nom de
        l'entreprise est exclu des mots-clés de l'offre correspondante.
        """
        if not job_descriptions:
            return []

        if cv_embedding is None:
            cv_embedding = self.encode_cv(parsed_cv.raw_text)
        companies = company_names or [""] * len(job_descriptions)
        if len(companies) != len(job_descriptions):
            raise ValueError("company_names must be aligned with job_descriptions")

        jd_embs = _encode_chunked(self.model, job_descriptions)
        return [
            _build_result(parsed_cv, jd, _cosine(cv_embedding, jd_emb), company)
            for jd, jd_emb, company in zip(job_descriptions, jd_embs, companies)
        ]


def _cosine(cv_emb: np.ndarray, jd_emb: np.ndarray) -> float:
    score = cosine_similarity([cv_emb], [jd_emb])[0][0]
    return float(np.clip(score, 0.0, 1.0))


def _chunk_texts(model: SentenceTransformer, text: str) -> list[str]:
    """Split *text* into windows the model reads entirely (max_seq_length − 2 tokens).

    A text that fits in one window is returned as is (decoded), so short CVs and
    offers get exactly the embedding of the former truncation path.
    """
    tokenizer = model.tokenizer
    window = model.max_seq_length - 2  # room for [CLS] and [SEP]
    stride = max(1, int(window * (1 - _CHUNK_OVERLAP)))
    ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    chunks = []
    for start in range(0, max(1, len(ids) - window + stride), stride):
        # Start on a word boundary: a window opening on a WordPiece
        # continuation ("##23") re-tokenizes into more tokens than it holds,
        # and the model would silently cut the end of the chunk.
        while 0 < start < len(ids) and tokens[start].startswith("##"):
            start += 1
        chunks.append(tokenizer.decode(ids[start : start + window]))
    return chunks


def _encode_chunked(
    model: SentenceTransformer, texts: list[str], max_chunks: int | None = None
) -> np.ndarray:
    """One L2-normalised embedding per text: mean of its (first *max_chunks*) chunks.

    All chunks of all texts go through a single batched encode() call.
    """
    chunks = [_chunk_texts(model, t)[:max_chunks] for t in texts]
    flat = [c for cs in chunks for c in cs]
    embs = model.encode(
        flat,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=_ENCODE_BATCH_SIZE,
    )
    out, i = [], 0
    for cs in chunks:
        mean = embs[i : i + len(cs)].mean(axis=0)
        out.append(mean / (np.linalg.norm(mean) or 1.0))
        i += len(cs)
    return np.vstack(out)


def _build_result(
    parsed_cv: NormalizedCV, job_description: str, semantic: float, company: str = ""
) -> ScoringResult:
    jd_keywords = extract_jd_keywords(job_description, company)
    cv_folded = _fold(parsed_cv.raw_text)
    found = [_contains_word(cv_folded, kw) for kw in jd_keywords]
    keyword = sum(found) / len(jd_keywords) if jd_keywords else 0.5
    structure = _structure_score(parsed_cv)

    overall = round(
        (semantic * _W_SEMANTIC + keyword * _W_KEYWORD)
        / (_W_SEMANTIC + _W_KEYWORD)
        * 100,
        1,
    )

    return ScoringResult(
        overall_score=overall,
        breakdown=ScoreBreakdown(
            semantic_similarity=round(semantic * 100, 1),
            keyword_match=round(keyword * 100, 1),
            structure_completeness=round(structure * 100, 1),
        ),
        matched_keywords=[kw for kw, ok in zip(jd_keywords, found) if ok][:20],
        missing_keywords=[kw for kw, ok in zip(jd_keywords, found) if not ok][:20],
    )


def _contains_word(folded_text: str, keyword: str) -> bool:
    """Whole-word match on folded text ("java" does not match "javascript")."""
    return (
        re.search(rf"(?<!\w){re.escape(_fold(keyword))}(?!\w)", folded_text) is not None
    )


def _structure_score(parsed_cv: NormalizedCV) -> float:
    score = sum(
        0.25
        for s in _IMPORTANT_SECTIONS
        if s in parsed_cv.sections and parsed_cv.sections[s]
    )
    score += sum(
        0.083
        for s in _NICE_SECTIONS
        if s in parsed_cv.sections and parsed_cv.sections[s]
    )
    if parsed_cv.skills_flat:
        score += min(len(parsed_cv.skills_flat) / 10, 0.15)
    return min(1.0, score)


def extract_jd_keywords(jd_text: str, company: str = "") -> list[str]:
    """Most frequent content words of an offer (FR/EN), company name excluded.

    Public: the AI feedback (lot 4c) checks its suggestions against the very
    keywords this score counts.

    Words are counted on their folded form, so "Développeur" and "developpeur"
    are one keyword; the most frequent spelling (accents kept) is returned.
    """
    company_tokens = {_fold(w) for w in _WORD_RE.findall(company or "")}
    counts: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}
    for word in _WORD_RE.findall(jd_text):
        folded = _fold(word)
        if (
            len(folded) < _MIN_KEYWORD_LEN
            or folded in _STOP_WORDS
            or folded in company_tokens
        ):
            continue
        counts[folded] += 1
        spellings.setdefault(folded, Counter())[word.lower()] += 1
    return [
        spellings[f].most_common(1)[0][0] for f, _ in counts.most_common(_TOP_KEYWORDS)
    ]


# Former private name, still imported by benchmarks/measure_scoring.py, which
# can run against older worktrees (--src-root) where only this name exists.
_extract_jd_keywords = extract_jd_keywords
