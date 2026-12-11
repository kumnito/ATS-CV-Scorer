from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from src.core.text_norm import is_planned


# ---------------------------------------------------------------------------
# CV Transformer output models
# ---------------------------------------------------------------------------


class CVHeader(BaseModel):
    name: Optional[str] = None
    title: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    postal_code: Optional[str] = None
    github: Optional[str] = None
    linkedin: Optional[str] = None


class CVSkills(BaseModel):
    ml: list[str] = Field(default_factory=list)
    mlops: list[str] = Field(default_factory=list)
    cloud: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    data: list[str] = Field(default_factory=list)
    other: list[str] = Field(default_factory=list)
    commerce: list[str] = Field(default_factory=list)

    def flat(self) -> list[str]:
        return self.ml + self.mlops + self.cloud + self.languages + self.data + self.other + self.commerce


class CVExperience(BaseModel):
    title: Optional[str] = None
    company: Optional[str] = None
    period: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None  # "present" when is_current is True
    duration_months: Optional[int] = None
    is_current: bool = False
    years: Optional[float] = None
    bullets: list[str] = Field(default_factory=list)


class CVEducation(BaseModel):
    degree: str = ""
    school: str = ""
    year: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    duration_months: Optional[int] = None
    is_current: bool = False
    skills: list[str] = Field(default_factory=list)
    # Course content / tools listed under the entry (Vision LLM extraction).
    details: list[str] = Field(default_factory=list)


class CVProject(BaseModel):
    name: str = ""
    description: Optional[str] = None
    stack: list[str] = Field(default_factory=list)
    url: Optional[str] = None
    metrics: list[str] = Field(default_factory=list)


class CVLine(BaseModel):
    """One content line of the CV with the section it was read in.

    Evidence base for the rewrite verifier: a term "practiced" in the CV must
    sit on an experience/projects line, not only in education or a skills
    list. Section headings are not lines.
    """

    id: str                       # "L07", stable within one extraction
    text: str
    section: str                  # experience | projects | education | ... | unknown
    entry: Optional[int] = None   # block index within the section (job, project, degree)
    # "planned" when the line explicitly says it is not done ("non codée",
    # "prévu", "not yet"…): its terms never count as practice (lot 4c).
    # Derived from the text unless given.
    status: Literal["done", "planned"] = "done"

    @model_validator(mode="before")
    @classmethod
    def _derive_status(cls, data: Any) -> Any:
        if isinstance(data, dict) and "status" not in data:
            data = {**data, "status": "planned" if is_planned(str(data.get("text", ""))) else "done"}
        return data


class NormalizedCV(BaseModel):
    header: CVHeader = Field(default_factory=CVHeader)
    summary: Optional[str] = None
    skills: CVSkills = Field(default_factory=CVSkills)
    experience: list[CVExperience] = Field(default_factory=list)
    education: list[CVEducation] = Field(default_factory=list)
    projects: list[CVProject] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    raw_text: str = ""
    layout_detected: str = "single_column"
    word_count: int = 0
    extraction_method: str = "pdfplumber"   # "pdfplumber" | "ocr" | "vision_llm"
    extraction_confidence: float = 1.0       # 0.0 – 1.0
    # Every content line in reading order, tagged with its section (lot 4).
    # Unlike `sections` (rebuilt from the parsed fields, lossy), it keeps the
    # full text of each section. Empty for CVs built by hand.
    section_lines: list[CVLine] = Field(default_factory=list)

    # Champs enrichis par NLPPipeline.parse_normalized() — résolution des
    # valeurs (titre, localisation, secteur...) via fallback regex/NER/spaCy
    # sur raw_text, en complément des champs structurés ci-dessus.
    sections: dict[str, str] = Field(default_factory=dict)
    entities: dict[str, list[str]] = Field(default_factory=dict)
    keywords: list[str] = Field(default_factory=list)
    skills_flat: list[str] = Field(default_factory=list)
    experience_years: Optional[float] = None
    job_title: Optional[str] = None
    # Title the candidate aims for, read in the header only (never a past
    # position): the job-search queries start from it. None if the header
    # holds no title.
    target_title: Optional[str] = None
    # Validated location only (src/core/geo.py): official commune name, its
    # postal code, department and INSEE code. All None when in doubt.
    location: Optional[str] = None
    postal_code: Optional[str] = None
    department: Optional[str] = None
    insee_code: Optional[str] = None
    sector: Optional[str] = None


# ---------------------------------------------------------------------------
# CV Quality Report — 3 axes indépendants
# ---------------------------------------------------------------------------


class ATSReadability(BaseModel):
    layout: str                    # "single_column" | "two_columns"
    layout_label: str              # "Optimal" | "Risque parseur"
    sections_found: list[str] = Field(default_factory=list)
    sections_missing: list[str] = Field(default_factory=list)
    extraction_method: str = "pdfplumber"
    is_machine_readable: bool      # True si word_count >= 150 mots extraits


class ProfileStrength(BaseModel):
    level: str          # "Solide" | "Correct" | "À renforcer"
    score: int          # 0-100

    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    priority: int        # 1 = Fort, 2 = Moyen, 3 = Faible
    impact: str          # "Fort" | "Moyen" | "Faible"
    action: str
    why: str


class CriterionResult(BaseModel):
    criterion_id: str
    label: str
    weight: int
    required: bool
    score: int                          # 0 ou 100 (binaire)
    evidence: list[str] = Field(default_factory=list)
    weighted_score: float = 0.0         # score * weight / 100
    # Counted criteria (job keywords): how many found, out of how many expected
    found: Optional[int] = None
    expected: Optional[int] = None


class CVQualityReport(BaseModel):
    ats_readability: ATSReadability
    profile_strength: ProfileStrength
    recommendations: list[Recommendation] = Field(default_factory=list)

    # Timeline carrière (conservé)
    total_experience_years: float = 0.0
    career_start_year: Optional[int] = None
    most_recent_role: Optional[str] = None
    education_years: int = 0
    career_gaps: list[str] = Field(default_factory=list)

    # Extraction pipeline (conservé pour compatibilité)
    extraction_method: str = "pdfplumber"
    extraction_confidence: float = 1.0

    # Phase B — scoring adaptatif par secteur/métier
    detected_sector: Optional[str] = None
    detected_profile: Optional[str] = None
    detection_confidence: float = 0.0
    criteria_results: list[CriterionResult] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    semantic_similarity: float
    keyword_match: float
    structure_completeness: float


# ---------------------------------------------------------------------------
# Structured AI feedback (lot 4c) — schema imposed on Claude's output
# ---------------------------------------------------------------------------
# Field names stay in French: they are part of the prompt Claude reads. JSON
# schema limits (min/max length, item counts) are not enforced by the API:
# item counts are checked in claude_feedback.py.


class StrengthItem(BaseModel):
    texte: str = Field(description="Point fort, une phrase.")
    lignes: list[str] = Field(description="Identifiants des lignes du CV qui le prouvent (L..), au moins un.")


class RewriteItem(BaseModel):
    lignes: list[str] = Field(description="Identifiants des lignes du CV réécrites (L..).")
    avant: str = Field(description="Texte exact et complet de ces lignes.")
    apres: str = Field(
        description="Nouvelle version, dans la langue du CV (jamais traduite), avec les seuls mots de ces "
        "lignes, du même poste ou projet, et des mots de liaison."
    )


_KEYWORDS_DESCRIPTION = (
    "Mots-clés de l'offre sur lesquels porte l'élément, recopiés du tableau des mots-clés. "
    "L'outil affiche lui-même où ils figurent dans le CV : ne le décris pas."
)


class ImprovementItem(BaseModel):
    type: Literal["reformulation", "hors_cv", "structure"]
    mots_cles: list[str] = Field(
        default_factory=list, description=_KEYWORDS_DESCRIPTION + " Obligatoire si type = hors_cv."
    )
    constat: str = Field(
        default="",
        description="reformulation ou structure : ce qui peut être mieux présenté, une ou deux phrases, sans dire "
        "si un mot-clé est présent ou absent du CV. hors_cv : laisser vide, l'outil rédige le constat.",
    )
    reformulation: Optional[RewriteItem] = Field(default=None, description="Obligatoire si type = reformulation.")
    action: Optional[str] = Field(
        default=None,
        description="Si type = hors_cv : ce que le candidat doit acquérir ou réaliser. Jamais du texte à copier dans le CV.",
    )


class PriorityAdvice(BaseModel):
    constat: str = Field(description="Pourquoi cette reformulation d'abord, sans dire si un mot-clé est présent ou absent du CV.")
    mots_cles: list[str] = Field(default_factory=list, description=_KEYWORDS_DESCRIPTION)
    reformulation: RewriteItem


class FeedbackReport(BaseModel):
    points_forts: list[StrengthItem]
    points_a_ameliorer: list[ImprovementItem]
    conseil_prioritaire: PriorityAdvice


class VerifiedImprovement(ImprovementItem):
    """An improvement as displayed. `faits`: where each keyword of `mots_cles`
    is in the CV, written by the system from KeywordEvidence (lot 4c-bis),
    never by Claude. For a hors_cv item, `constat` is empty: the facts replace it."""

    faits: list[str] = Field(default_factory=list)


class VerifiedPriorityAdvice(PriorityAdvice):
    faits: list[str] = Field(default_factory=list)


class VerifiedFeedbackReport(BaseModel):
    """What is displayed: the report once the verifier removed what failed.

    Every rewrite left in it passed the verifier. The priority advice can be
    missing when none of the suggestions could be verified. Facts about the
    presence of offer keywords in the CV (`faits`) come from the system.
    """

    points_forts: list[StrengthItem] = Field(default_factory=list)
    points_a_ameliorer: list[VerifiedImprovement] = Field(default_factory=list)
    conseil_prioritaire: Optional[VerifiedPriorityAdvice] = None
    suggestions_retirees: int = 0
    elements_non_affiches: int = 0   # cut to fit the word limit
    regeneration: bool = False


class ScoringResult(BaseModel):
    overall_score: float
    breakdown: ScoreBreakdown
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    feedback: Optional[str] = None
    feedback_report: Optional[VerifiedFeedbackReport] = None


class ATSResponse(BaseModel):
    scoring_result: ScoringResult
    parsed_cv: NormalizedCV
    processing_time_seconds: float
    detected_sector: Optional[str] = None
    detected_profile: Optional[str] = None
    detection_confidence: float = 0.0
    criteria_results: list[CriterionResult] = Field(default_factory=list)


class JobListing(BaseModel):
    title: str
    company: str
    location: str
    description: str
    url: str
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    contract_type: Optional[str] = None
    contract_time: Optional[str] = None  # Adzuna: full_time / part_time
    source: str = "adzuna"
    source_color: str = "#6366f1"


class RankedJobMatch(BaseModel):
    job: JobListing
    scoring_result: ScoringResult
