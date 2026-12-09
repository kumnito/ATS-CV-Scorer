import contextlib
import os
import tempfile
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.core.budget_guard import budget_guard
from src.core.call_quota import adzuna_quota
from src.core.config import settings
from src.core.lexicons import init_lexicons
from src.core.logging_setup import quiet_http_loggers
from src.core.schemas import ATSResponse, RankedJobMatch
from src.services.claude_feedback import (
    ClaudeBudgetExceeded,
    ClaudeFeedback,
    ClaudeServiceError,
)
from src.services.cv_quality_scorer import CVQualityScorer
from src.services.cv_transformer import CVTransformer
from src.services.job_matcher import RESULTS_PER_QUERY, find_matching_jobs
from src.services.job_providers.adzuna import AdzunaProvider
from src.services.job_providers.defaults import default_active_providers
from src.services.job_providers.jooble import JoobleProvider
from src.services.job_providers.orchestrator import JobSearchOrchestrator
from src.services.nlp_pipeline import NLPPipeline
from src.services.sector_detector import SectorDetector
from src.services.semantic_scorer import SemanticScorer
from src.services.title_expansion import build_title_plan, plan_from_selection

app = FastAPI(title="ATS CV Scorer API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://voroman-ats-cv-scorer.hf.space"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

init_lexicons()
# httpx logs each request URL (job title, city, API keys) at INFO.
quiet_http_loggers()

_cv_transformer = CVTransformer()
_nlp_pipeline = NLPPipeline()
_semantic_scorer = SemanticScorer()
_sector_detector = SectorDetector()
_cv_quality_scorer = CVQualityScorer()
_orchestrator = JobSearchOrchestrator(providers=[
    AdzunaProvider(
        app_id=settings.adzuna_id,
        app_key=settings.adzuna_api_key,
        country=settings.adzuna_country,
        quota=adzuna_quota(),
    ),
    JoobleProvider(api_key=settings.jooble_api_key),
])


@app.get("/health")
async def health():
    day_left, month_left = adzuna_quota().remaining()
    return {
        "status": "ok",
        "claude_budget_remaining": budget_guard.get_remaining(),
        "adzuna_calls_remaining_today": day_left,
        "adzuna_calls_remaining_month": month_left,
    }


@contextlib.asynccontextmanager
async def _tmp_pdf(cv_file: UploadFile):
    """Valide le contenu reçu et l'écrit dans un fichier temporaire PDF.

    Lève HTTPException(400) si le type MIME n'est pas application/pdf, ou
    HTTPException(413) si la taille dépasse settings.max_pdf_size_mb.
    Le fichier temporaire est supprimé à la sortie du bloc.
    """
    if cv_file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    content = await cv_file.read()
    if len(content) > settings.max_pdf_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"File exceeds {settings.max_pdf_size_mb} MB limit."
        )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        yield tmp_path
    finally:
        os.unlink(tmp_path)


@app.post("/score", response_model=ATSResponse)
async def score_cv(
    cv_file: UploadFile = File(..., description="PDF résumé/CV"),
    job_description: str = Form(..., description="Full job description text"),
    include_feedback: bool = Form(False, description="Include Claude AI feedback"),
):
    start = time.perf_counter()

    async with _tmp_pdf(cv_file) as tmp_path:
        normalized_cv = _cv_transformer.transform(tmp_path)
        if not normalized_cv.raw_text:
            raise HTTPException(status_code=422, detail="Could not extract text from PDF.")

        parsed_cv = _nlp_pipeline.parse_normalized(normalized_cv)
        sector_result = _sector_detector.detect(parsed_cv)
        quality_report = _cv_quality_scorer.score(parsed_cv, sector_result=sector_result)
        scoring_result = _semantic_scorer.score(parsed_cv, job_description)

        if include_feedback and settings.anthropic_api_key:
            feedback_svc = ClaudeFeedback()
            try:
                feedback = feedback_svc.generate_result(
                    parsed_cv,
                    job_description,
                    scoring_result,
                    sector_result=sector_result,
                    criteria_results=quality_report.criteria_results,
                )
                scoring_result.feedback = feedback.markdown
                scoring_result.feedback_report = feedback.report
            except ClaudeBudgetExceeded as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc
            except ClaudeServiceError as exc:
                # Rate limit, network or API error on the Claude side: the
                # message is user-facing. Used to escape as a bare 500.
                raise HTTPException(status_code=503, detail=str(exc)) from exc

        return ATSResponse(
            scoring_result=scoring_result,
            parsed_cv=parsed_cv,
            processing_time_seconds=round(time.perf_counter() - start, 3),
            detected_sector=sector_result.sector,
            detected_profile=sector_result.profile_id,
            detection_confidence=sector_result.confidence,
            criteria_results=quality_report.criteria_results,
        )


@app.post("/find-jobs", response_model=list[RankedJobMatch])
async def find_jobs(
    cv_file: UploadFile = File(..., description="PDF résumé/CV"),
    max_results: int = Form(
        RESULTS_PER_QUERY,
        description="Job listings requested from each source for each query "
        "(Adzuna caps at 50, France Travail at 150)",
    ),
    titles: list[str] | None = Form(
        None,
        description="Job titles to search (4 at most). Default: the title of the CV "
        "and up to 3 equivalent titles from the internal profile registry",
    ),
):
    async with _tmp_pdf(cv_file) as tmp_path:
        normalized_cv = _cv_transformer.transform(tmp_path)
        if not normalized_cv.raw_text:
            raise HTTPException(status_code=422, detail="Could not extract text from PDF.")

        parsed_cv = _nlp_pipeline.parse_normalized(normalized_cv)
        plan = build_title_plan(
            parsed_cv.target_title or "", _sector_detector.nearest_profile_by_title
        )
        if titles:
            plan = plan_from_selection(titles, known_equivalents=plan.equivalents)
        result = find_matching_jobs(
            parsed_cv,
            _orchestrator,
            _semantic_scorer,
            max_results=max_results,
            active_providers=default_active_providers(settings),
            title_plan=plan if plan.primary else None,
        )
        return result.matches
