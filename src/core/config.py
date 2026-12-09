from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    anthropic_api_key: str = ""
    # Keep False on the Space: Vision sends the whole first page (name,
    # contact details, photo) to Anthropic unmasked, and the privacy notice
    # (src/ui/privacy_notice.py) states it is disabled.
    vision_llm_enabled: bool = False
    claude_model: str = "claude-sonnet-4-6"
    ocr_timeout_seconds: int = 30
    vision_timeout_seconds: int = 60
    spacy_model: str = "en_core_web_sm"
    sentence_transformer_model: str = "all-MiniLM-L6-v2"
    max_pdf_size_mb: int = 10

    adzuna_id: str = ""
    adzuna_api_key: str = ""
    adzuna_country: str = "fr"
    # Adzuna Trial Access: 1 500 calls per month. 10 % margin for local use
    # with the same key, spread evenly over the month (src/core/call_quota.py).
    adzuna_daily_call_limit: int = 45
    adzuna_monthly_call_limit: int = 1350

    jooble_api_key: str = ""
    # Jooble (head office in Ukraine) is opt-in: unchecked in "Sources actives"
    # and left out of the API search unless this is set. The privacy notice
    # (src/ui/privacy_notice.py) states it is disabled by default.
    jooble_enabled_by_default: bool = False

    france_travail_client_id: str = ""
    france_travail_client_secret: str = ""

    # Equivalent job titles (src/services/title_expansion.py): "adaptive" sends
    # them to a source that returned fewer than RESULTS_PER_QUERY offers for the
    # title itself, or to all when there are few strong matches (below);
    # "always" sends them every time (comparison only).
    query_expansion_mode: str = "adaptive"
    # Adaptive mode also expands, to every source, when the title(s) of the CV
    # give fewer strong matches (score >= MATCH_SCORE_GOOD) than this.
    expansion_min_strong_matches: int = 10


settings = Settings()
