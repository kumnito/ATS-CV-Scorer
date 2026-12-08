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

    jooble_api_key: str = ""
    # Jooble (head office in Ukraine) is opt-in: unchecked in "Sources actives"
    # and left out of the API search unless this is set. The privacy notice
    # (src/ui/privacy_notice.py) states it is disabled by default.
    jooble_enabled_by_default: bool = False

    france_travail_client_id: str = ""
    france_travail_client_secret: str = ""


settings = Settings()
