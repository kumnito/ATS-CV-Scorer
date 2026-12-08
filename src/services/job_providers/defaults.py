"""Job sources checked by default, shared by the Gradio UI and the REST API."""

from src.core.config import Settings


def default_active_providers(cfg: Settings) -> list[str]:
    """Adzuna always, France Travail if configured, Jooble only on opt-in.

    Jooble (head office in Ukraine) is disabled by default: the user turns it
    on in "Sources actives". JOOBLE_ENABLED_BY_DEFAULT pre-checks it, and is
    the only way to query it from /find-jobs. The privacy notice
    (src/ui/privacy_notice.py) states this default.
    """
    active = ["adzuna"]
    if cfg.jooble_enabled_by_default and cfg.jooble_api_key:
        active.append("jooble")
    if cfg.france_travail_client_id and cfg.france_travail_client_secret:
        active.append("france_travail")
    return active
