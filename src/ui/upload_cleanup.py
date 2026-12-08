"""Suppression du PDF déposé dès que son texte est extrait.

Gradio 4.44 enregistre chaque fichier téléversé dans son dossier temporaire
(``/tmp/gradio/<sha>/<nom>.pdf``) et ne le supprime jamais par défaut. Le CV
n'est utile que le temps de l'extraction : on l'efface juste après, même si
l'extraction échoue. ``delete_cache`` (app.py) est le filet pour les fichiers
qui n'atteindraient pas le handler.
"""

import logging
import os
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


def delete_uploaded_file(
    path: str | os.PathLike | None, *, remove_empty_parent: bool = False
) -> bool:
    """Delete an uploaded file and, if asked, its parent directory once empty.

    ``remove_empty_parent`` is meant for Gradio's per-upload ``<sha>`` directory.

    Never raises: a cleanup failure must not break the analysis. Returns True
    when the file is gone (deleted now or already absent).
    """
    if not path:
        return True
    file_path = Path(path)
    try:
        file_path.unlink(missing_ok=True)
    except OSError as exc:
        # The path is the uploaded file's name, often the user's own name:
        # log the error type only.
        logger.warning(
            "upload_cleanup | suppression impossible : %s", type(exc).__name__
        )
        return False
    if remove_empty_parent:
        try:
            file_path.parent.rmdir()  # fails, and is left alone, unless empty
        except OSError:
            pass
    return True


def transform_then_delete(
    transform: Callable[..., Any], path: str, **kwargs: Any
) -> Any:
    """Run ``transform(path, **kwargs)`` on a Gradio upload, then delete it whatever happens."""
    try:
        return transform(path, **kwargs)
    finally:
        delete_uploaded_file(path, remove_empty_parent=True)
