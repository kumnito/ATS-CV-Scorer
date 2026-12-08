"""Guard for the Gradio handlers: no error message nor traceback in the logs.

An unexpected exception escaping a handler is printed by Gradio with its
traceback, and its message can hold CV data (a pydantic ValidationError
quotes its input, an httpx error its URL). The guard logs only the exception
type and where it was raised (project file, line, function — never the source
line, the message or the variables) and returns the handler's fallback
outputs, which show the user a generic message.
"""

from __future__ import annotations

import functools
import inspect
import logging
import traceback
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent.parent

UNEXPECTED_ERROR_MD = (
    "⚠️ Une erreur inattendue est survenue. Réessayez dans un instant ; si le "
    "problème persiste, déposez à nouveau votre CV."
)


def error_location(exc: BaseException) -> str:
    """Deepest frame of the project's own code: "src/core/geo.py:42 in validate".

    Frames of installed libraries are skipped. Only file, line and function
    name: the frame's source line is never read.
    """
    # walk_tb, not extract_tb: no linecache lookup of the source lines.
    frames = list(traceback.walk_tb(exc.__traceback__))
    for frame, lineno in reversed(frames):
        path = Path(frame.f_code.co_filename).resolve()
        try:
            rel = path.relative_to(_ROOT)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] in (".venv", "venv", "site-packages"):
            continue
        return f"{rel.as_posix()}:{lineno} in {frame.f_code.co_name}"
    return "unknown"


def _log(where: str, exc: BaseException) -> None:
    logger.error(
        "%s | unexpected error %s at %s", where, type(exc).__name__, error_location(exc)
    )


def safe_handler(fallback: Callable[..., Any]) -> Callable:
    """Decorate a Gradio handler (function or generator).

    ``fallback`` receives the handler's arguments and returns its outputs for
    the error case (generic message, states reset). A generator handler keeps
    the outputs it already yielded; the fallback is yielded last.
    """

    def decorate(handler: Callable) -> Callable:
        where = handler.__name__

        if inspect.isgeneratorfunction(handler):

            @functools.wraps(handler)
            def gen_wrapper(*args, **kwargs):
                try:
                    yield from handler(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 — the guard's purpose
                    _log(where, exc)
                    yield fallback(*args, **kwargs)

            return gen_wrapper

        @functools.wraps(handler)
        def wrapper(*args, **kwargs):
            try:
                return handler(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 — the guard's purpose
                _log(where, exc)
                return fallback(*args, **kwargs)

        return wrapper

    return decorate
