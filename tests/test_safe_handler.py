"""Gradio handler guard: an unexpected error logs its type and place only."""

import logging
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from src.ui.safe_handler import UNEXPECTED_ERROR_MD, error_location, safe_handler

ROOT = Path(__file__).resolve().parent.parent

# Fictitious personal data carried by the exception message.
_SECRET = "Lucien MARVALDI 59170 Croix lucien@example.com"


class _Model(BaseModel):
    age: int


def _fallback(*args, **kwargs):
    return ("fallback", args)


def _logged(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records)


def _raise_validation_error():
    _Model(age=_SECRET)  # pydantic quotes the input value in its message


def test_function_handler_returns_fallback_and_logs_type_and_place_only(caplog):
    @safe_handler(_fallback)
    def on_search(cv_text):
        raise ValueError(f"cannot parse {cv_text}")

    with caplog.at_level(logging.DEBUG):
        assert on_search(_SECRET) == ("fallback", (_SECRET,))

    logged = _logged(caplog)
    assert re.search(r"on_search \| unexpected error ValueError at tests/test_safe_handler\.py:\d+ in on_search", logged)
    for word in ("Lucien", "MARVALDI", "59170", "Croix", "example.com", "cannot parse", "Traceback"):
        assert word not in logged
    assert all(r.exc_info is None for r in caplog.records)


def test_generator_handler_keeps_yielded_outputs_then_yields_fallback(caplog):
    @safe_handler(_fallback)
    def on_cv_upload(cv_file):
        yield "step 1"
        _raise_validation_error()
        yield "never"

    with caplog.at_level(logging.DEBUG):
        outputs = list(on_cv_upload("cv.pdf"))

    assert outputs == ["step 1", ("fallback", ("cv.pdf",))]
    logged = _logged(caplog)
    assert "ValidationError" in logged and "_raise_validation_error" in logged
    assert "MARVALDI" not in logged and "input_value" not in logged


def test_no_error_passes_through_untouched(caplog):
    @safe_handler(_fallback)
    def on_search(x):
        return x * 2

    @safe_handler(_fallback)
    def on_upload(x):
        yield x
        yield x + 1

    with caplog.at_level(logging.DEBUG):
        assert on_search(2) == 4
        assert list(on_upload(1)) == [1, 2]
    assert not caplog.records


def test_error_location_skips_library_frames():
    with pytest.raises(Exception) as info:
        _Model(age="not a number")
    # The deepest frames are pydantic's; the place is this test.
    assert error_location(info.value).startswith("tests/test_safe_handler.py:")


def test_generic_message_holds_no_detail():
    assert "erreur inattendue" in UNEXPECTED_ERROR_MD


@pytest.mark.parametrize("handler", ["def on_cv_upload(", "def on_search(", "def _analyze_one("])
def test_upload_search_and_feedback_handlers_are_guarded(handler):
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    before = source[: source.index(handler)].rstrip().splitlines()[-1].strip()
    assert before.startswith("@safe_handler("), handler
