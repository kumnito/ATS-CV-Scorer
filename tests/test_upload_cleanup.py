"""Suppression du PDF déposé (audit RGPD 2026-12-08, P0)."""

import pytest

from src.ui.upload_cleanup import delete_uploaded_file, transform_then_delete


@pytest.fixture
def upload(tmp_path):
    """Mimic Gradio's layout: <cache>/<sha>/<file name>.pdf."""
    sha_dir = tmp_path / "3f2a9c"
    sha_dir.mkdir()
    pdf = sha_dir / "CV Alex Martin.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    return pdf


def test_transform_then_delete_removes_file_and_upload_dir(upload):
    seen = []

    result = transform_then_delete(
        lambda path, **kw: seen.append((path, kw)) or "cv",
        str(upload),
        allow_vision=False,
    )

    assert result == "cv"
    assert seen == [(str(upload), {"allow_vision": False})]
    assert not upload.exists()
    assert not upload.parent.exists()


def test_transform_then_delete_removes_file_when_extraction_fails(upload):
    def broken(path, **kwargs):
        raise RuntimeError("pdf parse error")

    with pytest.raises(RuntimeError):
        transform_then_delete(broken, str(upload))

    assert not upload.exists()


def test_delete_keeps_parent_by_default_and_when_not_empty(upload):
    other = upload.parent / "other.pdf"
    other.write_bytes(b"x")

    assert delete_uploaded_file(upload) is True
    assert upload.parent.exists()

    assert delete_uploaded_file(other, remove_empty_parent=True) is True
    assert not upload.parent.exists()


def test_delete_is_idempotent_and_accepts_none(upload):
    assert delete_uploaded_file(upload) is True
    assert delete_uploaded_file(upload) is True
    assert delete_uploaded_file(None) is True
