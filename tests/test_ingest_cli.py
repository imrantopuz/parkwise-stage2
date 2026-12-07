import sys

from parkwise.config import get_settings
from parkwise.knowledge import ingest
from tests.conftest import ROOT


def _run(monkeypatch, *args):
    monkeypatch.setenv("VECTOR_BACKEND", "memory")
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "hashing")
    monkeypatch.setenv("DOCS_DIR", str(ROOT / "data" / "static"))
    get_settings.cache_clear()
    monkeypatch.setattr(sys, "argv", ["ingest", *args])
    try:
        ingest.main()
    finally:
        get_settings.cache_clear()


def test_cli_indexes_all_documents(monkeypatch, capsys):
    _run(monkeypatch)
    out = capsys.readouterr().out
    assert "Indexed 72 chunks" in out and "(memory)" in out
    assert "PHONE_NUMBER" in out  # the planted contact details are masked during ingestion


def test_cli_accepts_another_docs_dir_and_masks_pii(monkeypatch, capsys, tmp_path):
    (tmp_path / "contact.md").write_text(
        "# Contact\n\n## Phone {#phone}\nCall Ali at +90 532 111 22 33 or ali@example.com.\n", encoding="utf-8")
    _run(monkeypatch, "--docs-dir", str(tmp_path))
    out = capsys.readouterr().out
    assert "Indexed 1 chunks" in out
    assert "EMAIL_ADDRESS" in out and "PHONE_NUMBER" in out
