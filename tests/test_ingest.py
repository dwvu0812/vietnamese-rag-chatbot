"""Ingest safety: a failed re-ingest must not destroy the live index,
and re-running ingest over the same docs must be idempotent."""

import sys
import types

import pytest

import ingest


class FakeCollection:
    def __init__(self):
        self.upserts = []

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)


def test_write_chunks_upserts_with_stable_ids():
    collection = FakeCollection()
    chunks = [("docs/a.md", 0, "mot"), ("docs/a.md", 1, "hai")]
    ingest.write_chunks(collection, chunks, [[0.1], [0.2]])
    assert len(collection.upserts) == 1
    call = collection.upserts[0]
    assert call["ids"] == ["docs/a.md-0", "docs/a.md-1"]
    assert call["documents"] == ["mot", "hai"]
    assert call["metadatas"] == [
        {"source": "docs/a.md", "chunk_index": 0},
        {"source": "docs/a.md", "chunk_index": 1},
    ]
    assert call["embeddings"] == [[0.1], [0.2]]


def test_write_chunks_rerun_replaces_same_ids():
    collection = FakeCollection()
    ingest.write_chunks(collection, [("docs/a.md", 0, "cu")], [[0.1]])
    ingest.write_chunks(collection, [("docs/a.md", 0, "moi")], [[0.2]])
    assert [c["ids"] for c in collection.upserts] == [
        ["docs/a.md-0"],
        ["docs/a.md-0"],
    ]
    assert collection.upserts[1]["documents"] == ["moi"]


def test_embed_failure_with_reset_keeps_existing_collection(
    tmp_path, monkeypatch
):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Noi dung tai lieu.", encoding="utf-8")

    deleted = []

    class FakeClient:
        def __init__(self, path):
            pass

        def delete_collection(self, name):
            deleted.append(name)

        def get_or_create_collection(self, name):
            return FakeCollection()

    fake_chromadb = types.SimpleNamespace(PersistentClient=FakeClient)
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)
    monkeypatch.setattr(ingest.settings, "gemini_api_key", "test-key")

    def boom(text):
        raise RuntimeError("embedding provider down")

    monkeypatch.setattr(ingest, "embed_text", boom)
    monkeypatch.setattr(
        sys,
        "argv",
        ["ingest.py", "--reset", "--docs-dir", str(docs)],
    )
    with pytest.raises(RuntimeError, match="embedding provider down"):
        ingest.main()
    assert deleted == []


class FakeStoredCollection:
    """Existing index contents for prune tests: id -> source metadata."""

    def __init__(self, stored):
        self.stored = stored
        self.deleted = []

    def get(self, include=None):
        return {
            "ids": list(self.stored),
            "metadatas": [{"source": s} for s in self.stored.values()],
        }

    def delete(self, ids):
        self.deleted.append(ids)


def test_prune_deletes_tail_chunks_of_shrunk_document():
    collection = FakeStoredCollection(
        {
            "docs/a.md-0": "docs/a.md",
            "docs/a.md-1": "docs/a.md",
            "docs/a.md-2": "docs/a.md",
        }
    )
    pruned = ingest.prune_stale_chunks(
        collection, [("docs/a.md", 0, "mot"), ("docs/a.md", 1, "hai")]
    )
    assert pruned == 1
    assert collection.deleted == [["docs/a.md-2"]]


def test_prune_leaves_other_sources_alone():
    collection = FakeStoredCollection(
        {"docs/a.md-0": "docs/a.md", "other/b.md-5": "other/b.md"}
    )
    pruned = ingest.prune_stale_chunks(collection, [("docs/a.md", 0, "mot")])
    assert pruned == 0
    assert collection.deleted == []


def test_prune_no_stale_chunks_makes_no_delete_call():
    collection = FakeStoredCollection({"docs/a.md-0": "docs/a.md"})
    pruned = ingest.prune_stale_chunks(collection, [("docs/a.md", 0, "mot")])
    assert pruned == 0
    assert collection.deleted == []


def test_load_documents_accepts_uppercase_and_markdown_extensions(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("noi dung a", encoding="utf-8")
    (docs / "Guide.MD").write_text("noi dung guide", encoding="utf-8")
    (docs / "notes.markdown").write_text("noi dung notes", encoding="utf-8")
    (docs / "plain.txt").write_text("khong phai markdown", encoding="utf-8")
    loaded = dict(ingest.load_documents(docs))
    assert loaded == {
        "docs/Guide.MD": "noi dung guide",
        "docs/a.md": "noi dung a",
        "docs/notes.markdown": "noi dung notes",
    }


def test_load_documents_strips_windows_bom(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bom.md").write_bytes(b"\xef\xbb\xbfnoi dung bom")
    assert ingest.load_documents(docs) == [("docs/bom.md", "noi dung bom")]


def test_load_documents_skips_non_utf8_file_and_names_it(tmp_path, caplog):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.md").write_text("noi dung tot", encoding="utf-8")
    (docs / "bad.md").write_bytes(b"t\xe0i li\xe8u latin-1")
    with caplog.at_level("ERROR", logger="ingest"):
        loaded = ingest.load_documents(docs)
    assert loaded == [("docs/good.md", "noi dung tot")]
    assert "bad.md" in caplog.text


def test_load_documents_finds_markdown_in_subdirectories(tmp_path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "sub" / "deep.Md").write_text("noi dung sau", encoding="utf-8")
    assert ingest.load_documents(docs) == [
        ("docs/sub/deep.Md", "noi dung sau")
    ]
