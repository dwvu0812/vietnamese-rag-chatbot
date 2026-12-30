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
