"""Index documents into Chroma so /chat can retrieve real citations.

Usage:
    python ingest.py              # index every .md file under docs/
    python ingest.py --reset      # wipe the collection first, then index
    python ingest.py --docs-dir docs --chroma-path ./chroma_db

How it works
------------
1. Read each ``.md`` file under ``--docs-dir``.
2. Split it into chunks (500 chars, 50 overlap) with
   ``RecursiveCharacterTextSplitter`` — small enough to fit in context,
   overlapping enough not to cut a sentence in half.
3. Embed each chunk (Gemini ``gemini-embedding-001`` if a Gemini key is
   set, otherwise OpenAI ``text-embedding-3-small``) and store it in
   Chroma with metadata ``source`` + ``chunk_index``.

``/chat`` retrieves the top-3 chunks for a question and cites them, so
an answer can always be traced back to the document it came from.
No key is ever written to disk: keys come from ``.env`` only.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("ingest")

# Imported here, not at module top, so `python ingest.py --help` works
# even before the embedding provider is configured.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main import embed_text, settings  # noqa: E402


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """Return [(source_name, text)] for every Markdown file under docs_dir.

    Extension match is case-insensitive and accepts .markdown too:
    ``rglob("*.md")`` is case-sensitive on Linux, so a doc exported as
    ``Guide.MD`` (or saved as ``notes.markdown``) was silently never
    indexed -- /chat then refused questions the operator believed
    were covered. Decoding is utf-8-sig so a Windows BOM does not
    ride into the first chunk and its citations. A file that is not
    valid UTF-8 is skipped with an error naming it, like the empty
    case: one stray latin-1 export used to crash the whole ingest
    with a bare UnicodeDecodeError that named no file, blocking
    every other document behind it.
    """
    documents: list[tuple[str, str]] = []
    paths = sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".markdown"}
    )
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8-sig").strip()
        except (UnicodeDecodeError, OSError) as exc:
            logger.error("skip unreadable file: %s (%s)", path, exc)
            continue
        if not text:
            logger.warning("skip empty file: %s", path)
            continue
        documents.append((str(path.relative_to(docs_dir.parent)), text))
    return documents


def chunk_documents(
    documents: list[tuple[str, str]],
) -> list[tuple[str, int, str]]:
    """Split documents into (source, chunk_index, chunk_text)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks: list[tuple[str, int, str]] = []
    for source, text in documents:
        for i, chunk in enumerate(splitter.split_text(text)):
            chunks.append((source, i, chunk))
    return chunks


def write_chunks(collection, chunks, embeddings) -> None:
    """Upsert, not add: re-running ingest over the same docs must be
    idempotent. ``add`` with ids that already exist is an error (or a
    silent skip, depending on Chroma version), so a plain re-ingest
    after editing a document either crashed or kept serving the old
    chunk text under the same id."""
    collection.upsert(
        ids=[f"{source}-{i}" for source, i, _ in chunks],
        documents=[chunk for _, _, chunk in chunks],
        metadatas=[
            {"source": source, "chunk_index": i} for source, i, _ in chunks
        ],
        embeddings=embeddings,
    )


def prune_stale_chunks(collection, chunks) -> int:
    """Delete chunks this run superseded but upsert cannot reach.

    Upsert replaces ids that still exist; when a document shrinks, its
    old tail chunks (``docs/a.md-7`` after the doc now ends at ``-4``)
    keep their ids and stay retrievable, so /chat keeps citing text
    the operator deleted. Prune is scoped to sources present in this
    run: chunks from a different --docs-dir sharing the collection are
    left alone, and removing a file entirely still needs --reset.
    Returns how many stale chunks were deleted."""
    new_ids = {f"{source}-{i}" for source, i, _ in chunks}
    sources = {source for source, _, _ in chunks}
    existing = collection.get(include=["metadatas"])
    stale = [
        chunk_id
        for chunk_id, metadata in zip(
            existing["ids"], existing["metadatas"], strict=True
        )
        if (metadata or {}).get("source") in sources
        and chunk_id not in new_ids
    ]
    if stale:
        collection.delete(ids=stale)
    return len(stale)


def main() -> int:
    parser = argparse.ArgumentParser(description="Index docs/ into Chroma.")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--chroma-path", default=settings.chroma_path)
    parser.add_argument("--reset", action="store_true",
                        help="Delete the collection before indexing.")
    args = parser.parse_args()

    if not settings.llm_configured:
        logger.error(
            "Chua co OPENAI_API_KEY hoac GEMINI_API_KEY trong .env — "
            "khong the tao embedding."
        )
        return 1

    docs_dir = Path(args.docs_dir)
    if not docs_dir.is_dir():
        logger.error("Khong tim thay thu muc tai lieu: %s", docs_dir)
        return 1

    documents = load_documents(docs_dir)
    if not documents:
        logger.error("Khong co file .md nao trong %s", docs_dir)
        return 1

    chunks = chunk_documents(documents)
    logger.info("Tim thay %d file, chia thanh %d chunk.", len(documents), len(chunks))

    # Embed BEFORE touching the store. With --reset the old order
    # deleted the collection first, so a provider failure halfway
    # through embedding (quota, timeout, bad key) left the running
    # app with no index at all instead of the previous one.
    embeddings = [embed_text(chunk) for _, _, chunk in chunks]

    import chromadb

    client = chromadb.PersistentClient(path=args.chroma_path)
    if args.reset:
        try:
            client.delete_collection(settings.chroma_collection)
            logger.info("Da xoa collection cu.")
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass
    collection = client.get_or_create_collection(settings.chroma_collection)
    write_chunks(collection, chunks, embeddings)
    # After the upsert, never before: if writing fails the old index
    # (stale tail included) is still the one serving.
    pruned = prune_stale_chunks(collection, chunks)
    if pruned:
        logger.info("Da xoa %d chunk cu khong con trong tai lieu.", pruned)
    logger.info(
        "Da nap %d chunk vao Chroma (%s, collection %r).",
        len(chunks), args.chroma_path, settings.chroma_collection,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
