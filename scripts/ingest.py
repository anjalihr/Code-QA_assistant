"""Read -> chunk -> embed (batched) -> store in Chroma."""
import argparse
import sys

import config
from rag.chunking import chunk_document
from rag.embeddings import Embedder
from rag.store import reset_collection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=config.EMBED_MODEL, help="embedding model to index with")
    parser.add_argument("--limit", type=int, default=None, help="only ingest the first N files (quick test)")
    args = parser.parse_args()

    if not config.JS_DOCS_DIR.exists():
        sys.exit("Corpus missing. Run: python -m scripts.download_corpus")

    files = sorted(config.JS_DOCS_DIR.rglob("*.md"))[: args.limit]
    chunks = []
    for path in files:
        source = path.relative_to(config.JS_DOCS_DIR).as_posix()
        chunks.extend(chunk_document(source, path.read_text(encoding="utf-8")))

    avg = sum(len(c.text) for c in chunks) / max(len(chunks), 1)
    print(f"{len(files)} files -> {len(chunks)} chunks (avg {avg:.0f} chars)")

    print(f"Embedding with {args.model} ...")
    embedder = Embedder(args.model)
    vectors = embedder.embed_documents([c.text for c in chunks])

    collection = reset_collection(args.model)
    for i in range(0, len(chunks), 500):
        batch = chunks[i : i + 500]
        collection.add(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            embeddings=vectors[i : i + 500],
            metadatas=[c.metadata() for c in batch],
        )
    print(f"Indexed {collection.count()} chunks into '{collection.name}'.")


if __name__ == "__main__":
    main()
