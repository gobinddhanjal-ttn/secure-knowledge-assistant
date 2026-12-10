"""Ingestion: parse, chunk and index documents into Chroma."""
from pathlib import Path

from app import config
from app.ingest.chunker import load_documents
from app.retrieval import store


def ingest(docs_dir: Path = config.DOCS_DIR, granularity: str = config.CHUNK_GRANULARITY,
           chroma_dir: Path = config.CHROMA_DIR, collection_name: str = config.COLLECTION,
           embedder=None) -> int:
    """Rebuild the index from scratch. Returns the number of chunks indexed."""
    if embedder is None:
        from app.retrieval.models import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
    chunks = load_documents(docs_dir, granularity)
    collection = store.reset_collection(chroma_dir, collection_name)
    batch = 64
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c.uid for c in part],
            documents=[c.text for c in part],
            embeddings=embedder.embed_documents([c.text for c in part]),
            metadatas=[c.metadata() for c in part],
        )
    return len(chunks)
