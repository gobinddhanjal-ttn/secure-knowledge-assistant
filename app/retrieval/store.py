"""Chroma wrapper. Every read takes `visible_teams` and applies it inside the query."""
import chromadb

from app import config


def open_collection(path=config.CHROMA_DIR, name: str = config.COLLECTION):
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def reset_collection(path=config.CHROMA_DIR, name: str = config.COLLECTION):
    client = chromadb.PersistentClient(path=str(path))
    try:
        client.delete_collection(name)
    except Exception:  # collection did not exist yet
        pass
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def _team_filter(visible_teams: list[str]) -> dict:
    return {"team": {"$in": list(visible_teams)}}


def query(collection, embedding: list[float], visible_teams: list[str], n: int) -> list[dict]:
    if collection.count() == 0:
        return []
    res = collection.query(
        query_embeddings=[embedding],
        n_results=min(n, collection.count()),
        where=_team_filter(visible_teams),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {**meta, "text": doc, "score": 1 - dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def get_doc_chunks(collection, doc_id: str, visible_teams: list[str]) -> list[dict]:
    res = collection.get(
        where={"$and": [{"doc_id": doc_id}, _team_filter(visible_teams)]},
        include=["documents", "metadatas"],
    )
    return [{**meta, "text": doc} for doc, meta in zip(res["documents"], res["metadatas"])]


def list_chunk_metadata(collection, visible_teams: list[str]) -> list[dict]:
    return collection.get(where=_team_filter(visible_teams), include=["metadatas"])["metadatas"]
