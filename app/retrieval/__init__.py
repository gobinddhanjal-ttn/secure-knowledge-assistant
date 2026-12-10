"""Filtered vector search, cross-encoder rerank and relevance threshold."""
from app import config
from app.retrieval import store


class Retriever:
    def __init__(self, collection, embedder, reranker=None,
                 threshold: float = config.RELEVANCE_THRESHOLD,
                 candidates: int = config.CANDIDATES):
        self.collection = collection
        self.embedder = embedder
        self.reranker = reranker
        self.threshold = threshold
        self.candidates = candidates

    def search(self, query: str, visible_teams: list[str], top_k: int = config.TOP_K) -> list[dict]:
        hits = store.query(self.collection, self.embedder.embed_query(query), visible_teams, self.candidates)
        if self.reranker and hits:
            scores = self.reranker.score(query, [h["text"] for h in hits])
            for hit, score in zip(hits, scores):
                hit["score"] = score
        hits = [h for h in hits if h["score"] >= self.threshold]
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:top_k]
