"""Local embedding and reranking models (loaded lazily)."""
import math

from app import config


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._load().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        # bge models recommend an instruction prefix for short queries.
        prompt = "Represent this sentence for searching relevant passages: "
        return self._load().encode(prompt + text, normalize_embeddings=True).tolist()


class CrossEncoderReranker:
    def __init__(self, model_name: str = config.RERANK_MODEL):
        self.model_name = model_name
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance in 0..1 (sigmoid of the cross-encoder logit)."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        logits = self._model.predict([(query, t) for t in texts], show_progress_bar=False)
        return [1 / (1 + math.exp(-float(x))) for x in logits]
