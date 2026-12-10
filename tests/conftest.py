import hashlib
import re

import pytest

from app import config
from app.audit import AuditLog
from app.auth import Authenticator
from app.core.access import AccessLayer
from app.ingest import ingest
from app.retrieval import Retriever, store

DIM = 512


class HashEmbedder:
    """Deterministic bag-of-words embedder: fast, no downloads."""

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


KEYS = {"hr": "demo-hr-key-0001", "finance": "demo-finance-key-0002",
        "general": "demo-general-key-0003", "revoked": "demo-revoked-key-0004"}


@pytest.fixture(scope="session")
def chroma_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    ingest(docs_dir=config.DOCS_DIR, granularity="subsection", chroma_dir=path,
           collection_name="test", embedder=HashEmbedder())
    return path


@pytest.fixture()
def audit_path(tmp_path):
    return tmp_path / "audit.jsonl"


@pytest.fixture()
def auth():
    return Authenticator(config.KEYS_FILE)


@pytest.fixture()
def access(chroma_dir, audit_path):
    collection = store.open_collection(chroma_dir, "test")
    retriever = Retriever(collection, HashEmbedder(), reranker=None, threshold=0.0)
    return AccessLayer(retriever, AuditLog(audit_path), min_seconds=0.0)
