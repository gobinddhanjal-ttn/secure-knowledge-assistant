"""Central settings, read from environment variables (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "sample_docs"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))
KEYS_FILE = Path(os.getenv("KEYS_FILE", ROOT / "keys.json"))
AUDIT_LOG = Path(os.getenv("AUDIT_LOG", ROOT / "data" / "audit.jsonl"))

COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# "section" = whole ## chapters, "subsection" = handbook ### subsections.
CHUNK_GRANULARITY = os.getenv("CHUNK_GRANULARITY", "subsection")

TOP_K = int(os.getenv("TOP_K", "5"))
CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
# Minimum rerank score (sigmoid of the cross-encoder logit, 0..1).
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.05"))

# Optional LLM (any OpenAI-compatible endpoint; default is Groq's free tier). No key = offline mode.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))

MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "1000"))

# Floor on response time for lookups, so hits/misses are not distinguishable by timing.
MIN_RESPONSE_SECONDS = float(os.getenv("MIN_RESPONSE_SECONDS", "0.05"))

# MCP server bind address (HTTP transport).
MCP_HOST = os.getenv("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_PORT", "8000"))
