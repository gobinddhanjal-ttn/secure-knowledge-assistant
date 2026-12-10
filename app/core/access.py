"""The single enforcement point for knowledge access (used by both the MCP server and the /ask agent).

Callers pass the team that came from an authenticated key. Visible teams are always
{team, "all"} and are applied inside the vector/metadata query. Restricted and nonexistent
documents/sections produce the identical NOT_FOUND result, so existence is never revealed.
"""
import time
from contextlib import contextmanager

from app import config
from app.audit import AuditLog
from app.retrieval import Retriever, store

NOT_FOUND_MESSAGE = "No matching content found."
NOT_FOUND = {"status": 404, "found": False, "message": NOT_FOUND_MESSAGE}


def visible_teams(team: str) -> list[str]:
    return sorted({team, "all"})


def _normalise(value: str) -> str:
    return value.strip().lower().replace("_", "-").replace(" ", "-")


class AccessLayer:
    def __init__(self, retriever: Retriever, audit: AuditLog,
                 min_seconds: float = config.MIN_RESPONSE_SECONDS):
        self.retriever = retriever
        self.audit = audit
        self.min_seconds = min_seconds

    @contextmanager
    def _timing_floor(self):
        start = time.monotonic()
        yield
        remaining = self.min_seconds - (time.monotonic() - start)
        if remaining > 0:
            time.sleep(remaining)

    def search(self, team: str, query: str, top_k: int = config.TOP_K) -> dict:
        with self._timing_floor():
            hits = self.retriever.search(query, visible_teams(team), top_k)
        outcome = "ok" if hits else "not_found"
        self.audit.record(team, "search_knowledge", query, outcome)
        if not hits:
            return dict(NOT_FOUND)
        return {"status": 200, "found": True, "results": [
            {k: h[k] for k in ("doc_id", "title", "section", "section_id", "version", "text", "score")}
            for h in hits]}

    def get_section(self, team: str, doc_id: str, section: str) -> dict:
        with self._timing_floor():
            chunks = store.get_doc_chunks(self.retriever.collection, doc_id, visible_teams(team))
            wanted = _normalise(section)
            matches = [c for c in chunks if self._matches(c, wanted)]
        outcome = "ok" if matches else "not_found"
        self.audit.record(team, "get_document_section", f"{doc_id}/{section}", outcome)
        if not matches:
            return dict(NOT_FOUND)
        first = matches[0]
        return {"status": 200, "found": True, "doc_id": first["doc_id"], "title": first["title"],
                "version": first["version"], "section": first["section"],
                "section_id": first["section_id"], "text": "\n\n".join(c["text"] for c in matches)}

    @staticmethod
    def _matches(chunk: dict, wanted: str) -> bool:
        """Match section id ("5.3"), a slug of a heading ("band-structure"), or a chapter id for its subsections."""
        section_id = _normalise(chunk["section_id"])
        titles = [_normalise(part.split(" ", 1)[-1] if part[:1].isdigit() else part)
                  for part in chunk["section"].split(" > ")]
        return wanted == section_id or section_id.startswith(wanted + ".") or wanted in titles

    def list_sources(self, team: str) -> dict:
        with self._timing_floor():
            docs: dict[str, dict] = {}
            for meta in store.list_chunk_metadata(self.retriever.collection, visible_teams(team)):
                docs.setdefault(meta["doc_id"], {k: meta[k] for k in ("doc_id", "title", "team", "date", "version")})
        self.audit.record(team, "list_sources", "", "ok")
        return {"status": 200, "found": True, "sources": sorted(docs.values(), key=lambda d: d["doc_id"])}
