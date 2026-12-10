"""Append-only JSONL audit log.

Logged: time, team, tool, outcome, a SHA-256 prefix and the length of the query.
Never logged: API keys, the query text itself, or any chunk/document text. The query is hashed
(not truncated) because even a truncated query can carry sensitive content.
"""
import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from app import config


class AuditLog:
    def __init__(self, path: Path = config.AUDIT_LOG):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, team: str | None, tool: str, query: str, outcome: str) -> None:
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "team": team,
            "tool": tool,
            "query_hash": hashlib.sha256(query.encode("utf-8")).hexdigest()[:16],
            "query_len": len(query),
            "outcome": outcome,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
