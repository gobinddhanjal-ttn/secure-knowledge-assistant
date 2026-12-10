"""API key authentication. Keys are stored only as SHA-256 hashes; the team comes only from the key."""
import hashlib
import hmac
import json
from pathlib import Path

from app import config


class AuthError(Exception):
    """Missing, invalid or revoked API key (maps to HTTP 401)."""


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class Authenticator:
    def __init__(self, keys_file: Path = config.KEYS_FILE):
        data = json.loads(Path(keys_file).read_text(encoding="utf-8"))
        self._entries = data["keys"]

    def authenticate(self, api_key: str | None) -> str:
        """Return the team for a valid, active key; raise AuthError otherwise."""
        if not api_key:
            raise AuthError("missing API key")
        digest = hash_key(api_key)
        team = None
        for entry in self._entries:  # scan every entry, no early exit
            if hmac.compare_digest(digest, entry["sha256"]) and not entry.get("revoked", False):
                team = entry["team"]
        if team is None:
            raise AuthError("invalid API key")
        return team
