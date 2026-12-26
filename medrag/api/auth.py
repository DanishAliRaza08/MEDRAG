"""Stateless signed bearer tokens (HMAC-SHA256) and role-based access control."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time


class TokenError(ValueError):
    pass


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue_token(username: str, role: str, secret: str, ttl: int) -> str:
    payload = _b64(json.dumps({"sub": username, "role": role, "exp": int(time.time()) + ttl}).encode())
    sig = _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def verify_token(token: str, secret: str) -> dict:
    try:
        payload, sig = token.split(".")
    except ValueError as e:
        raise TokenError("malformed token") from e
    expect = _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expect):
        raise TokenError("bad signature")
    data = json.loads(_unb64(payload))
    if data["exp"] < time.time():
        raise TokenError("token expired")
    return data


class LoginThrottle:
    """Blocks a username for ``window`` seconds after ``limit`` failed sign-ins within that window (in memory)."""

    def __init__(self, limit: int = 5, window: float = 300, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._failures: dict[str, list[float]] = {}

    def _recent(self, username: str) -> list[float]:
        now = self.clock()
        recent = [t for t in self._failures.get(username, []) if now - t < self.window]
        if recent:
            self._failures[username] = recent
        else:
            self._failures.pop(username, None)
        return recent

    def blocked(self, username: str) -> int:
        """Seconds until the next attempt is allowed (0 = allowed now)."""
        recent = self._recent(username)
        return int(self.window - (self.clock() - recent[-self.limit])) + 1 if len(recent) >= self.limit else 0

    def failed(self, username: str) -> None:
        if len(self._failures) > 10_000:  # bound memory if someone cycles through names
            for name in list(self._failures):
                self._recent(name)
        self._failures.setdefault(username, []).append(self.clock())

    def reset(self, username: str) -> None:
        self._failures.pop(username, None)


# permission -> roles allowed
PERMISSIONS = {
    "read": {"clinician", "admin", "viewer"},
    "ingest": {"clinician", "admin"},
    "analyze": {"clinician"},
    "sign_off": {"clinician"},
    "kb_write": {"admin"},
    "audit": {"admin"},
}
