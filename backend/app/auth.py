"""Lightweight HMAC-SHA256 session authentication and per-IP rate limiting (zero external deps)."""

from __future__ import annotations

import base64
from collections import deque
import hashlib
import hmac
import secrets
import time

SESSION_TTL_SECONDS = 365 * 86400  # 1 year persistent browser session
MAX_TTL_SECONDS = 400 * 86400


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def verify_passcode(provided: str, expected: str) -> bool:
    if not expected:
        return False
    a = hashlib.sha256(provided.strip().encode("utf-8")).digest()
    b = hashlib.sha256(expected.strip().encode("utf-8")).digest()
    return hmac.compare_digest(a, b)


def issue_session_token(secret: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> tuple[str, int]:
    exp = int(time.time()) + ttl_seconds
    nonce = secrets.token_hex(8)
    payload = f"v1.{exp}.{nonce}"
    sig = _b64url(hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).digest())
    return f"{payload}.{sig}", exp


def verify_session_token(token: str, secret: str) -> int | None:
    if not token or not secret:
        return None
    parts = token.strip().split(".")
    if len(parts) != 4 or parts[0] != "v1":
        return None
    _, exp_str, nonce, provided_sig = parts
    if not exp_str.isdigit() or not (8 <= len(nonce) <= 64):
        return None
    now = int(time.time())
    exp = int(exp_str)
    if exp <= now or exp > now + MAX_TTL_SECONDS:
        return None
    payload = f"v1.{exp_str}.{nonce}"
    expected_sig = _b64url(hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).digest())
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    return exp


class SlidingWindowRateLimiter:
    """Memory-bounded per-IP sliding window rate limiter for single-worker Cloud Run."""

    def __init__(self, max_events: int, window_seconds: int, max_keys: int = 2048) -> None:
        self.max_events = max_events
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._buckets: dict[str, deque[float]] = {}

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._buckets.get(key)
        if q is None:
            if len(self._buckets) >= self.max_keys:
                # Evict oldest idle buckets to prevent unbounded memory growth
                stale = [k for k, v in self._buckets.items() if not v or (now - v[-1]) > self.window_seconds]
                for k in stale[:512]:
                    self._buckets.pop(k, None)
                if len(self._buckets) >= self.max_keys:
                    self._buckets.pop(next(iter(self._buckets)), None)
            q = deque()
            self._buckets[key] = q
        cutoff = now - self.window_seconds
        while q and q[0] <= cutoff:
            q.popleft()
        return q

    def is_limited(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        q = self._prune(key, now)
        if len(q) >= self.max_events:
            retry = max(1, int(self.window_seconds - (now - q[0])))
            return True, retry
        return False, 0

    def record(self, key: str) -> None:
        now = time.monotonic()
        q = self._prune(key, now)
        q.append(now)

    def clear(self, key: str) -> None:
        self._buckets.pop(key, None)
