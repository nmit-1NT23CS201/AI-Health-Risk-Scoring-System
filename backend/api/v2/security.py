"""HTTP hardening: request-size limit, per-client rate limit for /v2/predict, security headers.

All three are plain ASGI middleware (no extra dependencies). Limits are configurable through the
environment; see README / docs/api-and-database.md.

The rate limiter is in-memory and per process: it protects a single-instance deployment against
accidental or abusive floods of the (CPU-heavy, live-SHAP) predict endpoint. Behind a reverse proxy
the client address is the proxy's unless uvicorn runs with ``--proxy-headers``.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque

DEFAULT_MAX_BODY_BYTES = 64 * 1024  # a full Mode B payload is ~1.5 KB
DEFAULT_MAX_WEARABLE_BYTES = 5 * 1024 * 1024  # a 7-day smartwatch export is ~200 KB; 14 days at 1-min HR ~3 MB
LARGE_BODY_PATHS = ("/v2/wearable/summary", "/v2/parse-lab-report")
DEFAULT_PREDICT_RATE_PER_MINUTE = 30


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        return default
    return value if value >= 0 else default


async def _send_json(send, status: int, payload: dict, extra_headers: tuple[tuple[bytes, bytes], ...] = ()) -> None:
    body = json.dumps(payload).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), *extra_headers]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Rejects bodies above ``max_bytes`` with 413, by Content-Length up front or while streaming."""

    def __init__(self, app, max_bytes: int | None = None, large_max_bytes: int | None = None):
        self.app = app
        self.max_bytes = max_bytes if max_bytes is not None else _env_int("MAX_REQUEST_BYTES", DEFAULT_MAX_BODY_BYTES)
        self.large_max_bytes = large_max_bytes if large_max_bytes is not None else _env_int(
            "MAX_WEARABLE_BYTES", DEFAULT_MAX_WEARABLE_BYTES
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.large_max_bytes if scope.get("path") in LARGE_BODY_PATHS else self.max_bytes
        payload = {"error": "request_too_large", "message": f"Request body exceeds {limit} bytes.", "details": []}
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    too_big = int(value) > limit
                except ValueError:
                    too_big = True
                if too_big:
                    return await _send_json(send, 413, payload)

        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not response_started:
                await _send_json(send, 413, payload)


class RateLimiter:
    """Sliding one-minute window per key. ``limit == 0`` disables limiting."""

    def __init__(self, limit_per_minute: int, window_seconds: float = 60.0, clock=time.monotonic):
        self.limit = limit_per_minute
        self.window = window_seconds
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Records a hit and returns None if allowed, else the seconds until a slot frees up."""
        if self.limit <= 0:
            return None
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(0.0, self.window - (now - hits[0]))
            hits.append(now)
            if len(self._hits) > 10_000:  # bound memory: drop idle keys
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
                    del self._hits[k]
            return None


class PredictRateLimitMiddleware:
    def __init__(self, app, limit_per_minute: int | None = None, paths: tuple[str, ...] = ("/v2/predict",)):
        self.app = app
        limit = limit_per_minute if limit_per_minute is not None else _env_int(
            "PREDICT_RATE_LIMIT_PER_MINUTE", DEFAULT_PREDICT_RATE_PER_MINUTE
        )
        self.limiter = RateLimiter(limit)
        self.paths = paths

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("method") == "POST" and scope.get("path") in self.paths:
            client = scope.get("client")
            retry = self.limiter.check(client[0] if client else "unknown")
            if retry is not None:
                seconds = max(1, math.ceil(retry))
                return await _send_json(
                    send, 429,
                    {"error": "rate_limited", "message": "Too many assessments; please wait and try again.", "details": []},
                    ((b"retry-after", str(seconds).encode()),),
                )
        return await self.app(scope, receive, send)


# JSON API: nothing may be framed, sniffed or cached (responses contain health data).
_API_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
    (b"cache-control", b"no-store"),
    (b"cross-origin-resource-policy", b"same-site"),
]
# Swagger UI loads its assets from a CDN, so it gets the non-CSP headers only.
_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


class SecurityHeadersMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        is_docs = scope.get("path", "").startswith(_DOCS_PATHS)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {h[0].lower() for h in headers}
                for name, value in _API_HEADERS:
                    if is_docs and name in (b"content-security-policy", b"cache-control"):
                        continue
                    if name not in present:
                        headers.append((name, value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
