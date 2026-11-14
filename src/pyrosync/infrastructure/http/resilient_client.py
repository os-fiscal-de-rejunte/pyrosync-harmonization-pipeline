"""Shared resilient httpx.AsyncClient wrapper with tenacity backoff and Retry-After support."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_exponential_jitter

from pyrosync.domain.exceptions import (
    AuthenticationError,
    PyroSyncError,
    RateLimitExceededError,
)
from pyrosync.domain.ports.rate_limiter import RateLimiterPort
from pyrosync.infrastructure.auth.earthdata_auth import EarthdataRedirectAuth

_TRANSIENT_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_THROTTLE_STATUSES: frozenset[int] = frozenset({429, 503})
_MAX_RETRY_AFTER_SECONDS = 300.0


def safe_url(url: str) -> str:
    parts = urlsplit(url)
    path = re.sub(r"(/api/(?:area|data_availability)/csv/)[^/]+", r"\1[redacted]", parts.path)
    return urlunsplit((parts.scheme, parts.hostname or "", path, "", ""))


class _TransientHttpError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def parse_retry_after(header_value: str | None) -> float | None:
    """Parses Retry-After seconds or HTTP-date header into bounded wait seconds."""
    if not header_value:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
        return max(0.0, min(_MAX_RETRY_AFTER_SECONDS, seconds))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    delta = (dt - datetime.now(UTC)).total_seconds()
    return max(0.0, min(_MAX_RETRY_AFTER_SECONDS, delta))


class ResilientHttpClient:
    """Bounded async HTTP client honoring RateLimiterPort, Retry-After, and tenacity backoff."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        rate_limiter: RateLimiterPort | None = None,
        max_concurrency: int = 8,
        max_attempts: int = 6,
        min_wait_seconds: float = 0.5,
        max_wait_seconds: float = 60.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=60.0)
        self._rate_limiter = rate_limiter
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_attempts = max_attempts
        self._min_wait_seconds = min_wait_seconds
        self._max_wait_seconds = max_wait_seconds
        self._sleep_fn = sleep_fn
        self._fallback_wait = wait_exponential_jitter(
            multiplier=min_wait_seconds,
            max=max_wait_seconds,
        )

    @property
    def raw_client(self) -> httpx.AsyncClient:
        return self._client

    async def __aenter__(self) -> ResilientHttpClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _compute_wait(self, retry_state: RetryCallState) -> float:
        outcome = retry_state.outcome
        if outcome is not None:
            exc = outcome.exception()
            if isinstance(exc, _TransientHttpError) and exc.retry_after is not None:
                return exc.retry_after
        return float(self._fallback_wait(retry_state))

    def _handle_error_response(self, status_code: int, url: str, retry_after: float | None) -> None:
        url = safe_url(url)
        if status_code in {401, 403}:
            raise AuthenticationError(f"Authentication failed ({status_code}) requesting {url}")
        if status_code in _THROTTLE_STATUSES and self._rate_limiter is not None:
            self._rate_limiter.notify_throttle(retry_after)
        if status_code in _TRANSIENT_STATUSES:
            raise _TransientHttpError(
                status_code,
                f"Transient HTTP {status_code} from {url}",
                retry_after=retry_after,
            )
        if status_code >= 400:
            raise PyroSyncError(f"HTTP {status_code} error requesting {url}")

    def _build_retrying(self) -> AsyncRetrying:
        return AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._compute_wait,
            sleep=self._sleep_fn,
            retry=retry_if_exception_type(
                (_TransientHttpError, httpx.TransportError, httpx.TimeoutException)
            ),
            reraise=True,
        )

    def _translate_exhausted_error(self, exc: Exception, url: str) -> PyroSyncError:
        url = safe_url(url)
        if isinstance(exc, _TransientHttpError):
            if exc.status_code == 429:
                return RateLimitExceededError(
                    f"HTTP 429 rate limit exceeded after {self._max_attempts} attempts: {url}"
                )
            return PyroSyncError(
                f"HTTP {exc.status_code} persisted after {self._max_attempts} attempts: {url}"
            )
        return PyroSyncError(
            f"HTTP transport failure after {self._max_attempts} attempts for {url}: {type(exc).__name__}"
        )

    async def request(
        self,
        method: str,
        url: str,
        *,
        tokens: float = 1.0,
        **kwargs: Any,
    ) -> httpx.Response:
        req_kwargs = dict(kwargs)
        if isinstance(self._client.auth, EarthdataRedirectAuth):
            req_kwargs.setdefault("follow_redirects", False)

        try:
            async for attempt in self._build_retrying():
                with attempt:
                    if self._rate_limiter is not None:
                        await self._rate_limiter.acquire(tokens)
                    async with self._semaphore:
                        response = await self._client.request(method, url, **req_kwargs)
                    if response.status_code >= 400:
                        retry_after = parse_retry_after(response.headers.get("Retry-After"))
                        await response.aclose()
                        self._handle_error_response(response.status_code, url, retry_after)
                    return response
        except AuthenticationError:
            raise
        except (_TransientHttpError, httpx.TransportError, httpx.TimeoutException) as exc:
            raise self._translate_exhausted_error(exc, url) from None
        raise PyroSyncError(f"Unexpected retry exit requesting {safe_url(url)}")

    async def get(self, url: str, *, tokens: float = 1.0, **kwargs: Any) -> httpx.Response:
        return await self.request("GET", url, tokens=tokens, **kwargs)

    async def post(self, url: str, *, tokens: float = 1.0, **kwargs: Any) -> httpx.Response:
        return await self.request("POST", url, tokens=tokens, **kwargs)

    async def stream_to_file(
        self,
        url: str,
        dest_path: Path,
        *,
        tokens: float = 1.0,
        chunk_size: int = 65536,
        **kwargs: Any,
    ) -> tuple[Path, str]:
        """Streams HTTP GET directly to a .part file and promotes atomically with SHA-256."""
        req_kwargs = dict(kwargs)
        if isinstance(self._client.auth, EarthdataRedirectAuth):
            req_kwargs.setdefault("follow_redirects", False)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest_path.parent / f".{dest_path.name}.{uuid.uuid4().hex}.part"

        try:
            async for attempt in self._build_retrying():
                with attempt:
                    if self._rate_limiter is not None:
                        await self._rate_limiter.acquire(tokens)
                    hasher = hashlib.sha256()
                    try:
                        async with (
                            self._semaphore,
                            self._client.stream("GET", url, **req_kwargs) as response,
                        ):
                            if response.status_code >= 400:
                                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                                await response.aread()
                                self._handle_error_response(response.status_code, url, retry_after)
                            with part_path.open("wb") as out_file:
                                async for chunk in response.aiter_bytes(chunk_size):
                                    hasher.update(chunk)
                                    out_file.write(chunk)
                        os.replace(part_path, dest_path)
                        return dest_path, hasher.hexdigest()
                    finally:
                        if part_path.exists():
                            part_path.unlink(missing_ok=True)
        except AuthenticationError:
            raise
        except (_TransientHttpError, httpx.TransportError, httpx.TimeoutException) as exc:
            raise self._translate_exhausted_error(exc, url) from None
        raise PyroSyncError(f"Unexpected retry exit streaming {safe_url(url)}")
