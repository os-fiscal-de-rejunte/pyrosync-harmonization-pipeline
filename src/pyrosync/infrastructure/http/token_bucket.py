"""Async weighted token-bucket rate limiter with adaptive 429/503 throttling."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from pyrosync.domain.ports.rate_limiter import RateLimiterPort


class TokenBucketRateLimiter(RateLimiterPort):
    """Async token bucket supporting weighted debits and adaptive server cooldowns."""

    def __init__(
        self,
        capacity: float,
        refill_rate_per_sec: float,
        *,
        now_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        default_throttle_seconds: float = 2.0,
        min_refill_ratio: float = 0.125,
    ) -> None:
        if capacity <= 0.0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        if refill_rate_per_sec <= 0.0:
            raise ValueError(f"refill_rate_per_sec must be > 0, got {refill_rate_per_sec}")
        self._capacity = float(capacity)
        self._base_refill_rate = float(refill_rate_per_sec)
        self._current_refill_rate = float(refill_rate_per_sec)
        self._min_refill_rate = max(0.05, self._base_refill_rate * min_refill_ratio)
        self._now_fn = now_fn
        self._sleep_fn = sleep_fn
        self._default_throttle_seconds = default_throttle_seconds

        self._tokens = float(capacity)
        self._last_refill = now_fn()
        self._blocked_until = 0.0
        self._lock = asyncio.Lock()

    @property
    def current_refill_rate(self) -> float:
        """Exposes the active refill rate after adaptive 429/503 slowdowns."""
        return self._current_refill_rate

    def _refill_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self._tokens = min(
                self._capacity,
                self._tokens + elapsed * self._current_refill_rate,
            )
            self._last_refill = now

    async def acquire(self, tokens: float = 1.0) -> None:
        if tokens <= 0.0:
            raise ValueError(f"Requested tokens must be > 0, got {tokens}")
        if tokens > self._capacity:
            raise ValueError(
                f"Requested token weight {tokens} exceeds bucket capacity {self._capacity}"
            )

        while True:
            async with self._lock:
                now = self._now_fn()
                self._refill_locked(now)
                throttle_wait = max(0.0, self._blocked_until - now)
                missing = tokens - self._tokens
                refill_wait = (missing / self._current_refill_rate) if missing > 1e-12 else 0.0
                wait_seconds = max(throttle_wait, refill_wait)
                if wait_seconds <= 0.0:
                    self._tokens = max(0.0, self._tokens - tokens)
                    return
            await self._sleep_fn(wait_seconds)

    def notify_throttle(self, retry_after_seconds: float | None = None) -> None:
        now = self._now_fn()
        self._current_refill_rate = max(self._min_refill_rate, self._current_refill_rate * 0.5)
        self._tokens = 0.0
        self._last_refill = now
        cooldown = (
            float(retry_after_seconds)
            if retry_after_seconds is not None and retry_after_seconds > 0.0
            else self._default_throttle_seconds
        )
        self._blocked_until = max(self._blocked_until, now + cooldown)
