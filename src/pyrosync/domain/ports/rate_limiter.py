"""Rate limiting port."""

from __future__ import annotations

from abc import ABC, abstractmethod


class RateLimiterPort(ABC):
    """Port for async weighted rate limiting and adaptive 429/503 throttling."""

    @abstractmethod
    async def acquire(self, tokens: float = 1.0) -> None:
        """Waits until the requested weighted token cost is available."""

    @abstractmethod
    def notify_throttle(self, retry_after_seconds: float | None = None) -> None:
        """Signals upstream throttling (429/503) so refill rate adapts downward."""
