"""Authentication provider port."""

from __future__ import annotations

from abc import ABC, abstractmethod


class AuthProviderPort(ABC):
    """Port for acquiring and proactively refreshing API credentials."""

    @abstractmethod
    async def get_headers(self) -> dict[str, str]:
        """Returns authorization headers ready for outbound HTTP requests."""

    @abstractmethod
    async def refresh(self) -> None:
        """Forces credential refresh before token expiration."""
