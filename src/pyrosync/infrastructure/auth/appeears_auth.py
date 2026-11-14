"""NASA AppEEARS Bearer token provider with 48h TTL and proactive 40h refresh."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx
from pydantic import SecretStr

from pyrosync.domain.exceptions import AuthenticationError
from pyrosync.domain.ports.auth import AuthProviderPort

DEFAULT_APPEEARS_BASE_URL = "https://appeears.earthdatacloud.nasa.gov/api"
APPEEARS_TOKEN_TTL_SECONDS = 48.0 * 3600.0
APPEEARS_PROACTIVE_REFRESH_SECONDS = 40.0 * 3600.0


class AppeearsAuthProvider(AuthProviderPort):
    """Caches AppEEARS Bearer tokens and proactively refreshes before 48h expiration."""

    def __init__(
        self,
        username: str | None,
        password: SecretStr | str | None,
        *,
        base_url: str = DEFAULT_APPEEARS_BASE_URL,
        http_client: httpx.AsyncClient | None = None,
        now_fn: Callable[[], float] = time.monotonic,
        refresh_after_seconds: float = APPEEARS_PROACTIVE_REFRESH_SECONDS,
    ) -> None:
        self._username = username.strip() if username and username.strip() else None
        raw_pw = password.get_secret_value() if isinstance(password, SecretStr) else password
        self._password = raw_pw.strip() if raw_pw and raw_pw.strip() else None
        self._base_url = base_url.rstrip("/")
        self._http_client = http_client
        self._now_fn = now_fn
        self._refresh_after_seconds = refresh_after_seconds
        self._lock = asyncio.Lock()
        self._token: str | None = None
        self._issued_at: float | None = None

    def _needs_refresh(self) -> bool:
        if self._token is None or self._issued_at is None:
            return True
        return (self._now_fn() - self._issued_at) >= self._refresh_after_seconds

    async def _authenticate_locked(self) -> None:
        if self._username is None or self._password is None:
            raise AuthenticationError(
                "EARTHDATA_USERNAME and EARTHDATA_PASSWORD are required for AppEEARS login"
            )
        login_url = f"{self._base_url}/login"
        if self._http_client is not None:
            response = await self._http_client.post(
                login_url, auth=(self._username, self._password)
            )
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(login_url, auth=(self._username, self._password))

        if response.status_code in {401, 403} or response.status_code >= 400:
            raise AuthenticationError(
                f"AppEEARS /login failed with status {response.status_code}: {response.text[:200]}"
            )
        payload = response.json()
        token = payload.get("token") if isinstance(payload, dict) else None
        if not isinstance(token, str) or not token.strip():
            raise AuthenticationError("AppEEARS /login response missing Bearer token")
        self._token = token.strip()
        self._issued_at = self._now_fn()

    async def get_headers(self) -> dict[str, str]:
        if self._needs_refresh():
            async with self._lock:
                if self._needs_refresh():
                    await self._authenticate_locked()
        if self._token is None:
            raise AuthenticationError("AppEEARS Bearer token unavailable after login")
        return {"Authorization": f"Bearer {self._token}"}

    async def refresh(self) -> None:
        async with self._lock:
            await self._authenticate_locked()
