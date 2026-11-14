"""Custom httpx.Auth handling NASA Earthdata OAuth redirects and host-scoped credentials."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator

import httpx
from pydantic import SecretStr

from pyrosync.domain.exceptions import AuthenticationError

_DEFAULT_TRUSTED_HOSTS: tuple[str, ...] = (
    "earthdata.nasa.gov",
    "earthdatacloud.nasa.gov",
    "eosdis.nasa.gov",
)
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_BODY_STRIP_HEADERS: frozenset[str] = frozenset(
    {"content-length", "content-type", "transfer-encoding"}
)


def _unwrap_secret(value: SecretStr | str | None) -> str | None:
    if value is None:
        return None
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    stripped = raw.strip()
    return stripped or None


class EarthdataRedirectAuth(httpx.Auth):
    """Handles 301-308 Earthdata redirects with cookies and trusted-domain Bearer isolation."""

    requires_response_body = False

    def __init__(
        self,
        token: SecretStr | str | None = None,
        *,
        username: str | None = None,
        password: SecretStr | str | None = None,
        max_redirects: int = 10,
        trusted_hosts: tuple[str, ...] = _DEFAULT_TRUSTED_HOSTS,
    ) -> None:
        if max_redirects < 1:
            raise ValueError("max_redirects must be >= 1")
        self._token = _unwrap_secret(token)
        self._username = username.strip() if username and username.strip() else None
        self._password = _unwrap_secret(password)
        self._max_redirects = max_redirects
        self._trusted_hosts = tuple(h.lower().lstrip(".") for h in trusted_hosts)
        self._cookies = httpx.Cookies()

    def _is_trusted_host(self, host: str | None) -> bool:
        if not host:
            return False
        normalized = host.lower().rstrip(".")
        return any(
            normalized == domain or normalized.endswith(f".{domain}")
            for domain in self._trusted_hosts
        )

    def _auth_header_value(self) -> str | None:
        if self._token is not None:
            return f"Bearer {self._token}"
        if self._username is not None and self._password is not None:
            raw = f"{self._username}:{self._password}".encode()
            encoded = base64.b64encode(raw).decode("ascii")
            return f"Basic {encoded}"
        return None

    def _apply_headers(self, request: httpx.Request) -> None:
        request.headers.pop("Authorization", None)
        if self._is_trusted_host(request.url.host):
            header_val = self._auth_header_value()
            if header_val is not None:
                request.headers["Authorization"] = header_val
        request.headers.pop("Cookie", None)
        self._cookies.set_cookie_header(request)

    def _build_redirect_request(
        self, current_req: httpx.Request, location: str, status_code: int
    ) -> httpx.Request:
        next_url = current_req.url.join(location)
        headers = httpx.Headers(
            {
                k: v
                for k, v in current_req.headers.items()
                if k.lower() not in {"host", "authorization", "cookie"}
            }
        )
        drop_body = status_code == 303 or (
            status_code in {301, 302} and current_req.method == "POST"
        )
        if drop_body:
            next_method = "GET"
            for h_name in list(headers.keys()):
                if h_name.lower() in _BODY_STRIP_HEADERS:
                    del headers[h_name]
            next_req = httpx.Request(next_method, next_url, headers=headers)
        else:
            body = b""
            if current_req.method not in {"GET", "HEAD"}:
                try:
                    body = current_req.content
                except httpx.RequestNotRead:
                    body = b""
            next_req = httpx.Request(
                current_req.method,
                next_url,
                headers=headers,
                content=body if body else None,
            )
        self._apply_headers(next_req)
        return next_req

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        current_req = request
        self._apply_headers(current_req)

        for _hop in range(self._max_redirects + 1):
            response = yield current_req
            self._cookies.extract_cookies(response)

            if response.status_code in {401, 403}:
                raise AuthenticationError(
                    f"NASA Earthdata authentication failed ({response.status_code}) "
                    f"at {current_req.url.host}"
                )

            if response.status_code not in _REDIRECT_STATUSES:
                return

            location = response.headers.get("Location")
            if not location:
                return
            current_req = self._build_redirect_request(current_req, location, response.status_code)

        raise AuthenticationError(
            f"Exceeded maximum NASA Earthdata redirects ({self._max_redirects})"
        )
