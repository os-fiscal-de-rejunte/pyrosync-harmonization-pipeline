"""Unit tests for EarthdataRedirectAuth, AppeearsAuthProvider, TokenBucketRateLimiter, and HTTP."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
import respx

from pyrosync.domain.exceptions import (
    AuthenticationError,
    PyroSyncError,
    RateLimitExceededError,
)
from pyrosync.infrastructure.auth.appeears_auth import AppeearsAuthProvider
from pyrosync.infrastructure.auth.earthdata_auth import EarthdataRedirectAuth
from pyrosync.infrastructure.http.resilient_client import ResilientHttpClient, parse_retry_after
from pyrosync.infrastructure.http.token_bucket import TokenBucketRateLimiter


@respx.mock
async def test_earthdata_redirect_auth_preserves_trusted_bearer_and_strips_on_s3() -> None:
    seen_s3_auth: list[str | None] = []
    seen_lp_cookie: list[str | None] = []

    respx.get("https://data.lpdaac.earthdatacloud.nasa.gov/granule.h5").mock(
        return_value=httpx.Response(
            302,
            headers={"Location": "https://urs.earthdata.nasa.gov/oauth/authorize?client=1"},
        )
    )

    def _urs_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer edl-secret-token"
        return httpx.Response(
            302,
            headers={
                "Location": "https://data.lpdaac.earthdatacloud.nasa.gov/redirect_back",
                "Set-Cookie": "edl_sess=abc123; Domain=earthdata.nasa.gov; Path=/",
            },
        )

    respx.get("https://urs.earthdata.nasa.gov/oauth/authorize").mock(side_effect=_urs_handler)

    def _lp_back_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer edl-secret-token"
        seen_lp_cookie.append(request.headers.get("Cookie"))
        return httpx.Response(
            303,
            headers={"Location": "https://s3.us-west-2.amazonaws.com/lp-bucket/granule.h5?sig=1"},
        )

    respx.get("https://data.lpdaac.earthdatacloud.nasa.gov/redirect_back").mock(
        side_effect=_lp_back_handler
    )

    def _s3_handler(request: httpx.Request) -> httpx.Response:
        seen_s3_auth.append(request.headers.get("Authorization"))
        return httpx.Response(200, content=b"HDF5-BYTES")

    respx.get("https://s3.us-west-2.amazonaws.com/lp-bucket/granule.h5").mock(
        side_effect=_s3_handler
    )

    auth = EarthdataRedirectAuth(token="edl-secret-token")
    async with httpx.AsyncClient(auth=auth, follow_redirects=False) as client:
        resp = await client.get("https://data.lpdaac.earthdatacloud.nasa.gov/granule.h5")

    assert resp.status_code == 200
    assert resp.content == b"HDF5-BYTES"
    assert seen_s3_auth == [None]
    assert seen_lp_cookie == [None]


@respx.mock
async def test_earthdata_redirect_auth_rejects_spoofed_domains_and_401() -> None:
    spoof_auth: list[str | None] = []

    respx.get("https://cmr.earthdata.nasa.gov/start").mock(
        return_value=httpx.Response(
            302, headers={"Location": "https://evil-earthdata.nasa.gov/steal"}
        )
    )

    def _spoof_handler(request: httpx.Request) -> httpx.Response:
        spoof_auth.append(request.headers.get("Authorization"))
        return httpx.Response(307, headers={"Location": "https://earthdata.nasa.gov.evil.com/end"})

    def _end_handler(request: httpx.Request) -> httpx.Response:
        spoof_auth.append(request.headers.get("Authorization"))
        return httpx.Response(200)

    respx.get("https://evil-earthdata.nasa.gov/steal").mock(side_effect=_spoof_handler)
    respx.get("https://earthdata.nasa.gov.evil.com/end").mock(side_effect=_end_handler)

    auth = EarthdataRedirectAuth(token="top-secret")
    async with httpx.AsyncClient(auth=auth, follow_redirects=False) as client:
        resp = await client.get("https://cmr.earthdata.nasa.gov/start")
    assert resp.status_code == 200
    assert spoof_auth == [None, None]

    respx.get("https://urs.earthdata.nasa.gov/deny").mock(return_value=httpx.Response(401))
    async with httpx.AsyncClient(auth=auth, follow_redirects=False) as client:
        with pytest.raises(AuthenticationError, match="401"):
            await client.get("https://urs.earthdata.nasa.gov/deny")


@respx.mock
async def test_earthdata_redirect_auth_post_302_to_get_and_redirect_cap() -> None:
    respx.post("https://cmr.earthdata.nasa.gov/submit").mock(
        return_value=httpx.Response(
            302,
            headers={
                "Location": "https://urs.earthdata.nasa.gov/done",
                "Set-Cookie": "urs_token=xyz; Domain=earthdata.nasa.gov; Path=/",
            },
        )
    )
    respx.get("https://urs.earthdata.nasa.gov/done").mock(
        side_effect=lambda req: httpx.Response(
            200,
            text=f"{req.method}:{req.headers.get('Cookie', '')}",
        )
    )

    auth = EarthdataRedirectAuth(username="user1", password="pw1", max_redirects=2)
    async with httpx.AsyncClient(auth=auth, follow_redirects=False) as client:
        resp = await client.post("https://cmr.earthdata.nasa.gov/submit", content=b"payload")
    assert resp.status_code == 200
    assert resp.text.startswith("GET:")
    assert "urs_token=xyz" in resp.text

    respx.get("https://urs.earthdata.nasa.gov/loop").mock(
        return_value=httpx.Response(
            302, headers={"Location": "https://urs.earthdata.nasa.gov/loop"}
        )
    )
    async with httpx.AsyncClient(auth=auth, follow_redirects=False) as client:
        with pytest.raises(AuthenticationError, match="Exceeded maximum"):
            await client.get("https://urs.earthdata.nasa.gov/loop")


@respx.mock
async def test_appeears_auth_provider_caches_and_proactively_refreshes_at_40h() -> None:
    now = [1000.0]
    login_calls = 0

    def _login_handler(request: httpx.Request) -> httpx.Response:
        nonlocal login_calls
        login_calls += 1
        assert request.headers.get("Authorization", "").startswith("Basic ")
        return httpx.Response(200, json={"token": f"tok-{login_calls}"})

    route = respx.post("https://appeears.test/api/login").mock(side_effect=_login_handler)

    async with httpx.AsyncClient() as client:
        provider = AppeearsAuthProvider(
            username="nasa_user",
            password="nasa_password",
            base_url="https://appeears.test/api",
            http_client=client,
            now_fn=lambda: now[0],
        )
        headers1, headers2 = await asyncio.gather(provider.get_headers(), provider.get_headers())
        assert headers1 == {"Authorization": "Bearer tok-1"}
        assert headers2 == {"Authorization": "Bearer tok-1"}
        assert route.call_count == 1

        # Advance 39h (< 40h threshold): must still reuse cached token
        now[0] += 39.0 * 3600.0
        assert await provider.get_headers() == {"Authorization": "Bearer tok-1"}
        assert route.call_count == 1

        # Advance past 40h: triggers proactive refresh
        now[0] += 1.0 * 3600.0
        assert await provider.get_headers() == {"Authorization": "Bearer tok-2"}
        assert route.call_count == 2

    missing_creds = AppeearsAuthProvider(username=None, password=None)
    with pytest.raises(AuthenticationError, match="EARTHDATA_USERNAME"):
        await missing_creds.get_headers()


async def test_token_bucket_weighted_acquire_and_adaptive_throttle() -> None:
    clock = [0.0]
    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    limiter = TokenBucketRateLimiter(
        capacity=10.0,
        refill_rate_per_sec=2.0,
        now_fn=lambda: clock[0],
        sleep_fn=_fake_sleep,
        default_throttle_seconds=3.0,
    )
    await limiter.acquire(5.0)
    await limiter.acquire(5.0)
    assert sleeps == []

    # Next 5.0 tokens require 2.5s refill at 2.0 tokens/s
    await limiter.acquire(5.0)
    assert sleeps == [pytest.approx(2.5)]
    assert clock[0] == pytest.approx(2.5)

    # 503 adaptive throttle halves refill rate (2.0 -> 1.0) and enforces cooldown
    limiter.notify_throttle(retry_after_seconds=4.0)
    assert limiter.current_refill_rate == pytest.approx(1.0)
    await limiter.acquire(2.0)
    assert sleeps[-1] == pytest.approx(4.0)

    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        await limiter.acquire(11.0)


@respx.mock
async def test_resilient_http_client_retry_after_401_and_stream_to_file(tmp_path: Path) -> None:
    clock = [0.0]
    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    limiter = TokenBucketRateLimiter(
        capacity=20.0,
        refill_rate_per_sec=4.0,
        now_fn=lambda: clock[0],
        sleep_fn=_fake_sleep,
    )

    respx.get("https://api.test/retry").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "1.5"}),
            httpx.Response(503),
            httpx.Response(200, text="ok"),
        ]
    )
    async with (
        httpx.AsyncClient() as raw,
        ResilientHttpClient(
            raw,
            rate_limiter=limiter,
            max_attempts=4,
            min_wait_seconds=0.1,
            sleep_fn=_fake_sleep,
        ) as client,
    ):
        resp = await client.get("https://api.test/retry")
        assert resp.text == "ok"
        assert 1.5 in sleeps
        assert limiter.current_refill_rate == pytest.approx(1.0)

        route_401 = respx.get("https://api.test/auth-401").mock(return_value=httpx.Response(401))
        with pytest.raises(AuthenticationError, match="401"):
            await client.get("https://api.test/auth-401")
        assert route_401.call_count == 1

        route_403 = respx.get("https://api.test/auth-fail").mock(return_value=httpx.Response(403))
        with pytest.raises(AuthenticationError, match="403"):
            await client.get("https://api.test/auth-fail")
        assert route_403.call_count == 1

        respx.get("https://api.test/always-429").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "0.1"})
        )
        with pytest.raises(RateLimitExceededError, match="429"):
            await client.get("https://api.test/always-429")

        respx.get("https://api.test/bad-400").mock(return_value=httpx.Response(400))
        with pytest.raises(PyroSyncError, match="HTTP 400"):
            await client.get("https://api.test/bad-400")

        respx.get("https://api.test/stream.bin").mock(
            return_value=httpx.Response(200, content=b"streamed-granule-data")
        )
        dest, digest = await client.stream_to_file(
            "https://api.test/stream.bin", tmp_path / "a.bin"
        )
        assert dest.read_bytes() == b"streamed-granule-data"
        assert len(digest) == 64

    assert parse_retry_after("12.5") == pytest.approx(12.5)
    assert parse_retry_after("99999") == pytest.approx(300.0)
    assert parse_retry_after("invalid-date") is None
